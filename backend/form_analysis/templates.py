"""テンプレート（基準フォーム）の作成・保存・読み込み。

「ベスト」が決まっていない前提で、手持ちのクリップ全体から基準を作る。
  1. 全クリップ間の区切り付き DTW 距離を計算
  2. 他のクリップから極端に離れたクリップ（追跡失敗など）を外れ値として除外
     （形の距離による判定 + 手首速度ピークが中央値の半分未満 = 手首の追跡失敗）
  3. 階層クラスタリングでフォームの型（クラスタ）を分類し、視点との対応も報告
  4. 各クリップを「代表性（普段のフォームに近い）」と「キレ（手首速度・運動連鎖）」で総合評価
  5. テンプレートを 2 種類作る
       typical: 外れ値以外の全クリップの DBA 平均 = 普段の自分
       best   : 総合評価の上位半分の DBA 平均 = 調子の良いときの自分
  6. 1〜5 を全視点まとめて (view="all") と、視点ごと（MIN_VIEW_CLIPS 本以上あるもの）に行う

視点ごとに作る理由: 単眼 3D は Step A で補正しても視点による系統的なズレが残り、
データセットでは特徴量の分散の 5〜9 割が視点の違いで説明された。
同じ視点のテンプレートと比べれば、このズレは打ち消し合う。
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from .alignment import dba, piecewise_dtw
from .features import SHAPE_NAMES, SHAPE_WEIGHTS, SPEED_NAMES
from .phases import get_config
from .scoring import ClipFeatures, chain_order_ok, compare, standardize

TEMPLATE_VERSION = 3
MIN_VIEW_CLIPS = 4
STD_SHRINK_K = 4.0   # 視点別テンプレートのばらつきを、全視点で推定した値へ寄せる強さ（擬似クリップ数）


@dataclass
class Template:
    motion: str
    variant: str
    fps: float
    feature_names: list[str]
    speed_names: list[str]
    center: np.ndarray              # (F,) 標準化の中心
    scale: np.ndarray               # (F,) 標準化の尺度
    mean: np.ndarray                # (L, F) 標準化空間の平均軌道
    std: np.ndarray                 # (L, F) クリップ間のばらつき
    keyframes: list[int]            # テンプレート上のキーフレーム
    phase_duration_mean: np.ndarray  # (P,) 秒
    phase_duration_std: np.ndarray
    speed_peak_mean: np.ndarray     # (P, F_speed)
    speed_peak_std: np.ndarray
    chain_mean_ms: np.ndarray       # (len(KINETIC_CHAIN),)
    chain_std_ms: np.ndarray
    baseline_rms: list[float]       # 作成に使ったクリップ自身の rms_z（典型度の算出用）
    members: list[str]
    views: list[str] = field(default_factory=list)
    view: str = "all"               # テンプレートの対象視点（"all" = 全視点）
    version: int = TEMPLATE_VERSION

    def to_json(self) -> dict:
        d = asdict(self)
        return {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in d.items()}

    @classmethod
    def from_json(cls, d: dict) -> "Template":
        arrays = {"center", "scale", "mean", "std", "phase_duration_mean", "phase_duration_std",
                  "speed_peak_mean", "speed_peak_std", "chain_mean_ms", "chain_std_ms"}
        kw = {k: (np.asarray(v, dtype=np.float64) if k in arrays else v) for k, v in d.items()}
        t = cls(**kw)
        if t.version != TEMPLATE_VERSION or t.feature_names != SHAPE_NAMES or t.speed_names != SPEED_NAMES:
            raise ValueError("テンプレートの特徴量定義が現在のコードと一致しません。build_templates を再実行してください")
        return t

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_json(), f, ensure_ascii=False)

    @classmethod
    def load(cls, path: str | Path) -> "Template":
        with open(path, encoding="utf-8") as f:
            return cls.from_json(json.load(f))


# ---------------------------------------------------------------------------
# 作成
# ---------------------------------------------------------------------------

def _active(cf: ClipFeatures) -> np.ndarray:
    return cf.shape[cf.keyframes[0]:cf.keyframes[-1] + 1]


def fit_standardizer(cfs: list[ClipFeatures]) -> tuple[np.ndarray, np.ndarray]:
    X = np.concatenate([_active(c) for c in cfs])
    return X.mean(0), np.maximum(X.std(0), 1e-6)


def pairwise_distances(Z: list[np.ndarray], cfs: list[ClipFeatures]) -> np.ndarray:
    n = len(Z)
    D = np.zeros((n, n))
    for i in range(n):
        for j in range(i + 1, n):
            D[i, j] = D[j, i] = piecewise_dtw(Z[i], cfs[i].keyframes, Z[j], cfs[j].keyframes, SHAPE_WEIGHTS)[0]
    return D


def robust_outliers(D: np.ndarray, k: float = 3.0) -> np.ndarray:
    """他クリップとの距離の中央値が、全体の中央値 + k·MAD を超えるものを外れ値とする。"""
    md = np.nanmedian(D + np.diag(np.full(len(D), np.nan)), axis=1)
    med = np.median(md)
    mad = 1.4826 * np.median(np.abs(md - med))
    return md > med + k * max(mad, 0.1 * med)


def cluster(D: np.ndarray, max_k: int = 4, min_silhouette: float = 0.25) -> tuple[np.ndarray, float]:
    """平均連結の階層クラスタリング。シルエット係数が十分なときだけ分割する。"""
    n = len(D)
    if n < 4:
        return np.zeros(n, dtype=int), 0.0
    from scipy.cluster.hierarchy import fcluster, linkage
    from scipy.spatial.distance import squareform

    Zl = linkage(squareform(D, checks=False), method="average")
    best_lab, best_s = np.zeros(n, dtype=int), 0.0
    for k in range(2, min(max_k, n - 1) + 1):
        lab = fcluster(Zl, k, criterion="maxclust") - 1
        if np.bincount(lab).min() < 2:
            continue
        s = _silhouette(D, lab)
        if s > best_s:
            best_lab, best_s = lab, s
    return (best_lab, best_s) if best_s >= min_silhouette else (np.zeros(n, dtype=int), best_s)


def _silhouette(D: np.ndarray, lab: np.ndarray) -> float:
    s = []
    for i in range(len(D)):
        same = (lab == lab[i])
        same[i] = False
        if not same.any():
            continue
        a = D[i, same].mean()
        b = min(D[i, lab == c].mean() for c in set(lab.tolist()) if c != lab[i])
        s.append((b - a) / max(a, b, 1e-12))
    return float(np.mean(s)) if s else 0.0


def _z(x: np.ndarray) -> np.ndarray:
    return (x - x.mean()) / max(x.std(), 1e-9)


def build_from_members(motion: str, variant: str, view: str, cfs: list[ClipFeatures], Z: list[np.ndarray],
                       center: np.ndarray, scale: np.ndarray, D: np.ndarray) -> Template:
    cfg = get_config(motion)
    medoid = int(np.argmin(D.sum(1)))
    mean, std, kt = dba(Z, [c.keyframes for c in cfs], medoid, SHAPE_WEIGHTS)
    durs = np.stack([c.phase_durations() for c in cfs])
    peaks = np.stack([c.phase_speed_peaks() for c in cfs])
    chains = np.stack([c.chain_timing(motion) for c in cfs])
    ddof = 1 if len(cfs) > 1 else 0
    t = Template(
        motion=motion, variant=variant, fps=cfs[0].fps,
        feature_names=list(SHAPE_NAMES), speed_names=list(SPEED_NAMES),
        center=center, scale=scale, mean=mean, std=std, keyframes=kt,
        phase_duration_mean=durs.mean(0), phase_duration_std=durs.std(0, ddof=ddof),
        speed_peak_mean=peaks.mean(0), speed_peak_std=peaks.std(0, ddof=ddof),
        chain_mean_ms=np.median(chains, 0), chain_std_ms=chains.std(0, ddof=ddof),
        baseline_rms=[], members=[c.name for c in cfs], views=sorted({c.view for c in cfs}), view=view,
    )
    assert len(kt) == len(cfg.keyframes)
    return t


def _wrist_peak(c: ClipFeatures) -> float:
    return float(c.speed[:, SPEED_NAMES.index("wrist_speed")].max())


def _rank_and_build(motion: str, view: str, idx: np.ndarray, cfs: list[ClipFeatures], Z: list[np.ndarray],
                    center: np.ndarray, scale: np.ndarray, D: np.ndarray, best_fraction: float):
    """idx のクリップ群で総合評価 → typical / best テンプレートを作る。"""
    Di = D[np.ix_(idx, idx)]
    rep = -_z(np.median(Di + np.diag(np.full(len(idx), np.nan)), axis=1) if len(idx) > 1 else np.zeros(1))
    rep = np.nan_to_num(rep)
    wrist = np.array([_wrist_peak(cfs[i]) for i in idx])
    chain_ok = np.array([chain_order_ok(cfs[i].chain_timing(motion), cfs[i].fps) for i in idx], dtype=float)
    composite = 0.4 * rep + 0.4 * _z(wrist) + 0.2 * (chain_ok - chain_ok.mean())
    order = np.argsort(-composite)
    n_best = min(len(idx), max(3, int(round(best_fraction * len(idx)))))
    best_idx = idx[order[:n_best]]
    templates = {}
    for variant, members in (("typical", idx), ("best", best_idx)):
        sub = [int(i) for i in members]
        templates[variant] = build_from_members(motion, variant, view, [cfs[i] for i in sub], [Z[i] for i in sub],
                                                center, scale, D[np.ix_(sub, sub)])
    ranking = [{"name": cfs[int(idx[o])].name, "view": cfs[int(idx[o])].view, "rank": r + 1,
                "composite": round(float(composite[o]), 3), "in_best": bool(idx[o] in best_idx),
                "peak_wrist_speed": round(float(wrist[o]), 2)}
               for r, o in enumerate(order)]
    return templates, ranking


def shrink_view_std(templates: dict[tuple[str, str], Template], k: float = STD_SHRINK_K) -> None:
    """視点別テンプレートの標準偏差は 4〜6 本からの推定で不安定なので、
    全視点の視点別テンプレートから求めた「同じ視点内でのばらつき」（特徴量ごとの中央値）へ縮小推定する。
        var = (n·s_view² + k·s_pooled²) / (n + k)
    """
    per_view = [t for (v, _), t in templates.items() if v != "all"]
    if not per_view:
        return
    pooled = np.median(np.concatenate([t.std for t in per_view]), axis=0)   # (F,)
    for t in per_view:
        n = len(t.members)
        t.std = np.sqrt((n * t.std ** 2 + k * pooled ** 2) / (n + k))


def build_templates(motion: str, cfs: list[ClipFeatures], best_fraction: float = 0.5,
                    min_view_clips: int = MIN_VIEW_CLIPS) -> tuple[dict[tuple[str, str], Template], dict]:
    """1 種目分のクリップからテンプレートと分析レポートを作る。

    返り値: {(view, variant): Template}, レポート dict
    """
    if len(cfs) < 3:
        raise ValueError(f"{motion}: テンプレート作成には 3 クリップ以上必要です（{len(cfs)}）")
    center, scale = fit_standardizer(cfs)
    Z = [standardize(c.shape, center, scale) for c in cfs]
    D = pairwise_distances(Z, cfs)

    peaks = np.array([_wrist_peak(c) for c in cfs])
    out_shape = robust_outliers(D)
    out_speed = peaks < 0.5 * np.median(peaks)
    out = out_shape | out_speed
    inl = np.where(~out)[0]
    # 外れ値を除いて標準化をやり直す
    center, scale = fit_standardizer([cfs[i] for i in inl])
    Z = [standardize(c.shape, center, scale) for c in cfs]
    D = pairwise_distances(Z, cfs)
    labels, sil = cluster(D[np.ix_(inl, inl)])

    templates: dict[tuple[str, str], Template] = {}
    rankings = {}
    views = sorted({c.view for c in cfs})
    groups = [("all", inl)] + [(v, np.array([i for i in inl if cfs[i].view == v])) for v in views]
    for view, idx in groups:
        if view != "all" and len(idx) < min_view_clips:
            continue
        ts, rankings[view] = _rank_and_build(motion, view, idx, cfs, Z, center, scale, D, best_fraction)
        for variant, t in ts.items():
            templates[(view, variant)] = t

    shrink_view_std(templates)
    # ばらつきが確定してから、典型度の基準分布とランキング上の類似度を計算する
    by_name = {c.name: c for c in cfs}
    for t in templates.values():
        t.baseline_rms = sorted(compare(t, by_name[n])["rms_z"] for n in t.members)
    for view, ranking in rankings.items():
        for r in ranking:
            r["similarity_to_typical"] = compare(templates[(view, "typical")], by_name[r["name"]])["overall_similarity"]

    crosstab = {f"cluster_{k}": {v: int(sum(1 for j, i in enumerate(inl) if labels[j] == k and cfs[i].view == v))
                                 for v in views} for k in sorted(set(labels.tolist()))}
    report = {
        "motion": motion, "n_clips": len(cfs), "n_outliers": int(out.sum()),
        "outliers": [{"name": cfs[i].name, "view": cfs[i].view,
                      "reason": ("shape" if out_shape[i] else "") + ("+" if out_shape[i] and out_speed[i] else "")
                      + ("wrist_speed" if out_speed[i] else ""),
                      "peak_wrist_speed": round(float(peaks[i]), 2),
                      "dominant_wrist_conf": round(cfs[i].dominant_wrist_conf, 2)} for i in np.where(out)[0]],
        "n_clusters": int(len(set(labels.tolist()))), "silhouette": round(sil, 3),
        "cluster_by_view": crosstab,
        "templates": {f"{v}/{var}": t.members for (v, var), t in templates.items()},
        "rankings": rankings,
    }
    return templates, report
