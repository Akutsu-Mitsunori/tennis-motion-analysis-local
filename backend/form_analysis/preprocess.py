"""入力の読み込み → Step A（空間補正）→ Step B（時間的補正）→ 利き手の正規化。

Step C は補正済み座標を前提にする。ここでは既存の skeleton_correction を再利用し、
  1. JSON（データセット形式 / inference/bone_track.py 形式のどちらでも）を (T,33,3) に展開
  2. skeleton_correction の前処理（低 visibility 点の補間、腰中点原点、体幹長正規化）
  3. 学習済み SkeletonRefiner があれば適用して奥行き (z) を補正（無ければスキップ）
  4. Step B: スパイク除去（Hampel）→ 30fps へリサンプル → Savitzky-Golay 平滑化
  5. 利き手を推定し、左利きは左右反転して「右利き」に揃える
を行う。

座標系: x 右, y 下, z 奥（skeleton_correction と同じ）。単位は体幹長。
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.signal import savgol_filter

from skeleton_correction.data_processing import (FLIP_INDEX, L_WRIST, NUM_JOINTS, R_WRIST, PreprocessConfig,
                                                 hip_center, interpolate_missing, torso_scale,
                                                 visibility_to_conf)

REPO_ROOT = Path(__file__).resolve().parents[1]   # リポジトリ内で使うときだけ意味がある
REFINER_FILENAME = "refiner.pt"                    # テンプレートと同じフォルダに置く補正モデル
DEV_REFINER_CKPT = REPO_ROOT / "skeleton_correction" / "outputs" / "best.pt"
TARGET_FPS = 30.0


def default_refiner_ckpt(template_dir: str | Path | None = None) -> Path | None:
    """Step A の補正モデルの場所を決める。

    1. 環境変数 FORM_ANALYSIS_REFINER_CKPT
    2. テンプレートと同じフォルダの refiner.pt（build_templates が使ったモデルを一緒に保存する）
    3. リポジトリ内の skeleton_correction/outputs/best.pt（開発用）
    """
    env = os.environ.get("FORM_ANALYSIS_REFINER_CKPT")
    if env:
        return Path(env)
    if template_dir is None:
        from .analyzer import default_template_dir
        template_dir = default_template_dir()
    for p in (Path(template_dir) / REFINER_FILENAME, DEV_REFINER_CKPT):
        if p.exists():
            return p
    return None


@dataclass
class MotionClip:
    """Step C に入力する 1 スイング分の補正済みデータ。"""
    name: str
    motion: str
    view: str
    fps: float                      # リサンプル後 (= TARGET_FPS)
    coords: np.ndarray              # (T, 33, 3) 補正・平滑化済み、右利きに正規化済み
    conf: np.ndarray                # (T, 33) 信頼度
    handedness: str                 # 元の利き手 "right" / "left"
    handedness_source: str          # "given"（引数・メタ情報）/ "auto"（推定）/ "auto_uncertain"
    refined: bool                   # Step A の補正モデルを通したか
    meta: dict = field(default_factory=dict)

    @property
    def num_frames(self) -> int:
        return self.coords.shape[0]


# ---------------------------------------------------------------------------
# JSON → 配列
# ---------------------------------------------------------------------------

def parse_pose_json(d: dict) -> tuple[np.ndarray, np.ndarray, dict]:
    """2 種類の JSON 形式を (T,33,3), (T,33), meta に展開する。

    - データセット形式: frames[].keypoints[].coord
    - bone_track 形式 : metadata{...}, frames[].skeletons[0].keypoints[].rel_coord
      （ID 99 ラケット / 100 頭部は使わない。人物未検出フレームは欠損扱い）
    """
    meta = dict(d.get("metadata", {}))
    meta.update({k: v for k, v in d.items() if k not in ("frames", "metadata")})
    frames = sorted(d["frames"], key=lambda fr: fr.get("frame_index", 0))
    T = len(frames)
    xyz = np.zeros((T, NUM_JOINTS, 3))
    vis = np.zeros((T, NUM_JOINTS))
    for t, fr in enumerate(frames):
        if "keypoints" in fr:
            kps = fr["keypoints"]
        elif fr.get("skeletons"):
            kps = fr["skeletons"][0]["keypoints"]
        else:
            continue
        for kp in kps:
            j = int(kp["id"])
            if j >= NUM_JOINTS:
                continue
            c = kp.get("coord") or kp.get("rel_coord")
            xyz[t, j] = (c["x"], c["y"], c["z"])
            vis[t, j] = kp.get("visibility", 1.0)
    return xyz, vis, meta


# ---------------------------------------------------------------------------
# Step A: 空間補正
# ---------------------------------------------------------------------------

_REFINER_CACHE: dict[str, object] = {}


def load_refiner(ckpt_path: str | Path | None = "default"):
    """学習済み SkeletonRefiner を読み込む（無ければ None）。"default" は default_refiner_ckpt() の場所。"""
    if ckpt_path == "default":
        ckpt_path = default_refiner_ckpt()
    if ckpt_path is None or not Path(ckpt_path).exists():
        return None
    key = str(Path(ckpt_path).resolve())
    if key not in _REFINER_CACHE:
        import torch
        from skeleton_correction.model import SkeletonRefiner

        ckpt = torch.load(ckpt_path, map_location="cpu")
        a = ckpt.get("args", {})
        m = SkeletonRefiner(hidden=a.get("hidden", 128), num_blocks=a.get("blocks", 4),
                            backbone=a.get("backbone", "tcn"))
        m.load_state_dict(ckpt["model"])
        m.eval()
        _REFINER_CACHE[key] = m
    return _REFINER_CACHE[key]


def spatial_correction(xyz: np.ndarray, vis: np.ndarray, meta: dict, refiner=None,
                       cfg: PreprocessConfig | None = None) -> tuple[np.ndarray, np.ndarray]:
    """skeleton_correction.load_sequence と同じ前処理 + 補正モデル。正規化空間の座標を返す。"""
    cfg = cfg or PreprocessConfig()
    res = meta.get("resolution") or {"width": 1, "height": 1}
    aspect = float(res["height"]) / float(res["width"])
    xyz = xyz.copy()
    xyz[..., 1] *= aspect
    conf = visibility_to_conf(vis, cfg)
    clean, filled = interpolate_missing(xyz, vis >= cfg.vis_threshold, cfg)
    conf = np.where(filled, 0.0, conf)
    coords = (clean - hip_center(clean)[:, None]) / torso_scale(clean, conf)
    if refiner is not None:
        import torch

        with torch.no_grad():
            coords = refiner.refine_sequence(torch.from_numpy(coords.astype(np.float32)),
                                             torch.from_numpy(conf.astype(np.float32))).numpy()
    return coords.astype(np.float64), conf


# ---------------------------------------------------------------------------
# Step B: 時間的補正
# ---------------------------------------------------------------------------

def hampel(x: np.ndarray, window: int = 3, n_sigma: float = 3.0) -> np.ndarray:
    """時間軸 (axis 0) に沿ったスパイク除去。外れ値は窓内中央値に置換。"""
    T = x.shape[0]
    out = x.copy()
    pad = np.concatenate([np.repeat(x[:1], window, 0), x, np.repeat(x[-1:], window, 0)])
    win = np.stack([pad[i:i + T] for i in range(2 * window + 1)])      # (W, T, ...)
    med = np.median(win, axis=0)
    mad = 1.4826 * np.median(np.abs(win - med), axis=0)
    spike = np.abs(x - med) > n_sigma * np.maximum(mad, 1e-6)
    out[spike] = med[spike]
    return out


def resample(x: np.ndarray, fps: float, target_fps: float = TARGET_FPS) -> np.ndarray:
    if abs(fps - target_fps) < 0.5 or x.shape[0] < 4:
        return x
    t = np.arange(x.shape[0]) / fps
    tn = np.arange(0, t[-1] + 1e-9, 1.0 / target_fps)
    return CubicSpline(t, x, axis=0)(tn)


def smooth_window(T: int, window: int = 7, poly: int = 3) -> tuple[int, int]:
    w = min(window, T if T % 2 == 1 else T - 1)
    return w, min(poly, w - 1)


def temporal_correction(coords: np.ndarray, conf: np.ndarray, fps: float) -> tuple[np.ndarray, np.ndarray]:
    coords = hampel(coords)
    coords = resample(coords, fps)
    conf = np.clip(resample(conf, fps), 0, 1)
    w, p = smooth_window(coords.shape[0])
    if w >= 3:
        coords = savgol_filter(coords, w, p, axis=0)
    return coords, conf


# ---------------------------------------------------------------------------
# 利き手
# ---------------------------------------------------------------------------

def detect_handedness(coords: np.ndarray, threshold: float = 1.6) -> tuple[str, float]:
    """ラケットを持つ手の推定。返り値: (利き手, 左右比)。

    2D の手首軌跡長とピーク速度の左右比（幾何平均）で判定する。単眼では利き手側の手首が
    体に隠れる視点（例: 右利きを左側から撮影）があり、隠れた手首は速度が過小になるため、
    左右比が threshold を超えるときだけその手と判定し、それ以外は "right" を既定とする。
    信頼できる判定にはユーザープロフィールの利き手を handedness 引数で渡すこと。
    """
    v = np.linalg.norm(np.diff(coords[:, [L_WRIST, R_WRIST], :2], axis=0), axis=-1)  # (T-1, 2)
    path = v.sum(0) + 1e-6
    peak = np.quantile(v, 0.97, axis=0) + 1e-6
    ratio = float(np.sqrt((path[0] / path[1]) * (peak[0] / peak[1])))   # >1 なら左手が速い
    return ("left" if ratio > threshold else "right"), ratio


def mirror(coords: np.ndarray, conf: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """左右反転（左利き → 右利き）。関節の左右入れ替え + x 反転。"""
    c = coords[:, FLIP_INDEX].copy()
    c[..., 0] *= -1.0
    return c, conf[:, FLIP_INDEX].copy()


# ---------------------------------------------------------------------------
# まとめ
# ---------------------------------------------------------------------------

def prepare_clip(source: dict | str | Path, motion: str | None = None, handedness: str = "auto",
                 refiner="default", name: str | None = None) -> MotionClip:
    """JSON（dict またはパス）→ MotionClip。

    refiner: "default" なら default_refiner_ckpt() のモデルを使う（無ければ補正なし）。
             None で補正を無効化、モデルを直接渡すことも可。
    handedness: "auto" / "right" / "left"
    """
    if isinstance(source, (str, Path)):
        name = name or Path(source).stem
        with open(source, encoding="utf-8") as f:
            source = json.load(f)
    xyz, vis, meta = parse_pose_json(source)
    if xyz.shape[0] < 10:
        raise ValueError(f"フレーム数が少なすぎます ({xyz.shape[0]})")
    if refiner == "default":
        refiner = load_refiner()
    fps = float(meta.get("fps") or TARGET_FPS)
    coords, conf = spatial_correction(xyz, vis, meta, refiner)
    coords, conf = temporal_correction(coords, conf, fps)
    handedness = meta.get("handedness", handedness) if handedness == "auto" else handedness
    if handedness == "auto":
        hand, ratio = detect_handedness(coords)
        source = "auto" if (ratio > 1.6 or ratio < 1 / 1.6) else "auto_uncertain"
    else:
        if handedness not in ("right", "left"):
            raise ValueError(f"handedness は auto / right / left: {handedness}")
        hand, source = handedness, "given"
    if hand == "left":
        coords, conf = mirror(coords, conf)
    return MotionClip(name=name or "input", motion=motion or meta.get("motion", "unknown"),
                      view=meta.get("view", "unknown"), fps=TARGET_FPS, coords=coords, conf=conf,
                      handedness=hand, handedness_source=source, refined=refiner is not None, meta=meta)
