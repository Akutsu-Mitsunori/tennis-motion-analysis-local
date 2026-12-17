"""テンプレート比較の検証。正解ラベルが無いので、次の 3 つで妥当性を確かめる。

  1. 1 本抜き (LOO): そのクリップを除いて作ったテンプレートで採点 → 自分の普段のスイングは高得点になるはず
     同じ視点のテンプレートと全視点テンプレートの両方で採点し、視点の影響も見る
  2. 種目の判別: サーブをフォアのテンプレートで（逆も）採点 → 低得点になるはず
  3. 人工的な崩し: LOO のクリップに
       a) スイング全体を 1.3 倍に引き伸ばす（= 同じ形でゆっくり振る）      → テンポ・速度低下の検出
       b) 同じフェーズで利き腕の肘を 30° 余分に曲げる                         → 肘の形のズレの検出
     を加え、正しいフェーズ・項目が指摘されるかを数える

    python -m form_analysis.evaluate
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
from scipy.interpolate import CubicSpline

from .analyzer import FormAnalyzer
from .build_templates import DEFAULT_DATA_DIR
from .features import D_EL, D_SH, D_WR
from .phases import get_config
from .preprocess import MotionClip, load_refiner, prepare_clip
from .scoring import ClipFeatures, compare
from .templates import build_templates

HAND_POINTS = [16, 18, 20, 22]   # 利き手首 + 手指（右利き正規化後）
MAIN_PHASE = {"forehand": "forward_swing", "serve": "acceleration"}


def stretch_phase(clip: MotionClip, a: int, b: int, factor: float) -> MotionClip:
    """フレーム a〜b の区間だけ時間を factor 倍に引き伸ばす。"""
    c = clip.coords
    n_new = max(2, int(round((b - a) * factor)))
    seg = CubicSpline(np.arange(b - a + 1), c[a:b + 1], axis=0)(np.linspace(0, b - a, n_new + 1))
    coords = np.concatenate([c[:a], seg, c[b + 1:]])
    conf = np.concatenate([clip.conf[:a], np.repeat(clip.conf[a:a + 1], n_new + 1, 0), clip.conf[b + 1:]])
    return MotionClip(**{**clip.__dict__, "coords": coords, "conf": conf, "name": clip.name + "_stretch"})


def bend_elbow(clip: MotionClip, a: int, b: int, deg: float, ramp: int = 3) -> MotionClip:
    """フレーム a〜b で利き腕の前腕を肘まわりに回し、肘を deg 度余分に曲げる（前後 ramp フレームで徐々に）。"""
    c = clip.coords.copy()
    T = len(c)
    w = np.zeros(T)
    w[a:b + 1] = 1.0
    for k in range(1, ramp + 1):
        if a - k >= 0:
            w[a - k] = 1 - k / (ramp + 1)
        if b + k < T:
            w[b + k] = 1 - k / (ramp + 1)
    for t in range(T):
        if w[t] == 0:
            continue
        E = c[t, D_EL]
        u, v = c[t, D_WR] - E, c[t, D_SH] - E
        axis = np.cross(u, v)
        if np.linalg.norm(axis) < 1e-8:
            continue
        axis /= np.linalg.norm(axis)
        th = np.radians(deg * w[t])
        for j in HAND_POINTS:
            r = c[t, j] - E
            c[t, j] = E + r * np.cos(th) + np.cross(axis, r) * np.sin(th) + axis * (axis @ r) * (1 - np.cos(th))
    return MotionClip(**{**clip.__dict__, "coords": c, "name": clip.name + "_elbow"})


def _elbow_diff(res: dict, k: int) -> float | None:
    """肘の平均差（deviations は上位 5 件だけなので、無い場合は None）。"""
    return next((d["mean_diff"] for d in res["phases"][k]["deviations"] if d["feature"] == "D_elbow_flex"), None)


def _elbow_std(t, k: int) -> float:
    """テンプレートの肘角度のばらつき（度）＝ 普段のスイング間の揺れ + 単眼 3D の測定誤差。"""
    i = t.feature_names.index("D_elbow_flex")
    a, b = t.keyframes[k], t.keyframes[k + 1]
    return float((t.std[a:b + 1, i] * t.scale[i]).mean())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    ap.add_argument("--out", type=Path, default=Path(__file__).resolve().parent / "templates" / "report_eval.json")
    args = ap.parse_args()
    t0 = time.time()

    refiner = load_refiner()
    clips = [prepare_clip(p, handedness="right", refiner=refiner) for p in sorted(args.data_dir.glob("*.json"))]
    by_motion: dict[str, list[MotionClip]] = {}
    for c in clips:
        by_motion.setdefault(c.motion, []).append(c)
    feats = {c.name: ClipFeatures.from_clip(c) for c in clips}

    # 全データのテンプレート（種目判別用）
    full = {}
    outliers = set()
    for m, cs in by_motion.items():
        ts, rep = build_templates(m, [feats[c.name] for c in cs])
        outliers |= {o["name"] for o in rep["outliers"]}
        full.update({(m, v, var): t for (v, var), t in ts.items()})
    analyzer = FormAnalyzer(full, refiner=None)

    rows = []
    for m, cs in by_motion.items():
        cfg = get_config(m)
        main_k = cfg.phases.index(MAIN_PHASE[m])
        for held in cs:
            if held.name in outliers:
                continue
            rest = [feats[c.name] for c in cs if c.name != held.name]
            ts, _ = build_templates(m, rest, min_view_clips=3)
            same = ts.get((held.view, "typical"))
            pooled = ts[("all", "typical")]
            tmpl = same or pooled
            cf = feats[held.name]
            base = compare(tmpl, cf)
            row = {"name": held.name, "motion": m, "view": held.view,
                   "loo_same_view": base["overall_similarity"] if same else None,
                   "loo_all_views": compare(pooled, cf)["overall_similarity"],
                   "loo_false_flags": sum(f["type"] == "shape" for f in base["flags"]),
                   "loo_false_speed_flags": sum(f["type"] == "speed_drop" for f in base["flags"]),
                   "loo_false_speed_flags_wrist": sum(f["type"] == "speed_drop" and f["feature"] == "wrist_speed"
                                                      for f in base["flags"]),
                   "loo_chain_flag": any(f["type"] == "kinetic_chain" for f in base["flags"])}
            other = "serve" if m == "forehand" else "forehand"
            row["cross_motion"] = analyzer.analyze_clip(MotionClip(**{**held.__dict__, "motion": other}))[
                "overall_similarity"]

            a, b = cf.keyframes[main_k], cf.keyframes[main_k + 1]
            # a) テンポ
            res = analyzer.analyze_clip(stretch_phase(held, 0, held.num_frames - 1, 1.3), template=tmpl)
            ph = res["phases"][main_k]
            wrist = next(s for s in ph["speeds"] if s["feature"] == "wrist_speed")
            row["stretch_tempo_ratio"] = ph["tempo"]["ratio"]
            row["stretch_tempo_flag"] = any(f["type"] == "tempo" for f in res["flags"])
            row["stretch_wrist_ratio"] = wrist["ratio"]
            row["stretch_speed_flag"] = any(f["type"] == "speed_drop" and f["feature"] == "wrist_speed"
                                            for f in res["flags"])
            row["stretch_similarity"] = res["overall_similarity"]
            # b) 肘
            res = analyzer.analyze_clip(bend_elbow(held, a, b, 30.0), template=tmpl)
            row["elbow_diff_deg"] = _elbow_diff(res, main_k)
            row["elbow_noise_deg"] = _elbow_std(tmpl, main_k)
            row["elbow_flag"] = any(f["type"] == "shape" and f["phase"] == MAIN_PHASE[m]
                                    and f["feature"] == "D_elbow_flex" for f in res["flags"])
            row["elbow_phase_drop"] = round(base["phases"][main_k]["similarity"]
                                            - res["phases"][main_k]["similarity"], 1)
            rows.append(row)

    summary = {}
    for m in by_motion:
        r = [x for x in rows if x["motion"] == m]
        same = [x["loo_same_view"] for x in r if x["loo_same_view"] is not None]
        summary[m] = {
            "n": len(r),
            "loo_same_view_mean": round(float(np.mean(same)), 1) if same else None,
            "loo_same_view_min": round(float(np.min(same)), 1) if same else None,
            "loo_all_views_mean": round(float(np.mean([x["loo_all_views"] for x in r])), 1),
            "loo_false_shape_flags_per_clip": round(float(np.mean([x["loo_false_flags"] for x in r])), 2),
            "loo_false_speed_flags_per_clip": round(float(np.mean([x["loo_false_speed_flags"] for x in r])), 2),
            "loo_false_wrist_speed_flags_per_clip": round(float(np.mean([x["loo_false_speed_flags_wrist"]
                                                                         for x in r])), 2),
            "loo_chain_flag_rate": round(float(np.mean([x["loo_chain_flag"] for x in r])), 2),
            "cross_motion_mean": round(float(np.mean([x["cross_motion"] for x in r])), 1),
            "cross_motion_max": round(float(np.max([x["cross_motion"] for x in r])), 1),
            "stretch_similarity_mean": round(float(np.mean([x["stretch_similarity"] for x in r])), 1),
            "stretch_tempo_detected": f"{sum(x['stretch_tempo_flag'] for x in r)}/{len(r)}",
            "stretch_wrist_ratio_mean": round(float(np.mean([x["stretch_wrist_ratio"] for x in r])), 2),
            "stretch_speed_drop_detected": f"{sum(x['stretch_speed_flag'] for x in r)}/{len(r)}",
            "elbow_detected": f"{sum(x['elbow_flag'] for x in r)}/{len(r)}",
            "elbow_measured_diff_deg_mean": round(float(np.nanmean([x["elbow_diff_deg"] or np.nan for x in r])), 1),
            "elbow_template_std_deg_mean": round(float(np.mean([x["elbow_noise_deg"] for x in r])), 1),
            "elbow_phase_score_drop_mean": round(float(np.mean([x["elbow_phase_drop"] for x in r])), 1),
        }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump({"summary": summary, "rows": rows}, f, ensure_ascii=False, indent=1)
    print(json.dumps(summary, ensure_ascii=False, indent=1))
    print(f"[done] {time.time() - t0:.0f}s → {args.out}")


if __name__ == "__main__":
    main()
