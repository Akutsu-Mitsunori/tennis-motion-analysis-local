"""C4: テンプレートとの比較。形のズレ・テンポ・スピード低下・運動連鎖を定量化する。

スコアの決め方:
  形のズレは「テンプレート（自分の普段のフォーム）のばらつき」で割った z 値で測る。
  z ≈ 1 は普段のばらつきの範囲内。フェーズのスコアは 100·exp(-rms_z² / 8) で、
  rms_z = 1 → 88 点、2 → 61 点、3 → 32 点。
  スピードは DTW で時間を揃える前の実時間で、フェーズ内のピーク値を比べる（揃えると速度低下が消えるため）。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .alignment import piecewise_dtw, warp_to_template
from .features import FEATURE_INFO, KINETIC_CHAIN, SHAPE_NAMES, SHAPE_WEIGHTS, SPEED_NAMES, compute_features
from .phases import detect_keyframes, get_config
from .preprocess import MotionClip

STD_FLOOR = 0.3          # 標準化空間での標準偏差の下限（ばらつき 0 の箇所で z が発散しないように）
DEV_FLAG_Z = 2.0         # これを超える形のズレを指摘する（1 本抜き検証で誤指摘が 1 本あたり 1 件前後になる水準）
SPEED_DROP_RATIO = 0.9   # これ未満かつ z < SPEED_DROP_Z をスピード低下として指摘する（加速局面のみ）
SPEED_DROP_Z = -1.5
TEMPO_FLAG_Z = 1.5
CHAIN_TOL_FRAMES = 2     # 運動連鎖の順序判定の許容（フレーム）。単眼の回転速度はノイズが大きいため 2 (≈67ms)


def score_from_rms(rms: float) -> float:
    return float(100.0 * np.exp(-rms ** 2 / 8.0))


@dataclass
class ClipFeatures:
    name: str
    view: str
    fps: float
    shape: np.ndarray        # (T, F_shape) 元の単位
    speed: np.ndarray        # (T, F_speed)
    keyframes: list[int]
    keyframes_ok: bool
    dominant_wrist_conf: float

    @classmethod
    def from_clip(cls, clip: MotionClip, motion: str | None = None) -> "ClipFeatures":
        S, V = compute_features(clip.coords, clip.fps)
        kf, ok = detect_keyframes(motion or clip.motion, S, V, clip.fps)
        conf = float(clip.conf[kf[0]:kf[-1] + 1, 16].mean())   # 右利き正規化後の利き手首
        return cls(clip.name, clip.view, clip.fps, S, V, kf, ok, conf)

    def phase_durations(self) -> np.ndarray:
        return np.diff(self.keyframes) / self.fps

    def phase_speed_peaks(self) -> np.ndarray:
        """(n_phases, F_speed) 各フェーズ内の速度ピーク。"""
        kf = self.keyframes
        return np.stack([self.speed[a:b + 1].max(0) for a, b in zip(kf, kf[1:])])

    def chain_timing(self, motion: str) -> np.ndarray:
        """運動連鎖の各セグメントの速度ピーク時刻（インパクト基準, ms）。"""
        cfg = get_config(motion)
        kf = self.keyframes
        impact = kf[cfg.keyframes.index("impact")]
        a = kf[cfg.keyframes.index(cfg.chain_start)]
        b = min(len(self.speed) - 1, impact + int(round(0.1 * self.fps)))
        idx = [SPEED_NAMES.index(n) for n in KINETIC_CHAIN]
        peaks = a + np.argmax(self.speed[a:b + 1, idx], axis=0)
        return (peaks - impact) / self.fps * 1000.0


def standardize(S: np.ndarray, center: np.ndarray, scale: np.ndarray) -> np.ndarray:
    return (S - center) / scale


def chain_order_ok(times_ms: np.ndarray, fps: float) -> bool:
    tol = CHAIN_TOL_FRAMES / fps * 1000.0 + 1e-6
    return bool(np.all(np.diff(times_ms) >= -tol))


def compare(template, cf: ClipFeatures) -> dict:
    """テンプレート（templates.Template）とクリップ特徴量を比較し、結果 dict を返す。"""
    cfg = get_config(template.motion)
    Zq = standardize(cf.shape, template.center, template.scale)
    path_cost, path, _ = piecewise_dtw(Zq, cf.keyframes, template.mean, template.keyframes, SHAPE_WEIGHTS)
    rms_overall_sq = 0.0
    L = len(template.mean)
    aligned = warp_to_template(Zq, path, L)
    std_eff = np.sqrt(template.std ** 2 + STD_FLOOR ** 2)
    dev = (aligned - template.mean) / std_eff                         # (L, F) 標準化 z
    diff_native = (aligned - template.mean) * template.scale          # (L, F) 元の単位の差
    w = SHAPE_WEIGHTS

    groups: dict[str, list[int]] = {}
    for fi, n in enumerate(SHAPE_NAMES):
        groups.setdefault(FEATURE_INFO[n].group, []).append(fi)

    q_dur = cf.phase_durations()
    q_peaks = cf.phase_speed_peaks()
    kt = template.keyframes
    phases, flags = [], []
    for k, name in enumerate(cfg.phases):
        a, b = kt[k], kt[k + 1] + (1 if k == len(cfg.phases) - 1 else 0)
        d = dev[a:b]
        rms = float(np.sqrt(((d ** 2).mean(0) * w).sum() / w.sum()))
        rms_overall_sq += cfg.phase_weights[k] * rms ** 2

        joints = []
        for g, idx in groups.items():
            grms = float(np.sqrt(((d[:, idx] ** 2).mean(0) * w[idx]).sum() / w[idx].sum()))
            joints.append({"group": g, "score": round(score_from_rms(grms), 1), "rms_z": round(grms, 2)})
        joints.sort(key=lambda j: j["rms_z"], reverse=True)

        deviations = []
        for fi, n in enumerate(SHAPE_NAMES):
            z = float(d[:, fi].mean())
            dn = float(diff_native[a:b, fi].mean())
            item = {"feature": n, "label": FEATURE_INFO[n].label, "unit": FEATURE_INFO[n].unit,
                    "mean_diff": round(dn, 3), "z": round(z, 2)}
            deviations.append(item)
            if abs(z) >= DEV_FLAG_Z:
                flags.append({"type": "shape", "phase": name, **item})
        deviations.sort(key=lambda x: abs(x["z"]), reverse=True)

        # テンポ
        t_mu, t_sd = template.phase_duration_mean[k], template.phase_duration_std[k]
        t_z = (q_dur[k] - t_mu) / max(t_sd, 1.0 / template.fps)
        tempo = {"duration_s": round(float(q_dur[k]), 3), "template_s": round(float(t_mu), 3),
                 "ratio": round(float(q_dur[k] / max(t_mu, 1e-6)), 2), "z": round(float(t_z), 2)}
        if abs(t_z) >= TEMPO_FLAG_Z:
            flags.append({"type": "tempo", "phase": name, **tempo})

        # スピード（実時間のピーク）
        speeds = []
        for vi, n in enumerate(SPEED_NAMES):
            mu, sd = template.speed_peak_mean[k, vi], template.speed_peak_std[k, vi]
            q = float(q_peaks[k, vi])
            ratio = q / max(mu, 1e-6)
            z = (q - mu) / max(sd, 0.05 * mu, 1e-6)
            s = {"feature": n, "label": FEATURE_INFO[n].label, "unit": FEATURE_INFO[n].unit,
                 "peak": round(q, 2), "template_peak": round(float(mu), 2),
                 "ratio": round(float(ratio), 2), "z": round(float(z), 2)}
            speeds.append(s)
            if name in cfg.speed_phases and ratio < SPEED_DROP_RATIO and z < SPEED_DROP_Z:
                flags.append({"type": "speed_drop", "phase": name, **s})

        phases.append({
            "name": name, "label": cfg.phase_labels[k],
            "similarity": round(score_from_rms(rms), 1), "rms_z": round(rms, 2),
            "query_frames": [int(cf.keyframes[k]), int(cf.keyframes[k + 1])],
            "joints": joints, "deviations": deviations[:5], "tempo": tempo, "speeds": speeds,
        })

    # 運動連鎖
    q_chain = cf.chain_timing(template.motion)
    chain = {
        "segments": [{"feature": n, "label": FEATURE_INFO[n].label, "peak_ms": round(float(t), 1),
                      "template_ms": round(float(mu), 1), "shift_ms": round(float(t - mu), 1)}
                     for n, t, mu in zip(KINETIC_CHAIN, q_chain, template.chain_mean_ms)],
        "order_ok": chain_order_ok(q_chain, cf.fps),
        "template_order_ok": chain_order_ok(template.chain_mean_ms, template.fps),
    }
    # 運動連鎖は参考値として返すのみで flags には入れない。単眼の回転速度はノイズが大きく、
    # 1 本抜き検証でフォアの普段のスイングの 3 割が「順序崩れ」と判定されたため。

    rms_overall = float(np.sqrt(rms_overall_sq / sum(cfg.phase_weights)))
    overall = score_from_rms(rms_overall)
    base = np.asarray(template.baseline_rms)
    typical = round(float(np.mean(base >= rms_overall) * 100.0), 1) if len(base) else None
    worst = min(phases, key=lambda p: p["similarity"])
    speed_index = float(np.exp(np.mean(np.log(np.clip(
        q_peaks.max(0) / np.maximum(template.speed_peak_mean.max(0), 1e-6), 1e-3, None)))))

    return {
        "overall_similarity": round(overall, 1),
        "rms_z": round(rms_overall, 2),
        "typicality_percentile": typical,
        "speed_index": round(speed_index, 2),
        "worst_phase": worst["name"],
        "phases": phases,
        "kinetic_chain": chain,
        "flags": sorted(flags, key=_flag_severity, reverse=True),
        "dtw_cost": round(path_cost, 3),
    }


def _flag_severity(f: dict) -> float:
    if f["type"] == "shape":
        return abs(f["z"])
    if f["type"] == "speed_drop":
        return abs(f["z"]) + 0.5
    if f["type"] == "tempo":
        return abs(f["z"])
    return 2.0
