"""C1: 補正済み 3D 骨格 → 運動学的特徴量。

入力は右利きに正規化済み（preprocess.mirror 済み）の (T,33,3)。D = 利き手側（右）、N = 非利き手側（左）。

特徴量は 2 種類に分ける。
  shape 特徴: 形（姿勢）の比較用。DTW で時間を揃えた後にテンプレートと比べる。
              カメラの向き（ヨー）に依存しない量だけを使う（関節角度・高さ・骨盤座標系の位置）。
  speed 特徴: 速さの比較用。DTW で揃えると速度低下が吸収されて見えなくなるため、
              実時間のままフェーズ内ピーク値を比べる。運動連鎖（骨盤→体幹→上腕→前腕→手首）の
              ピーク順序の判定にも使う。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.signal import savgol_filter

from .preprocess import smooth_window

# 右利き正規化後の関節 index（MediaPipe Pose）
N_SH, D_SH, N_EL, D_EL, N_WR, D_WR = 11, 12, 13, 14, 15, 16
N_HIP, D_HIP, N_KN, D_KN, N_AN, D_AN = 23, 24, 25, 26, 27, 28
UP = np.array([0.0, -1.0, 0.0])  # y 下向きの座標系なので上は -y


@dataclass(frozen=True)
class FeatureSpec:
    name: str
    group: str          # 結果をまとめる部位
    unit: str           # "deg" / "torso"（体幹長） / "deg/s" / "torso/s"
    weight: float = 1.0
    label: str = ""     # 表示用の日本語名


SHAPE_FEATURES: list[FeatureSpec] = [
    FeatureSpec("D_elbow_flex", "dominant_elbow", "deg", 1.0, "利き腕の肘の曲がり"),
    FeatureSpec("D_shoulder_abd", "dominant_shoulder", "deg", 1.0, "利き腕の脇の開き"),
    FeatureSpec("D_wrist_height", "dominant_wrist", "torso", 1.0, "利き手首の高さ（肩基準）"),
    FeatureSpec("D_wrist_fwd", "dominant_wrist", "torso", 0.5, "利き手首の前後位置（骨盤基準）"),
    FeatureSpec("D_wrist_lat", "dominant_wrist", "torso", 0.5, "利き手首の左右位置（骨盤基準）"),
    FeatureSpec("N_elbow_flex", "non_dominant_arm", "deg", 0.5, "非利き腕の肘の曲がり"),
    FeatureSpec("N_shoulder_abd", "non_dominant_arm", "deg", 0.5, "非利き腕の脇の開き"),
    FeatureSpec("N_wrist_height", "non_dominant_arm", "torso", 0.7, "非利き手首の高さ"),
    FeatureSpec("trunk_lean", "trunk", "deg", 1.0, "体幹の傾き"),
    FeatureSpec("x_factor", "trunk", "deg", 1.0, "肩と骨盤のひねり差"),
    FeatureSpec("D_knee_flex", "legs", "deg", 0.7, "利き足側の膝の曲がり"),
    FeatureSpec("N_knee_flex", "legs", "deg", 0.7, "非利き足側の膝の曲がり"),
    FeatureSpec("D_hip_flex", "legs", "deg", 0.5, "利き足側の股関節の曲がり"),
    FeatureSpec("N_hip_flex", "legs", "deg", 0.5, "非利き足側の股関節の曲がり"),
]

# 運動連鎖の順（近位 → 遠位）
SPEED_FEATURES: list[FeatureSpec] = [
    FeatureSpec("leg_drive", "legs", "deg/s", 1.0, "膝の伸展速度"),
    FeatureSpec("pelvis_rot", "pelvis", "deg/s", 1.0, "骨盤の回転速度"),
    FeatureSpec("trunk_rot", "trunk", "deg/s", 1.0, "体幹（肩）の回転速度"),
    FeatureSpec("upper_arm_ang", "dominant_shoulder", "deg/s", 1.0, "上腕の角速度"),
    FeatureSpec("forearm_ang", "dominant_elbow", "deg/s", 1.0, "前腕の角速度"),
    FeatureSpec("wrist_speed", "dominant_wrist", "torso/s", 1.0, "手首の速度（ラケット速度の代用）"),
]
KINETIC_CHAIN = ["pelvis_rot", "trunk_rot", "upper_arm_ang", "forearm_ang", "wrist_speed"]

SHAPE_NAMES = [f.name for f in SHAPE_FEATURES]
SPEED_NAMES = [f.name for f in SPEED_FEATURES]
SHAPE_WEIGHTS = np.array([f.weight for f in SHAPE_FEATURES])
FEATURE_INFO = {f.name: f for f in SHAPE_FEATURES + SPEED_FEATURES}


def _unit(v: np.ndarray) -> np.ndarray:
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-8)


def _angle(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """ベクトル a, b のなす角 [deg]。"""
    cos = np.clip(np.sum(_unit(a) * _unit(b), axis=-1), -1.0, 1.0)
    return np.degrees(np.arccos(cos))


def _joint_angle(p: np.ndarray, a: int, b: int, c: int) -> np.ndarray:
    """関節 b における a-b-c の角度 [deg]。"""
    return _angle(p[:, a] - p[:, b], p[:, c] - p[:, b])


def _yaw(v: np.ndarray) -> np.ndarray:
    """水平面 (x,z) に投影した向き [deg]、時間方向に unwrap 済み。"""
    return np.degrees(np.unwrap(np.arctan2(v[:, 2], v[:, 0])))


def _deriv(x: np.ndarray, fps: float) -> np.ndarray:
    w, p = smooth_window(x.shape[0])
    if w < 3:
        return np.gradient(x, axis=0) * fps
    return savgol_filter(x, w, min(p, 2), deriv=1, axis=0) * fps


def _segment_angular_speed(v: np.ndarray, fps: float) -> np.ndarray:
    """骨ベクトルの向きの変化速度 [deg/s]（回転軸を問わない）。"""
    du = _deriv(_unit(v), fps)
    return np.degrees(np.linalg.norm(du, axis=-1))


def compute_features(p: np.ndarray, fps: float) -> tuple[np.ndarray, np.ndarray]:
    """(T,33,3) → shape 特徴 (T, len(SHAPE_FEATURES)), speed 特徴 (T, len(SPEED_FEATURES))。"""
    hip_c = 0.5 * (p[:, N_HIP] + p[:, D_HIP])
    sh_c = 0.5 * (p[:, N_SH] + p[:, D_SH])
    torso_up = sh_c - hip_c

    # 骨盤座標系: lat = 利き手側方向（水平）, up = 鉛直上, fwd = 体の正面
    lat = p[:, D_HIP] - p[:, N_HIP]
    lat[:, 1] = 0.0
    lat = _unit(lat)
    up = np.broadcast_to(UP, lat.shape)
    fwd = _unit(np.cross(up, lat))   # x 右, y 下, z 奥の右手系で体の正面方向
    wr_rel = p[:, D_WR] - hip_c

    shoulder_line = p[:, D_SH] - p[:, N_SH]
    hip_line = p[:, D_HIP] - p[:, N_HIP]
    x_factor = _yaw(shoulder_line) - _yaw(hip_line)
    x_factor = (x_factor + 180.0) % 360.0 - 180.0

    shape = {
        "D_elbow_flex": 180.0 - _joint_angle(p, D_SH, D_EL, D_WR),
        "D_shoulder_abd": _angle(p[:, D_EL] - p[:, D_SH], p[:, D_HIP] - p[:, D_SH]),
        "D_wrist_height": -(p[:, D_WR, 1] - sh_c[:, 1]),
        "D_wrist_fwd": np.sum(wr_rel * fwd, axis=-1),
        "D_wrist_lat": np.sum(wr_rel * lat, axis=-1),
        "N_elbow_flex": 180.0 - _joint_angle(p, N_SH, N_EL, N_WR),
        "N_shoulder_abd": _angle(p[:, N_EL] - p[:, N_SH], p[:, N_HIP] - p[:, N_SH]),
        "N_wrist_height": -(p[:, N_WR, 1] - sh_c[:, 1]),
        "trunk_lean": _angle(torso_up, up),
        "x_factor": x_factor,
        "D_knee_flex": 180.0 - _joint_angle(p, D_HIP, D_KN, D_AN),
        "N_knee_flex": 180.0 - _joint_angle(p, N_HIP, N_KN, N_AN),
        "D_hip_flex": 180.0 - _angle(p[:, D_SH] - p[:, D_HIP], p[:, D_KN] - p[:, D_HIP]),
        "N_hip_flex": 180.0 - _angle(p[:, N_SH] - p[:, N_HIP], p[:, N_KN] - p[:, N_HIP]),
    }
    knee_mean = 0.5 * (shape["D_knee_flex"] + shape["N_knee_flex"])
    speed = {
        "leg_drive": np.maximum(-_deriv(knee_mean, fps), 0.0),           # 膝が伸びる向きのみ
        "pelvis_rot": np.abs(_deriv(_yaw(hip_line), fps)),
        "trunk_rot": np.abs(_deriv(_yaw(shoulder_line), fps)),
        "upper_arm_ang": _segment_angular_speed(p[:, D_EL] - p[:, D_SH], fps),
        "forearm_ang": _segment_angular_speed(p[:, D_WR] - p[:, D_EL], fps),
        "wrist_speed": np.linalg.norm(_deriv(p[:, D_WR], fps), axis=-1),
    }
    S = np.stack([shape[n] for n in SHAPE_NAMES], axis=1)
    V = np.stack([speed[n] for n in SPEED_NAMES], axis=1)
    return S, V
