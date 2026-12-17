"""C2: 種目ごとのフェーズ（区間）検出。

キーフレーム（区間の境目）をルールで検出し、DTW の区切り（アンカー）にする。
区切ることで「テイクバックとフォロースルーが入れ替わって対応付く」ような誤対応を防ぎ、
結果をフェーズ単位で説明できるようにする。

種目を追加するときは MOTION_CONFIG に 1 項目足し、必要なら detect_keyframes に分岐を追加する。
backhand（片手・両手）はフォアハンドと同じ区切り方（手首速度ベース）で検出できる。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .features import SHAPE_NAMES, SPEED_NAMES


@dataclass(frozen=True)
class MotionConfig:
    keyframes: tuple[str, ...]          # 区間の境目（先頭 = 動き出し、末尾 = フィニッシュ）
    phases: tuple[str, ...]             # len = len(keyframes) - 1
    phase_labels: tuple[str, ...]
    phase_weights: tuple[float, ...]    # 全体スコアでの重み
    chain_start: str                    # 運動連鎖を評価する区間の開始キーフレーム
    speed_phases: tuple[str, ...]       # スピード低下を指摘するフェーズ（加速局面。他のフェーズは値の報告のみ）


GROUNDSTROKE = MotionConfig(
    keyframes=("onset", "takeback_top", "impact", "finish"),
    phases=("takeback", "forward_swing", "follow_through"),
    phase_labels=("テイクバック", "フォワードスイング", "フォロースルー"),
    phase_weights=(0.3, 0.45, 0.25),
    chain_start="takeback_top",
    speed_phases=("forward_swing",),
)

MOTION_CONFIG: dict[str, MotionConfig] = {
    "forehand": GROUNDSTROKE,
    "backhand": GROUNDSTROKE,
    "backhand_one_hand": GROUNDSTROKE,
    "backhand_two_hand": GROUNDSTROKE,
    "serve": MotionConfig(
        keyframes=("onset", "trophy", "racket_low", "impact", "finish"),
        phases=("toss_trophy", "racket_drop", "acceleration", "follow_through"),
        phase_labels=("トス〜トロフィー", "ラケットダウン", "加速〜インパクト", "フォロースルー"),
        phase_weights=(0.25, 0.25, 0.3, 0.2),
        chain_start="trophy",
        speed_phases=("racket_drop", "acceleration"),
    ),
}

_S = {n: i for i, n in enumerate(SHAPE_NAMES)}
_V = {n: i for i, n in enumerate(SPEED_NAMES)}
MIN_GAP = 2  # キーフレーム間の最小フレーム数
TAKEBACK_WINDOW = 1.0  # グラウンドストロークの解析窓（テイクバック頂点の何秒前から見るか）


def get_config(motion: str) -> MotionConfig:
    if motion not in MOTION_CONFIG:
        raise ValueError(f"未対応の種目: {motion}（対応: {', '.join(MOTION_CONFIG)}）")
    return MOTION_CONFIG[motion]


def _onset(s: np.ndarray, before: int, frac: float = 0.25) -> int:
    """before より前で、速度が立ち上がる直前のフレーム。"""
    if before <= 1:
        return 0
    m = int(np.argmax(s[:before]))
    thr = frac * s[m]
    for t in range(m, -1, -1):
        if s[t] < thr:
            return t
    return 0


def _finish(s: np.ndarray, impact: int, fps: float, frac: float = 0.2) -> int:
    thr = frac * s[impact]
    T = len(s)
    start = min(T - 1, impact + MIN_GAP)
    for t in range(start, T):
        if s[t] < thr:
            return t
    return T - 1


def _valid(kf: list[int], T: int) -> bool:
    return kf[0] >= 0 and kf[-1] <= T - 1 and all(b - a >= MIN_GAP for a, b in zip(kf, kf[1:]))


def _proportional(T: int, impact: int, n: int) -> list[int]:
    """検出に失敗したときの保険: 動き出し〜インパクトを等分。"""
    onset = max(0, impact - int(0.6 * impact))
    finish = min(T - 1, impact + max(MIN_GAP, (T - impact) // 2))
    pre = np.linspace(onset, impact, n - 1).round().astype(int).tolist()
    return pre + [finish]


def _accel_start(s: np.ndarray, lo: int, hi: int, frac: float) -> int | None:
    """[lo, hi) の中で s < frac*s[hi] となる最後のフレーム（= 最終加速の始まり）。"""
    thr = frac * s[hi]
    for t in range(hi - 1, lo - 1, -1):
        if s[t] < thr:
            return t
    return None


def detect_keyframes(motion: str, shape: np.ndarray, speed: np.ndarray, fps: float) -> tuple[list[int], bool]:
    """キーフレーム index のリストと、ルール検出に成功したかを返す。

    共通: impact = 利き手首速度の最大点（サーブは手首が最高点付近のフレームに限定）、
          finish = インパクト後に速度がピークの 20% を下回った点。
    グラウンドストローク:
      takeback_top = インパクト前 1.5 秒以内で、手首速度がピークの 35% 未満となる最後のフレーム
                     （ラケットが折り返して前へ加速し始める瞬間）
      onset        = takeback_top の TAKEBACK_WINDOW 秒前（固定）。テイクバックの始まりは速度からは
                     安定して決まらない（構えの小さな動きで前後する）ため、固定窓にして中の対応は DTW に任せる
    サーブ:
      trophy       = インパクト前 1.5 秒以内で、トスの手（非利き手首）が最も高い点
      racket_low   = trophy〜impact で利き腕の肘が最も曲がる点（ラケットダウンの底）
      onset        = トスの手が上がり始める直前
    """
    cfg = get_config(motion)
    T = shape.shape[0]
    ws = speed[:, _V["wrist_speed"]]
    margin = min(3, T // 10)
    cand = np.zeros(T, dtype=bool)
    cand[margin:T - margin] = True
    if motion == "serve":   # サーブのインパクトは打点が最も高い付近。トスやラケットダウン中の速い動きを除外
        wh = shape[:, _S["D_wrist_height"]]
        cand &= wh >= wh[cand].max() - 0.4
    impact = int(np.argmax(np.where(cand, ws, -np.inf)))
    finish = _finish(ws, impact, fps)
    lo = max(1, impact - int(1.5 * fps))

    if motion == "serve":
        nh = shape[:, _S["N_wrist_height"]]
        hi = impact - 2 * MIN_GAP
        trophy = lo + int(np.argmax(nh[lo:hi])) if hi > lo else lo
        el = shape[:, _S["D_elbow_flex"]]
        a, b = trophy + MIN_GAP, impact - MIN_GAP + 1
        racket_low = a + int(np.argmax(el[a:b])) if b > a else (trophy + impact) // 2
        onset = _onset(_toss_speed(shape, fps), trophy)
        kf = [onset, trophy, racket_low, impact, finish]
    else:
        top = _accel_start(ws, lo, impact - MIN_GAP + 1, 0.35)
        if top is None:
            top = lo + int(np.argmin(ws[lo:impact - MIN_GAP + 1]))
        onset = max(0, top - int(round(TAKEBACK_WINDOW * fps)))
        kf = [onset, top, impact, finish]

    if len(kf) != len(cfg.keyframes):
        raise AssertionError("keyframes の数が MOTION_CONFIG と一致しません")
    if _valid(kf, T):
        return kf, True
    return _proportional(T, impact, len(cfg.keyframes)), False


def _toss_speed(shape: np.ndarray, fps: float) -> np.ndarray:
    """非利き手首の上下速度の大きさ（トスの立ち上がり検出用）。"""
    return np.abs(np.gradient(shape[:, _S["N_wrist_height"]])) * fps


def phase_ranges(keyframes: list[int]) -> list[tuple[int, int]]:
    """フェーズ k = [keyframes[k], keyframes[k+1]]（両端含む）。"""
    return [(a, b) for a, b in zip(keyframes, keyframes[1:])]
