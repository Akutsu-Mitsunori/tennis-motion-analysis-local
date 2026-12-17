"""C3: キーフレームで区切った区間ごとの DTW と、DBA（DTW 重心平均）によるテンプレート平均化。

区切り付き DTW: 区間 k 同士だけを対応付ける。区間端（キーフレーム）は必ず対応するので、
  テイクバックの長さが違っても、インパクトはインパクトに揃う。
帯域制約: 対角線（区間長の比で傾きを補正）から一定幅以内だけを探索し、極端な伸縮を防ぐ。
"""

from __future__ import annotations

import numpy as np

BAND_RATIO = 0.35   # 帯域幅 = 区間長の 35%


def _band_mask(n: int, m: int, ratio: float = BAND_RATIO) -> np.ndarray:
    i = np.arange(n)[:, None] * (m - 1) / max(n - 1, 1)
    j = np.arange(m)[None, :]
    r = max(2.0, ratio * max(n, m))
    return np.abs(i - j) <= r


def dtw(x: np.ndarray, y: np.ndarray, w: np.ndarray | None = None,
        band: float = BAND_RATIO) -> tuple[float, list[tuple[int, int]]]:
    """多変量 DTW。x (n,F), y (m,F), 特徴量重み w (F,)。

    返り値: (経路上の平均コスト, 対応 [(i, j), ...])。コストは重み付き二乗距離 / sum(w)。
    """
    n, m = len(x), len(y)
    w = np.ones(x.shape[1]) if w is None else w
    C = (((x[:, None, :] - y[None, :, :]) ** 2) * w).sum(-1) / w.sum()
    C = np.where(_band_mask(n, m, band), C, np.inf)
    D = np.full((n + 1, m + 1), np.inf)
    D[0, 0] = 0.0
    for i in range(1, n + 1):
        Ci = C[i - 1]
        Dp = D[i - 1]
        Di = D[i]
        for j in range(1, m + 1):
            c = Ci[j - 1]
            if c == np.inf:
                continue
            a, b, d = Dp[j - 1], Dp[j], Di[j - 1]
            Di[j] = c + (a if a <= b and a <= d else (b if b <= d else d))
    # 経路の復元
    i, j = n, m
    path = [(i - 1, j - 1)]
    while i > 1 or j > 1:
        cand = ((D[i - 1, j - 1], i - 1, j - 1), (D[i - 1, j], i - 1, j), (D[i, j - 1], i, j - 1))
        _, i, j = min(cand, key=lambda t: t[0])
        path.append((i - 1, j - 1))
    path.reverse()
    cost = sum(C[a, b] for a, b in path) / len(path)
    return float(cost), path


def segment(x: np.ndarray, keyframes: list[int]) -> list[np.ndarray]:
    """keyframes で区切った区間（両端含む）のリスト。"""
    return [x[a:b + 1] for a, b in zip(keyframes, keyframes[1:])]


def piecewise_dtw(xq: np.ndarray, kq: list[int], xt: np.ndarray, kt: list[int],
                  w: np.ndarray | None = None) -> tuple[float, list[tuple[int, int]], list[float]]:
    """区間ごとに DTW し、元の index で経路をつなぐ。

    返り値: (全体の平均コスト, 経路 [(i_query, j_template)], 区間ごとのコスト)
    """
    total_cost, total_len = 0.0, 0
    path: list[tuple[int, int]] = []
    seg_costs = []
    for k, (sq, st) in enumerate(zip(segment(xq, kq), segment(xt, kt))):
        c, p = dtw(sq, st, w)
        seg_costs.append(c)
        total_cost += c * len(p)
        total_len += len(p)
        p = [(a + kq[k], b + kt[k]) for a, b in p]
        path.extend(p[1:] if k > 0 else p)   # 境界の対応は前の区間と重複するので除く
    return total_cost / max(total_len, 1), path, seg_costs


def warp_to_template(xq: np.ndarray, path: list[tuple[int, int]], length: int) -> np.ndarray:
    """経路に沿って query をテンプレートの時間軸 (length) に写す（対応フレームの平均）。"""
    out = np.zeros((length, xq.shape[1]))
    cnt = np.zeros(length)
    for i, j in path:
        out[j] += xq[i]
        cnt[j] += 1
    return out / np.maximum(cnt, 1)[:, None]


def dba(seqs: list[np.ndarray], keyframes: list[list[int]], init: int, w: np.ndarray | None = None,
        n_iter: int = 10, tol: float = 1e-4) -> tuple[np.ndarray, np.ndarray, list[int]]:
    """区切り付き DBA。

    seqs[init] を初期値（=時間軸の長さとキーフレーム位置の基準）とし、全系列を区間ごとに DTW で
    揃えて平均することを繰り返す。各系列は 1 票ずつ（長い系列が重くならない）。

    返り値: 平均系列 (L,F), 系列間の標準偏差 (L,F), テンプレート上のキーフレーム
    """
    kt = list(keyframes[init])
    off = kt[0]
    avg = seqs[init][kt[0]:kt[-1] + 1].copy()
    kt = [k - off for k in kt]
    L = len(avg)
    prev = np.inf
    for _ in range(n_iter):
        warped = []
        cost_sum = 0.0
        for x, kq in zip(seqs, keyframes):
            c, path, _ = piecewise_dtw(x, kq, avg, kt, w)
            cost_sum += c
            warped.append(warp_to_template(x, path, L))
        avg = np.mean(warped, axis=0)
        if abs(prev - cost_sum) < tol * max(prev, 1e-9):
            break
        prev = cost_sum
    return avg, np.std(warped, axis=0, ddof=1 if len(seqs) > 1 else 0), kt
