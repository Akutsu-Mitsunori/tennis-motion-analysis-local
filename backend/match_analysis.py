"""画面3: 1 ポイント〜試合の動画から、スイングを切り出してフォームを解析する。

流れ（main.py の POST /form/session から呼ぶ）:
  1. 骨格抽出（main.execute_bone_tracking, 一番手前の選手）の生の座標 img_landmarks を
     form_analysis の前処理（補正モデル refiner.pt を含む）に通して、動画全体の特徴量を計算する
  2. スイング検出: 手首速度のピーク（= インパクト）を探す
  3. 種目の自動判別: サーブ / フォア / バック（ルールベース。確信度が低いものは画面で手直しする）
  4. スイングごとに form_analysis で自分のテンプレートと比較（サーブ・フォアの両方を計算しておき、
     手直しで種目が変わっても再計算しなくてよいようにする。バックはテンプレートが無いので計測値のみ）
  5. スイングごとに mp4（ffmpeg で切り出し）と JSON（比較画面でも読める形式）を書き出す

補正モデルはこのフォーム分析の中だけで使う（画面1の解析には使わない）。
"""

from __future__ import annotations

import copy
import json
import os
import subprocess
import time
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.signal import find_peaks

from form_analysis.analyzer import FormAnalyzer
from form_analysis.features import FEATURE_INFO, SHAPE_NAMES, SPEED_NAMES, compute_features
from form_analysis.preprocess import TARGET_FPS, prepare_clip

STROKES = ("serve", "forehand", "backhand")
STROKE_LABELS = {"serve": "サーブ", "forehand": "フォアハンド", "backhand": "バックハンド"}
TEMPLATE_STROKES = ("serve", "forehand")   # form_analysis にテンプレートがある種目

# スイング検出
WRIST_PEAK_MIN = 3.5          # 手首速度ピークの下限 [体幹長/秒]。テンプレートのインパクト付近は 7〜8
MIN_SWING_GAP_S = 1.2         # 同じスイングのピークを二重に拾わないための最小間隔
MIN_COVERAGE = 0.7            # インパクト前後で人物が検出できているフレームの割合の下限
# 切り出す区間（インパクトの何秒前〜何秒後）。テンプレートの動き出し〜インパクトは約 1.0〜1.3 秒
WINDOW_S = {"serve": (2.0, 1.0), "forehand": (1.8, 1.0), "backhand": (1.8, 1.0)}
# 種目判別
SERVE_WRIST_HEIGHT = 0.5      # インパクトで利き手首が肩より体幹長の 0.5 倍以上高い → サーブ候補
SERVE_TOSS_HEIGHT = 0.3       # インパクト前 1.5 秒に非利き手首が肩より 0.3 以上上がる（トス）
LOW_CONFIDENCE = 0.7          # これ未満は「要確認」
# 追跡の途切れ（別の人物への乗り換え・映像の切り替わり）。骨格が 1 フレームで飛ぶと速度が跳ねて誤検出になる
JUMP_IOU = 0.3                # 前フレームの bbox との重なりがこれ未満 → 途切れ
JUMP_HIP = 0.6                # 腰の中心が 1 フレームで体幹長の 0.6 倍以上動く → 途切れ（全力で走っても約 0.3）
CUT_GUARD_S = 0.35            # 途切れの前後この秒数にあるピークはスイングとして扱わない
MAX_WRIST_LAT = 1.8           # 手首が腰から体幹長の 1.8 倍以上離れる → 骨格の誤検出とみなす

_S = {n: i for i, n in enumerate(SHAPE_NAMES)}
_V = {n: i for i, n in enumerate(SPEED_NAMES)}
D_WRIST = 16

# 試合の序盤と比べる計測値（テンプレートの無いバックハンドでも比べられるように、ここで計算しておく）
METRIC_SPEEDS = ["wrist_speed", "forearm_ang", "upper_arm_ang", "trunk_rot", "pelvis_rot", "leg_drive"]
METRIC_SHAPES = [("D_wrist_height", "impact"), ("D_elbow_flex", "impact"), ("trunk_lean", "impact"),
                 ("D_knee_flex", "max_before")]


@lru_cache(maxsize=1)
def get_analyzer() -> FormAnalyzer:
    """テンプレートと補正モデル（form_analysis/templates/refiner.pt）は初回に 1 度だけ読み込む。"""
    return FormAnalyzer.from_dir()


# ---------------------------------------------------------------------------
# JSON の変換
# ---------------------------------------------------------------------------

def to_dataset_format(raw_log: dict, f0: int = 0, f1: int | None = None, view: str | None = None) -> dict:
    """execute_bone_tracking の出力（全フレーム）→ form_analysis のデータセット形式。

    img_landmarks（画像全体基準の生の座標）を使う。人物が検出できなかったフレームは
    keypoints を空にし、form_analysis 側で欠損として補間させる。
    """
    meta = raw_log["metadata"]
    frames = raw_log["frames"][f0:f1]
    out = []
    for fr in frames:
        kps = []
        if fr["skeletons"] and fr["skeletons"][0].get("img_landmarks"):
            for j, (x, y, z, v) in enumerate(fr["skeletons"][0]["img_landmarks"]):
                kps.append({"id": j, "coord": {"x": x, "y": y, "z": z}, "visibility": v})
        out.append({"frame_index": fr["frame_index"], "keypoints": kps})
    return {"metadata": {"fps": meta["fps"], "resolution": meta["resolution"]},
            "fps": meta["fps"], "view": view or "unknown", "handedness": "right", "frames": out}


# ---------------------------------------------------------------------------
# スイング検出と種目判別
# ---------------------------------------------------------------------------

def _iou(a, b) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def find_tracking_cuts(raw_log: dict) -> list[int]:
    """追跡が途切れたフレーム（元動画のフレーム番号）。別の人物に乗り換えた・映像が切り替わったなど。"""
    res = raw_log["metadata"]["resolution"]
    aspect = res["height"] / res["width"]
    cuts, prev = [], None
    for fr in raw_log["frames"]:
        if not fr["skeletons"]:
            continue
        sk = fr["skeletons"][0]
        lm = np.array(sk["img_landmarks"])[:, :3]
        lm[:, 1] *= aspect
        hip = 0.5 * (lm[23] + lm[24])
        torso = np.linalg.norm(0.5 * (lm[11, :2] + lm[12, :2]) - hip[:2]) + 1e-6
        if prev is not None and fr["frame_index"] - prev[0] <= 2:
            if _iou(sk["bbox"], prev[1]) < JUMP_IOU or np.linalg.norm(hip[:2] - prev[2][:2]) / torso > JUMP_HIP:
                cuts.append(fr["frame_index"])
        prev = (fr["frame_index"], sk["bbox"], hip)
    return cuts


def detect_swings(speed: np.ndarray, detected: np.ndarray, fps: float) -> list[int]:
    """手首速度のピーク（インパクト候補）のインデックス（TARGET_FPS 基準）。"""
    ws = speed[:, _V["wrist_speed"]]
    peaks, _ = find_peaks(ws, height=WRIST_PEAK_MIN, distance=max(1, int(MIN_SWING_GAP_S * fps)),
                          prominence=WRIST_PEAK_MIN * 0.6)
    keep = []
    for i in peaks:
        a, b = max(0, i - int(0.5 * fps)), min(len(ws), i + int(0.2 * fps) + 1)
        if detected[a:b].mean() >= MIN_COVERAGE:
            keep.append(int(i))
    return keep


def classify_stroke(coords: np.ndarray, shape: np.ndarray, i: int, fps: float) -> dict:
    """ルールベースの種目判別。後方からの撮影・右利きを前提にする。

    サーブ   : インパクトで利き手首が頭上にあり、その前にトスの手が上がっている
    フォア/バック: インパクト前（テイクバック〜振り出し）に利き手首が体の右側（フォア）/ 左側（バック）にある。
                後方から撮ると選手の右側は画像の右側なので、奥行き (z) を使わず画像の x だけで判定できる。
    """
    T = shape.shape[0]
    a = max(0, i - 2)
    b = min(T, i + 3)
    wrist_h = float(shape[a:b, _S["D_wrist_height"]].max())
    toss = float(shape[max(0, i - int(1.5 * fps)):i + 1, _S["N_wrist_height"]].max())
    ta, tb = max(0, i - int(0.6 * fps)), max(1, i - int(0.15 * fps))
    lat = float(np.mean(coords[ta:tb, D_WRIST, 0]))   # 腰中心が原点。+ = 画像の右 = 選手の右

    if wrist_h >= SERVE_WRIST_HEIGHT and toss >= SERVE_TOSS_HEIGHT:
        stroke = "serve"
        conf = 0.5 + 0.5 * min(1.0, (wrist_h - SERVE_WRIST_HEIGHT) / 0.5) * min(1.0, (toss - SERVE_TOSS_HEIGHT) / 0.3 + 0.3)
        reason = f"インパクトで手首が肩より {wrist_h:.2f}（体幹長比）高く、トスの手も上がっている"
    else:
        stroke = "forehand" if lat >= 0 else "backhand"
        conf = 0.5 + 0.5 * min(1.0, abs(lat) / 0.6)
        side = "右" if lat >= 0 else "左"
        reason = f"インパクト前に手首が体の{side}側（腰から {abs(lat):.2f} 体幹長）にある"
        if wrist_h >= SERVE_WRIST_HEIGHT:
            conf = min(conf, 0.6)
            reason += "。ただし手首が高く、サーブの可能性もある"
    return {"stroke": stroke, "confidence": round(float(conf), 2), "needs_review": conf < LOW_CONFIDENCE,
            "reason": reason, "evidence": {"wrist_height_at_impact": round(wrist_h, 3),
                                           "toss_height": round(toss, 3), "wrist_lateral": round(lat, 3)}}


def refine_with_templates(cls: dict, analyses: dict) -> dict:
    """ルールで迷ったサーブ/フォアは、テンプレートとの類似度が高い方を採る。

    手首が高い位置にあるとき（ハイボールのフォアかサーブか）だけ使う。フォア/バックの区別は
    バックのテンプレートが無いのでルールのまま。
    """
    if not cls["needs_review"] or cls["evidence"]["wrist_height_at_impact"] < SERVE_WRIST_HEIGHT:
        return cls
    sim = {m: (analyses.get(m) or {}).get("overall_similarity") for m in TEMPLATE_STROKES}
    if any(v is None for v in sim.values()):
        return cls
    best = max(sim, key=sim.get)
    margin = abs(sim["serve"] - sim["forehand"])
    if margin < 5:
        return cls
    cls = dict(cls)
    cls["stroke"] = best
    cls["confidence"] = round(min(0.69, 0.5 + margin / 100), 2)   # 推定なので「要確認」のまま
    cls["reason"] += f"。テンプレートの類似度がサーブ {sim['serve']:.0f} 点・フォア {sim['forehand']:.0f} 点なので{STROKE_LABELS[best]}と推定"
    return cls


def swing_metrics(shape: np.ndarray, speed: np.ndarray, i: int, fps: float) -> dict:
    """試合の序盤との比較用の計測値（種目によらず同じ定義）。"""
    T = shape.shape[0]
    a, b = max(0, i - int(1.0 * fps)), min(T, i + int(0.15 * fps) + 1)
    out = {}
    for n in METRIC_SPEEDS:
        info = FEATURE_INFO[n]
        out[n] = {"value": round(float(speed[a:b, _V[n]].max()), 3), "label": info.label, "unit": info.unit,
                  "kind": "speed"}
    for n, how in METRIC_SHAPES:
        info = FEATURE_INFO[n]
        if how == "impact":
            v = float(shape[max(0, i - 1):min(T, i + 2), _S[n]].mean())
            label = f"{info.label}（インパクト）"
        else:
            v = float(shape[a:i + 1, _S[n]].max())
            label = f"{info.label}（インパクト前の最大）"
        out[n] = {"value": round(v, 3), "label": label, "unit": info.unit, "kind": "shape"}
    return out


# ---------------------------------------------------------------------------
# 書き出し
# ---------------------------------------------------------------------------

def cut_clip(src: str, dst: Path, t0: float, t1: float) -> bool:
    """ブラウザで再生できる H.264 の mp4 として切り出す（音声なし）。"""
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-ss", f"{t0:.3f}", "-i", src, "-t", f"{t1 - t0:.3f}",
           "-an", "-c:v", "libx264", "-preset", "veryfast", "-crf", "23", "-pix_fmt", "yuv420p",
           "-movflags", "+faststart", str(dst)]
    try:
        subprocess.run(cmd, check=True, timeout=120)
        return True
    except (subprocess.SubprocessError, FileNotFoundError) as e:
        print(f"[match_analysis] ffmpeg failed: {e}")
        return False


def swing_json(normalized: dict, f0: int, f1: int, t0: float, extra_meta: dict) -> dict:
    """比較画面でもそのまま読める形式（metadata + frames）。clip_time は切り出した mp4 の再生位置。"""
    frames = []
    for fr in normalized["frames"]:
        if f0 <= fr["frame_index"] <= f1:
            fr = copy.deepcopy(fr)
            fr["clip_time"] = round(fr["timestamp"] - t0, 4)
            frames.append(fr)
    meta = {**copy.deepcopy(normalized["metadata"]), **extra_meta}
    return {"metadata": meta, "frames": frames}


def _compact_analysis(res: dict) -> dict:
    """画面に出す分だけ残す（DTW の対応付けなど大きいものは落とす）。"""
    keep = ("motion", "template", "overall_similarity", "typicality_percentile", "speed_index", "worst_phase",
            "phases", "kinetic_chain", "flags", "summary", "warnings")
    out = {k: res.get(k) for k in keep}
    out["keyframes"] = res.get("input", {}).get("keyframes")
    for ph in out.get("phases") or []:
        ph.pop("path", None)
        ph.pop("alignment", None)
    return out


# ---------------------------------------------------------------------------
# まとめ
# ---------------------------------------------------------------------------

def analyze_session(video_path: str, raw_log: dict, normalized: dict, out_dir: Path, url_prefix: str,
                    view: str = "rear", source_name: str = "", progress_cb=None) -> dict:
    t_start = time.perf_counter()
    out_dir.mkdir(parents=True, exist_ok=True)
    analyzer = get_analyzer()
    meta = raw_log["metadata"]
    fps_raw = float(meta["fps"])
    n_raw = len(raw_log["frames"])
    warnings: list[str] = []
    if analyzer.refiner is None:
        warnings.append("補正モデル (refiner.pt) が見つからないため、奥行きの補正なしで解析しました。点数が低めに出ます。")

    # 1. 動画全体の前処理と特徴量（TARGET_FPS = 30fps にリサンプルされる）
    full = to_dataset_format(raw_log, view=view)
    clip = prepare_clip(full, motion="serve", handedness="right", refiner=analyzer.refiner, name="session")
    fps = clip.fps
    shape, speed = compute_features(clip.coords, fps)
    T = shape.shape[0]
    det_raw = np.array([bool(fr["skeletons"]) for fr in raw_log["frames"]], dtype=float)
    det = det_raw[np.clip(np.round(np.arange(T) / fps * fps_raw).astype(int), 0, n_raw - 1)]
    if det_raw.mean() < 0.5:
        warnings.append(f"人物を検出できたフレームが {det_raw.mean() * 100:.0f}% しかありません。撮影位置を確認してください。")

    # 2. スイング検出（追跡が途切れた前後は除外）
    cuts = find_tracking_cuts(raw_log)
    cut_t = np.array([c / fps_raw for c in cuts])
    impacts = [i for i in detect_swings(speed, det, fps)
               if not len(cut_t) or np.min(np.abs(cut_t - i / fps)) > CUT_GUARD_S]
    if len(cuts) > 3:
        warnings.append(f"追跡が {len(cuts)} 回途切れました（別の人物への乗り換えや映像の切り替わり）。"
                        "その前後のスイングは検出から外しています。")
    if not impacts:
        warnings.append("スイングを検出できませんでした（手首の速さが基準に届きませんでした）。")

    swings = []
    for n_done, i in enumerate(impacts):
        if progress_cb is not None:
            progress_cb(n_done, len(impacts))
        k = len(swings) + 1
        cls = classify_stroke(clip.coords, shape, i, fps)
        if abs(cls["evidence"]["wrist_lateral"]) > MAX_WRIST_LAT:
            continue   # 骨格の誤検出
        before, after = WINDOW_S[cls["stroke"]]
        t_imp = i / fps
        t0, t1 = max(0.0, t_imp - before), min((n_raw - 1) / fps_raw, t_imp + after)
        f0, f1 = int(round(t0 * fps_raw)), int(round(t1 * fps_raw))

        window = to_dataset_format(raw_log, f0, f1 + 1, view=view)
        analyses = {}
        for m in TEMPLATE_STROKES:
            try:
                analyses[m] = _compact_analysis(analyzer.analyze(window, motion=m, view=view, handedness="right"))
            except Exception as e:   # 区間が短すぎるなど
                analyses[m] = {"error": str(e)}
        analyses["backhand"] = None
        cls = refine_with_templates(cls, analyses)

        name = f"swing_{k:02d}"
        clip_ok = cut_clip(video_path, out_dir / f"{name}.mp4", t0, t1)
        sj = swing_json(normalized, f0, f1, t0, {
            "source_video": source_name, "swing_index": k, "stroke_auto": cls["stroke"],
            "window": {"start": round(t0, 3), "end": round(t1, 3), "impact": round(t_imp, 3)}})
        with open(out_dir / f"{name}.json", "w", encoding="utf-8") as f:
            json.dump(sj, f, ensure_ascii=False)

        swings.append({
            "index": k,
            "impact_time": round(t_imp, 3),
            "start_time": round(t0, 3),
            "end_time": round(t1, 3),
            "frames": [f0, f1],
            "stroke_auto": cls["stroke"],
            "confidence": cls["confidence"],
            "needs_review": cls["needs_review"],
            "reason": cls["reason"],
            "evidence": cls["evidence"],
            "wrist_peak": round(float(speed[i, _V["wrist_speed"]]), 3),
            "metrics": swing_metrics(shape, speed, i, fps),
            "analyses": analyses,
            "clip_url": f"{url_prefix}/{name}.mp4" if clip_ok else None,
            "json_url": f"{url_prefix}/{name}.json",
        })

    # 3. 全体の手首速度（タイムラインの背景に描く）
    step = max(1, int(round(fps / 10)))
    trace = [{"t": round(j / fps, 2), "wrist_speed": round(float(speed[j, _V["wrist_speed"]]), 2),
              "detected": bool(det[j] > 0.5)} for j in range(0, T, step)]

    session = {
        "version": 1,
        "source_video": source_name,
        "view": view,
        "handedness": "right",
        "video": {"fps": fps_raw, "frames": n_raw, "duration": round(n_raw / fps_raw, 3),
                  "resolution": meta["resolution"]},
        "detection": {"person_select": meta.get("person_select"), "detected_ratio": round(float(det_raw.mean()), 3),
                      "tracking_cuts": [round(c / fps_raw, 3) for c in cuts],
                      "wrist_peak_min": WRIST_PEAK_MIN, "min_swing_gap_s": MIN_SWING_GAP_S},
        "refined": analyzer.refiner is not None,
        "stroke_labels": STROKE_LABELS,
        "template_strokes": list(TEMPLATE_STROKES),
        "swings": swings,
        "wrist_trace": trace,
        "warnings": warnings,
        "elapsed_s": round(time.perf_counter() - t_start, 2),
    }
    with open(out_dir / "session.json", "w", encoding="utf-8") as f:
        json.dump(session, f, ensure_ascii=False)
    return session


def reanalyze(session_dir: str | Path) -> dict:
    """保存済みの raw.json から分析だけやり直す（骨格抽出をやり直さない）。

        docker compose exec backend python -m match_analysis outputs/sessions/<session_id>
    """
    import main   # 循環 import を避けるためここで読み込む（apply_spatial_normalization_and_filter）

    d = Path(session_dir)
    with open(d / "raw.json", encoding="utf-8") as f:
        raw_log = json.load(f)
    with open(d / "session.json", encoding="utf-8") as f:
        old = json.load(f)
    src = next(d.glob("source.*"))
    normalized = main.apply_spatial_normalization_and_filter(copy.deepcopy(raw_log), window_length=5, polyorder=2)
    session = analyze_session(str(src), raw_log, normalized, d, url_prefix=f"/sessions/{d.name}",
                              view=old.get("view", "rear"), source_name=old.get("source_video", ""))
    session["session_id"] = d.name
    session["source_url"] = f"/sessions/{d.name}/{src.name}"
    with open(d / "session.json", "w", encoding="utf-8") as f:
        json.dump(session, f, ensure_ascii=False)
    return session


def outputs_root() -> Path:
    root = Path(os.environ.get("MATCH_OUTPUT_DIR", Path(__file__).resolve().parent / "outputs" / "sessions"))
    root.mkdir(parents=True, exist_ok=True)
    return root


if __name__ == "__main__":
    import sys

    res = reanalyze(sys.argv[1])
    for sw in res["swings"]:
        print(sw["index"], sw["impact_time"], sw["stroke_auto"], sw["confidence"], sw["reason"])
