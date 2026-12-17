"""データセットから基準テンプレートを作る。

    python -m form_analysis.build_templates                       # 既定: 右利き、Step A 補正あり
    python -m form_analysis.build_templates --no-refine           # Step A の補正モデルを使わない
    python -m form_analysis.build_templates --motions forehand
    form-analysis-build --data-dir my_data/ --out-dir my_templates/   # pip install したパッケージから

出力（--out-dir, 既定 form_analysis/templates/）:
    {motion}__{view}__{variant}.json   テンプレート（view = all / front / side_left / ...、variant = typical / best）
    report_{motion}.json               外れ値・クラスタ・クリップの総合評価
    refiner.pt                         テンプレート作成に使った Step A の補正モデル（解析時も同じものを使う）

補正モデルは --refiner、無ければ FORM_ANALYSIS_REFINER_CKPT → skeleton_correction/outputs/best.pt
→ 同梱の templates/refiner.pt の順に探す。
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import time
from collections import defaultdict
from pathlib import Path

from .analyzer import DEFAULT_TEMPLATE_DIR
from .phases import MOTION_CONFIG
from .preprocess import DEV_REFINER_CKPT, REFINER_FILENAME, REPO_ROOT, load_refiner, prepare_clip
from .scoring import ClipFeatures
from .templates import build_templates

DEFAULT_DATA_DIR = REPO_ROOT / "docs" / "dataset_memo" / "json"


def find_build_refiner(explicit: Path | None = None) -> Path | None:
    """テンプレート作成に使う補正モデル。再学習した best.pt を同梱のものより優先する。"""
    env = os.environ.get("FORM_ANALYSIS_REFINER_CKPT")
    for p in (explicit, Path(env) if env else None, DEV_REFINER_CKPT, DEFAULT_TEMPLATE_DIR / REFINER_FILENAME):
        if p is not None and p.exists():
            return p
    return None


def load_clip_features(data_dir: Path, handedness: str, refiner_ckpt: Path | None,
                       motions: list[str] | None = None):
    refiner = load_refiner(refiner_ckpt) if refiner_ckpt else None
    by_motion = defaultdict(list)
    for p in sorted(Path(data_dir).glob("*.json")):
        clip = prepare_clip(p, handedness=handedness, refiner=refiner)
        if clip.motion not in MOTION_CONFIG or (motions and clip.motion not in motions):
            continue
        by_motion[clip.motion].append(ClipFeatures.from_clip(clip))
    return by_motion


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", type=Path, default=None,
                    help="骨格 JSON のフォルダ（リポジトリ内では既定 docs/dataset_memo/json）")
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_TEMPLATE_DIR)
    ap.add_argument("--handedness", default="right", choices=["right", "left", "auto"],
                    help="データセットの選手の利き手（既定 right）")
    ap.add_argument("--refiner", type=Path, default=None, help="Step A の補正モデル (.pt)")
    ap.add_argument("--no-refine", action="store_true")
    ap.add_argument("--motions", nargs="*")
    args = ap.parse_args()

    data_dir = args.data_dir or DEFAULT_DATA_DIR
    if not data_dir.is_dir():
        ap.error(f"データのフォルダがありません: {data_dir}（--data-dir で指定してください）")
    refiner_ckpt = None
    if not args.no_refine:
        refiner_ckpt = find_build_refiner(args.refiner)
        if refiner_ckpt is None:
            print("[warn] Step A の補正モデルが見つからないため補正なしで続行します。"
                  " --refiner で指定するか、python skeleton_correction/train_prototype.py を実行してください。")

    t0 = time.time()
    by_motion = load_clip_features(data_dir, args.handedness, refiner_ckpt, args.motions)
    if not by_motion:
        ap.error(f"対応する種目のデータがありません: {data_dir}（対応: {', '.join(MOTION_CONFIG)}）")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for old in args.out_dir.glob("*.json"):
        old.unlink()   # 古いテンプレート（視点や種目が変わった場合）を残さない
    out_refiner = args.out_dir / REFINER_FILENAME
    if refiner_ckpt is None:
        out_refiner.unlink(missing_ok=True)
    elif refiner_ckpt.resolve() != out_refiner.resolve():
        shutil.copyfile(refiner_ckpt, out_refiner)   # テンプレートと補正モデルを組にしておく
    for motion, cfs in sorted(by_motion.items()):
        templates, report = build_templates(motion, cfs)
        for (view, variant), t in templates.items():
            t.save(args.out_dir / f"{motion}__{view}__{variant}.json")
        with open(args.out_dir / f"report_{motion}.json", "w", encoding="utf-8") as f:
            json.dump(report, f, ensure_ascii=False, indent=1)

        print(f"\n=== {motion}: {report['n_clips']} clips ===")
        for o in report["outliers"]:
            print(f"  外れ値: {o['name']} ({o['view']}) 理由={o['reason']} 手首速度ピーク={o['peak_wrist_speed']}")
        print(f"  クラスタ数: {report['n_clusters']} (silhouette={report['silhouette']})")
        for k, row in report["cluster_by_view"].items():
            print(f"    {k}: {row}")
        print(f"  テンプレート: {', '.join(f'{k}({len(v)})' for k, v in report['templates'].items())}")
        for view, ranking in report["rankings"].items():
            print(f"  [{view}] rank name            view        sim  wrist  composite  best")
            for r in ranking:
                print(f"  {'':{len(view) + 2}s} {r['rank']:4d} {r['name']:15s} {r['view']:10s} "
                      f"{r['similarity_to_typical']:5.1f} {r['peak_wrist_speed']:5.2f}  {r['composite']:+.2f}"
                      f"      {'*' if r['in_best'] else ''}")
    print(f"\n[done] {time.time() - t0:.1f}s → {args.out_dir}"
          f"（補正モデル: {refiner_ckpt or 'なし'}）")


if __name__ == "__main__":
    main()
