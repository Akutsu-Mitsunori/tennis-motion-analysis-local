"""FastAPI などから呼ぶ推論クラス。

    analyzer = FormAnalyzer.from_dir()                       # 起動時に 1 回（同梱のテンプレート + 補正モデル）
    result = analyzer.analyze(pose_json, motion="forehand", handedness="right", view="side_right")

テンプレートは (種目, 視点, 種類) ごと。入力と同じ視点のテンプレートがあればそれを、
無ければ全視点 ("all") のテンプレートを使う（視点が違うと単眼 3D の系統誤差でスコアが下がるため）。

pose_json はデータセット形式・inference/bone_track.py 形式のどちらの dict でもよい。
1 スイング（〜数秒）の解析は CPU で数十〜百ミリ秒程度（Step A の補正モデルを含む）。
"""

from __future__ import annotations

import os
import time
from pathlib import Path

from .features import FEATURE_INFO
from .phases import MOTION_CONFIG
from .preprocess import MotionClip, default_refiner_ckpt, load_refiner, prepare_clip
from .scoring import ClipFeatures, compare
from .templates import Template

DEFAULT_TEMPLATE_DIR = Path(__file__).resolve().parent / "templates"   # パッケージに同梱したテンプレート


def default_template_dir() -> Path:
    """環境変数 FORM_ANALYSIS_TEMPLATE_DIR があればそこ、無ければ同梱のテンプレート。"""
    env = os.environ.get("FORM_ANALYSIS_TEMPLATE_DIR")
    return Path(env) if env else DEFAULT_TEMPLATE_DIR
LOW_WRIST_CONF = 0.2   # visibility ≈ 0.58 に相当

GROUP_LABELS = {
    "dominant_elbow": "利き腕の肘", "dominant_shoulder": "利き腕の肩", "dominant_wrist": "利き手首",
    "non_dominant_arm": "非利き腕", "trunk": "体幹", "legs": "下半身", "pelvis": "骨盤",
}


class FormAnalyzer:
    def __init__(self, templates: dict[tuple[str, str, str], Template], refiner="default"):
        if not templates:
            raise ValueError("テンプレートがありません。python -m form_analysis.build_templates を実行してください")
        self.templates = templates
        self.refiner = load_refiner() if refiner == "default" else refiner

    @classmethod
    def from_dir(cls, template_dir: str | Path | None = None, refiner="default") -> "FormAnalyzer":
        """template_dir を省略すると FORM_ANALYSIS_TEMPLATE_DIR、無ければ同梱のテンプレート。

        refiner="default" なら、テンプレートと同じフォルダの refiner.pt（テンプレート作成時の補正モデル）を使う。
        """
        template_dir = Path(template_dir) if template_dir else default_template_dir()
        if refiner == "default":
            refiner = load_refiner(default_refiner_ckpt(template_dir))
        templates = {}
        for p in sorted(Path(template_dir).glob("*.json")):
            if p.name.startswith("report_"):
                continue
            t = Template.load(p)
            templates[(t.motion, t.view, t.variant)] = t
        return cls(templates, refiner)

    @property
    def motions(self) -> list[str]:
        return sorted({m for m, _, _ in self.templates})

    def select_template(self, motion: str, view: str | None, variant: str) -> Template:
        for key in ((motion, view, variant), (motion, "all", variant)):
            if key in self.templates:
                return self.templates[key]
        raise ValueError(f"テンプレートがありません: {motion}/{variant}"
                         f"（あるもの: {sorted({f'{m}/{va}' for m, _, va in self.templates})}）")

    def analyze(self, pose_json: dict, motion: str | None = None, handedness: str = "auto",
                view: str | None = None, variant: str = "typical") -> dict:
        """1 スイング分の骨格 JSON を解析する。

        motion / view を省略すると JSON の "motion" / "view" を使う。
        variant: "typical"（普段の自分）/ "best"（調子の良いときの自分）
        """
        t0 = time.perf_counter()
        clip = prepare_clip(pose_json, motion=motion, handedness=handedness, refiner=self.refiner)
        if view:
            clip.view = view
        return self.analyze_clip(clip, variant=variant, _t0=t0)

    def analyze_clip(self, clip: MotionClip, variant: str = "typical", template: Template | None = None,
                     _t0: float | None = None) -> dict:
        t0 = _t0 if _t0 is not None else time.perf_counter()
        motion = clip.motion
        if motion not in MOTION_CONFIG:
            raise ValueError(f"未対応の種目: {motion}（対応: {', '.join(MOTION_CONFIG)}）")
        template = template or self.select_template(motion, clip.view, variant)
        cf = ClipFeatures.from_clip(clip, motion)
        result = compare(template, cf)

        warnings = []
        if not clip.refined:
            warnings.append("Step A の補正モデル (refiner.pt) が見つからないため、奥行きの補正なしで解析しました。"
                            "テンプレートは補正ありで作っているので、スコアが低めに出ます。")
        if template.view == "all" and clip.view not in template.views:
            warnings.append(f"視点 '{clip.view}' のテンプレートが無いため全視点のテンプレートと比較しました。"
                            "撮影位置が違うとスコアが低めに出ます。")
        elif template.view == "all":
            warnings.append("視点別テンプレートが無いため全視点のテンプレートと比較しました。")
        if not cf.keyframes_ok:
            warnings.append("フェーズの自動検出に失敗したため、時間比率で区切っています。")
        if cf.dominant_wrist_conf < LOW_WRIST_CONF:
            warnings.append("利き手首の検出信頼度が低いです（撮影角度で体に隠れている可能性）。結果の信頼性が下がります。")
        if clip.handedness_source == "auto_uncertain":
            warnings.append("利き手を自動判定できなかったため右利きとして解析しました。handedness を指定してください。")

        return {
            "motion": motion,
            "template": {"variant": template.variant, "view": template.view, "n_clips": len(template.members)},
            "input": {"name": clip.name, "view": clip.view, "frames": clip.num_frames,
                      "handedness": clip.handedness, "handedness_source": clip.handedness_source,
                      "spatially_refined": clip.refined, "keyframes": dict(zip(MOTION_CONFIG[motion].keyframes,
                                                                              cf.keyframes))},
            **result,
            "summary": summarize(result),
            "warnings": warnings,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 1),
        }


def _phase_label(result: dict, name: str) -> str:
    return next(p["label"] for p in result["phases"] if p["name"] == name)


def summarize(result: dict, max_items: int = 4) -> list[str]:
    """フロントエンドにそのまま出せる短い日本語の指摘。"""
    tp = result["typicality_percentile"]
    msgs = [f"総合類似度 {result['overall_similarity']:.0f} 点"
            + (f"（基準に使ったスイングの {tp:.0f}% より基準に近い）。" if tp is not None else "。")]
    seen = set()
    for f in result["flags"]:
        if len(msgs) > max_items:
            break
        ph = _phase_label(result, f["phase"])
        if f["type"] == "shape":
            key = (f["phase"], FEATURE_INFO[f["feature"]].group)
            if key in seen:
                continue
            seen.add(key)
            unit = "°" if f["unit"] == "deg" else "（体幹長比）"
            msgs.append(f"{ph}: {f['label']}が普段と {f['mean_diff']:+.2f}{unit} 違います（z={f['z']:+.1f}）。")
        elif f["type"] == "speed_drop":
            msgs.append(f"{ph}: {f['label']}が普段の {f['ratio'] * 100:.0f}% に低下しています。")
        elif f["type"] == "tempo":
            word = "長く" if f["ratio"] > 1 else "短く"
            msgs.append(f"{ph}の時間が普段の {f['ratio']:.2f} 倍に{word}なっています。")
        elif f["type"] == "kinetic_chain":
            msgs.append("運動連鎖の順序（骨盤→体幹→上腕→前腕→手首）が崩れています。")
    if len(msgs) == 1:
        msgs.append("目立った崩れはありません。")
    return msgs
