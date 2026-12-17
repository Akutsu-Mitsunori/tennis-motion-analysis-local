"""既存の FastAPI アプリに組み込むためのルーター。

    from fastapi import FastAPI
    from form_analysis.api import router as form_router

    app = FastAPI()
    app.include_router(form_router, prefix="/form")

POST /form/analyze
    body: {"pose": <骨格 JSON（データセット形式 or bone_track 形式）>,
           "motion": "forehand", "view": "side_right", "handedness": "right", "variant": "typical"}
GET  /form/templates   利用できるテンプレートの一覧
"""

from __future__ import annotations

from functools import lru_cache
from typing import Literal

from fastapi import APIRouter, HTTPException
from fastapi.concurrency import run_in_threadpool
from pydantic import BaseModel, Field

from .analyzer import FormAnalyzer

router = APIRouter(tags=["form-analysis"])


@lru_cache(maxsize=1)
def get_analyzer() -> FormAnalyzer:
    """テンプレートと Step A の補正モデルは起動後の初回に 1 度だけ読み込む。"""
    return FormAnalyzer.from_dir()


class AnalyzeRequest(BaseModel):
    pose: dict = Field(..., description="1 スイング分の骨格 JSON")
    motion: str | None = Field(None, description="forehand / serve / backhand ...。省略時は pose.motion")
    view: str | None = Field(None, description="front / side_left / side_right / rear。省略時は pose.view")
    handedness: Literal["auto", "right", "left"] = Field("auto", description="ユーザープロフィールの利き手を推奨")
    variant: Literal["typical", "best"] = "typical"


@router.post("/analyze")
async def analyze(req: AnalyzeRequest) -> dict:
    try:
        # CPU 処理（数十 ms〜）なのでイベントループを塞がないようスレッドで実行
        return await run_in_threadpool(get_analyzer().analyze, req.pose, req.motion, req.handedness,
                                       req.view, req.variant)
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e)) from e


@router.get("/templates")
def templates() -> list[dict]:
    return [{"motion": m, "view": v, "variant": var, "n_clips": len(t.members)}
            for (m, v, var), t in sorted(get_analyzer().templates.items())]
