"""Gemini API Token, Cost Ledger, Real-Time SSE Stream, Flex Settings & Upfront Cost Estimates Router."""

from __future__ import annotations

import json

from fastapi import APIRouter, Query
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from app.core.cost_tracker import (
    StageCostEstimateItem,
    StudioBillingSettings,
    UsageSummaryOut,
    estimate_stage_costs,
    get_billing_settings,
    get_usage_summary,
    subscribe_usage_events,
    update_billing_settings,
)

router = APIRouter(prefix="/api/usage", tags=["usage"])


class BillingSettingsPatch(BaseModel):
    service_tier: str | None = None
    thinking_level: str | None = None
    allow_paid_ai_broll: bool | None = None
    project_spend_cap_inr: float | None = None
    monthly_spend_cap_inr: float | None = None


@router.get("", response_model=UsageSummaryOut)
def read_api_usage(project_id: str | None = Query(default=None)) -> UsageSummaryOut:
    return get_usage_summary(project_id=project_id)


@router.get("/stream")
async def stream_api_usage(project_id: str | None = Query(default=None)):
    """Real-time SSE stream pushing updated API cost summaries immediately as each AI reply arrives."""

    async def event_generator():
        async for payload in subscribe_usage_events(project_id=project_id):
            yield f"data: {json.dumps(payload)}\n\n"

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache, no-transform",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@router.get("/settings", response_model=StudioBillingSettings)
def read_billing_settings() -> StudioBillingSettings:
    return get_billing_settings()


@router.patch("/settings", response_model=StudioBillingSettings)
def patch_billing_settings(body: BillingSettingsPatch) -> StudioBillingSettings:
    return update_billing_settings(body.model_dump(exclude_none=True))


@router.get("/estimates", response_model=list[StageCostEstimateItem])
def read_stage_cost_estimates(
    clip_count: int = Query(default=10, ge=1, le=500),
    short_count: int = Query(default=3, ge=1, le=20),
    avg_clip_sec: float = Query(default=45.0, ge=5.0, le=1800.0),
) -> list[StageCostEstimateItem]:
    return estimate_stage_costs(clip_count=clip_count, short_count=short_count, avg_clip_sec=avg_clip_sec)
