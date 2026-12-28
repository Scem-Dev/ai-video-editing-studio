"""1-Click Full Autopilot API Router: 720p Draft-First approval gate, 1080p/4K HQ render, checkpoints & Stop."""

from __future__ import annotations

from typing import Literal

from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from app.core.queue import ProgressCallback, task_queue
from app.db.database import get_db
from app.db.models import Job, Project
from app.schemas.media import JobOut

router = APIRouter(prefix="/api/projects/{project_id}/autopilot", tags=["autopilot"])


class AutopilotRunRequest(BaseModel):
    max_shorts: int | None = Field(default=None, ge=1, le=60)
    max_ai_check_mb: float = Field(default=18.0, ge=5.0, le=19.0)
    pacing_speed: float = Field(default=1.06, ge=0.90, le=1.25)
    force_replan: bool = False
    auto_save: bool = True
    resume_from_checkpoint: bool = False
    reset_from_scratch: bool = False
    master_quality: Literal["720p", "1080p", "4k"] = "1080p"
    auto_render_high_quality: bool = False
    single_stitched_aroll: bool = False
    force_vertical_9_16: bool = True
    enable_veo_broll: bool = False
    enable_story_breather_pauses: bool = False
    enable_split_screen_hook: bool = False
    enable_follow_cta: bool = True
    follow_handle: str = ""
    enable_visual_qa: bool = True
    export_davinci_package: bool = False
    color_palette_id: str | None = Field(default=None, max_length=48)
    subtitle_style_override: Literal[
        "auto", "cinematic_dual_font", "cinematic_two_line", "cinematic_word_highlight"
    ] = "auto"


class AutopilotRenderHQRequest(BaseModel):
    selected_short_ids: list[str] = Field(min_length=1)
    master_quality: Literal["1080p", "4k"] = "1080p"


@router.get("/status")
async def get_autopilot_status(project_id: str, db: Session = Depends(get_db)):
    """Return active running Autopilot/HQ job (for tab reconnect), interrupted checkpoint, & 720p approval manifest."""
    project = db.get(Project, project_id)
    if not project:
        raise HTTPException(status_code=404, detail="Project not found")

    from app.services.autopilot import load_autopilot_checkpoint, load_preview_manifest

    active_job = task_queue.get_active_job(project_id, job_type="full_autopilot") or task_queue.get_active_job(
        project_id, job_type="autopilot_hq_render"
    )
    checkpoint = load_autopilot_checkpoint(project_id)
    if active_job is None and checkpoint and checkpoint.get("status") == "running":
        checkpoint["status"] = "interrupted"

    has_resumable = bool(
        active_job is None
        and checkpoint
        and checkpoint.get("status") in ("interrupted", "failed")
        and (checkpoint.get("completed_stages") or checkpoint.get("outputs") or checkpoint.get("stitched_map"))
    )
    preview_manifest = load_preview_manifest(project_id)
    return {
        "project_id": project_id,
        "active_job": active_job,
        "checkpoint": checkpoint,
        "has_resumable_checkpoint": has_resumable,
        "preview_manifest": preview_manifest,
    }


@router.post("/run", response_model=JobOut, status_code=status.HTTP_202_ACCEPTED)
async def start_full_autopilot(
    project_id: str,
    body: AutopilotRunRequest | None = None,
    db: Session = Depends(get_db),
):
    """Launch (or resume) 1-Click Full Autopilot — supports fast 720p Draft-First or direct 1080p/4K master."""
    project = db.get(Project, project_id)
    if not project:
        raise HTTPException(status_code=404, detail="Project not found")

    existing = task_queue.get_active_job(project_id, job_type="full_autopilot") or task_queue.get_active_job(
        project_id, job_type="autopilot_hq_render"
    )
    if existing:
        job_row = db.get(Job, existing["id"])
        if job_row:
            return JobOut.model_validate(job_row)

    req = body or AutopilotRunRequest()

    def _runner(on_progress: ProgressCallback) -> dict:
        from app.services.autopilot import run_full_autopilot

        return run_full_autopilot(
            project_id=project_id,
            on_progress=on_progress,
            max_shorts=req.max_shorts,
            max_ai_check_mb=req.max_ai_check_mb,
            pacing_speed=req.pacing_speed,
            force_replan=req.force_replan,
            auto_save=req.auto_save,
            resume_from_checkpoint=req.resume_from_checkpoint,
            reset_from_scratch=req.reset_from_scratch,
            master_quality=req.master_quality,
            auto_render_high_quality=req.auto_render_high_quality,
            single_stitched_aroll=req.single_stitched_aroll,
            force_vertical_9_16=req.force_vertical_9_16,
            enable_veo_broll=req.enable_veo_broll,
            enable_story_breather_pauses=req.enable_story_breather_pauses,
            enable_split_screen_hook=req.enable_split_screen_hook,
            enable_follow_cta=req.enable_follow_cta,
            follow_handle=req.follow_handle,
            enable_visual_qa=req.enable_visual_qa,
            export_davinci_package=req.export_davinci_package,
            color_palette_id=req.color_palette_id,
            subtitle_style_override=req.subtitle_style_override,
        )

    job = task_queue.submit(project_id=project_id, job_type="full_autopilot", runner=_runner)
    return JobOut.model_validate(job)


@router.post("/render-hq", response_model=JobOut, status_code=status.HTTP_202_ACCEPTED)
async def start_approved_hq_render(
    project_id: str,
    body: AutopilotRenderHQRequest,
    db: Session = Depends(get_db),
):
    """Render ONLY user-approved 720p previews at 1080p or native 4K with ZERO extra AI API cost (₹0)!"""
    project = db.get(Project, project_id)
    if not project:
        raise HTTPException(status_code=404, detail="Project not found")

    existing = task_queue.get_active_job(project_id, job_type="autopilot_hq_render") or task_queue.get_active_job(
        project_id, job_type="full_autopilot"
    )
    if existing:
        job_row = db.get(Job, existing["id"])
        if job_row:
            return JobOut.model_validate(job_row)

    def _runner(on_progress: ProgressCallback) -> dict:
        from app.services.autopilot import render_approved_high_quality_masters

        return render_approved_high_quality_masters(
            project_id=project_id,
            selected_short_ids=body.selected_short_ids,
            on_progress=on_progress,
            master_quality=body.master_quality,
        )

    job = task_queue.submit(project_id=project_id, job_type="autopilot_hq_render", runner=_runner)
    return JobOut.model_validate(job)


@router.post("/stop")
async def stop_full_autopilot(project_id: str, db: Session = Depends(get_db)):
    """Explicitly Stop a running Autopilot / HQ render process (killing FFmpeg immediately) & delete partial data."""
    project = db.get(Project, project_id)
    if not project:
        raise HTTPException(status_code=404, detail="Project not found")

    from app.services.autopilot import cleanup_stopped_autopilot_data

    stopped_ids = task_queue.cancel_project_jobs(project_id, job_type="full_autopilot")
    stopped_ids.extend(task_queue.cancel_project_jobs(project_id, job_type="autopilot_hq_render"))
    cleanup_res = cleanup_stopped_autopilot_data(project_id)
    return {
        "project_id": project_id,
        "stopped_job_ids": stopped_ids,
        "cleanup": cleanup_res,
    }


@router.post("/cleanup-caches")
async def cleanup_unused_app_caches(project_id: str, db: Session = Depends(get_db)):
    """Immediately remove stale temporary directories and unused old caches across the app."""
    project = db.get(Project, project_id)
    if not project:
        raise HTTPException(status_code=404, detail="Project not found")

    from app.services.storage_cleanup import cleanup_stale_app_caches

    return cleanup_stale_app_caches(db, purge_all_caches=True)
