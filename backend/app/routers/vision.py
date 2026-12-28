"""Stage 3.5 Visual Analysis (face/subject tracking, safe zones, matting) API endpoints."""

from __future__ import annotations

import json
from pathlib import Path

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.orm import Session

from app.core.queue import ProgressCallback, task_queue
from app.core.storage import StorageManager
from app.db.database import SessionLocal, get_db
from app.db.models import Project
from app.schemas.media import JobOut
from app.services.visual_analysis import analyze_video_visuals

router = APIRouter(prefix="/api/projects/{project_id}/vision", tags=["vision"])


@router.post("/analyze", response_model=JobOut, status_code=status.HTTP_202_ACCEPTED)
async def run_visual_analysis(project_id: str, sample_fps: float = 2.0, db: Session = Depends(get_db)):
    project = db.get(Project, project_id)
    if not project:
        raise HTTPException(status_code=404, detail="Project not found")

    storage = StorageManager()
    loaded_edl = storage.load_active_master_cut(db, project_id)
    if not loaded_edl:
        raise HTTPException(status_code=400, detail="Stitch A-roll in Stage 3 before running visual analysis.")
    edl_rec, _ = loaded_edl
    meta = json.loads(edl_rec.metadata_json) if edl_rec.metadata_json else {}
    a_roll_path = Path(meta.get("a_roll_proxy_path") or meta.get("a_roll_path") or "")
    if not a_roll_path.is_file():
        raise HTTPException(status_code=404, detail="Rendered A-roll video file not found.")
    a_roll_ver = edl_rec.version

    def _run_vision(on_progress: ProgressCallback) -> dict:
        doc = analyze_video_visuals(
            a_roll_path,
            project_id=project_id,
            a_roll_version=a_roll_ver,
            sample_fps=sample_fps,
            on_progress=on_progress,
        )
        with SessionLocal() as inner_db:
            art = storage.save_versioned_artifact(inner_db, project_id, "visual_analysis", doc)
            proj = inner_db.get(Project, project_id)
            if proj:
                proj.status = "visual_analyzed"
                inner_db.commit()
            ver = art.version
        return {"visual_analysis_version": ver, "frames_analyzed": len(doc.frames)}

    job = task_queue.submit(project_id=project_id, job_type="visual_analysis", runner=_run_vision)
    return JobOut.model_validate(job)


@router.post("/analyze-selected", response_model=JobOut, status_code=status.HTTP_202_ACCEPTED)
async def run_visual_analysis_for_selected_shorts(
    project_id: str,
    sample_fps: float = 2.0,
    db: Session = Depends(get_db),
):
    """Run Vision Tracking & safe-zone analysis across ALL selected stitched Shorts in one batch job."""
    project = db.get(Project, project_id)
    if not project:
        raise HTTPException(status_code=404, detail="Project not found")

    storage = StorageManager()
    targets = storage.resolve_selected_stitched_shorts(db, project_id)
    if not targets:
        raise HTTPException(status_code=400, detail="No selected stitched Shorts found.")

    def _run_batch_vision(on_progress: ProgressCallback) -> dict:
        total = len(targets)
        done = 0
        for idx, item in enumerate(targets):
            mc_ver = int(item["master_cut_version"])
            meta = item["edl_meta"]
            a_roll_path = Path(meta.get("a_roll_proxy_path") or meta.get("a_roll_path") or "")
            if not a_roll_path.is_file():
                continue
            base_p = idx / float(total)
            span_p = 1.0 / float(total)
            on_progress(round(base_p + 0.05 * span_p, 3), f"[{idx + 1}/{total}] Vision tracking: {item['title']}...")
            doc = analyze_video_visuals(
                a_roll_path,
                project_id=project_id,
                a_roll_version=mc_ver,
                sample_fps=sample_fps,
            )
            with SessionLocal() as inner_db:
                storage.save_versioned_artifact(inner_db, project_id, "visual_analysis", doc)
            done += 1
        on_progress(0.99, f"Vision tracking completed across {done} selected Short(s).")
        return {"analyzed_shorts_count": done}

    job = task_queue.submit(project_id=project_id, job_type="visual_analysis_batch", runner=_run_batch_vision)
    return JobOut.model_validate(job)


@router.get("/latest")
def get_latest_visual_analysis(project_id: str, version: int | None = None, db: Session = Depends(get_db)):
    storage = StorageManager()
    if version is not None:
        loaded = storage.load_artifact_json(db, project_id, "visual_analysis", version=version)
    else:
        active_edl = storage.load_active_master_cut(db, project_id)
        if active_edl:
            loaded = storage.load_artifact_for_master_cut(
                db, project_id, "visual_analysis", active_edl[0].version, field_name="a_roll_version"
            )
        else:
            loaded = storage.load_artifact_json(db, project_id, "visual_analysis")
    if not loaded:
        raise HTTPException(status_code=404, detail="No visual analysis available yet")
    rec, data = loaded
    return {"version": rec.version, "artifact_id": rec.id, "visual_analysis": data}
