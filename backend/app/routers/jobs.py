"""Background job inspection and Server-Sent Events (SSE) progress streaming."""

from __future__ import annotations

import json
from datetime import UTC, datetime

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import StreamingResponse
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.queue import task_queue
from app.db.database import get_db
from app.db.models import Job
from app.schemas.media import JobOut

router = APIRouter(prefix="/api/jobs", tags=["jobs"])


def _ensure_utc(dt: datetime | None) -> datetime:
    val = dt or datetime.now(UTC)
    return val.replace(tzinfo=UTC) if val.tzinfo is None else val


def _to_job_out(job: Job) -> JobOut:
    from app.core.eta_estimator import eta_registry
    from app.schemas.media import JobEtaOut

    live_eta = eta_registry.get_live_eta(
        job.id,
        status=job.status,
        progress=job.progress,
        message=job.message,
    )
    return JobOut(
        id=job.id,
        project_id=job.project_id,
        job_type=job.job_type,
        status=job.status,  # type: ignore[arg-type]
        progress=job.progress,
        message=job.message,
        result=json.loads(job.result_json) if job.result_json else None,
        error=job.error,
        eta=JobEtaOut.model_validate(live_eta.model_dump()) if live_eta is not None else None,
        created_at=_ensure_utc(job.created_at),
        updated_at=_ensure_utc(job.updated_at),
    )


@router.get("/project/{project_id}", response_model=list[JobOut])
def list_project_jobs(project_id: str, db: Session = Depends(get_db)):
    stmt = select(Job).where(Job.project_id == project_id).order_by(Job.created_at.desc()).limit(25)
    jobs = db.scalars(stmt).all()
    return [_to_job_out(j) for j in jobs]


@router.get("/{job_id}", response_model=JobOut)
def get_job(job_id: str, db: Session = Depends(get_db)):
    job = db.get(Job, job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    return _to_job_out(job)


@router.get("/{job_id}/events")
async def stream_job_events(job_id: str, db: Session = Depends(get_db)):
    job = db.get(Job, job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")

    async def event_generator():
        async for payload in task_queue.subscribe(job_id):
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
