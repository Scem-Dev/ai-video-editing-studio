"""Tests for real-time Gemini API cost SSE streaming and automatic job project attribution."""

from __future__ import annotations

import asyncio
import threading
import time
from pathlib import Path

from sqlalchemy.orm import sessionmaker

from app.core.cost_tracker import (
    get_current_cost_context,
    record_api_usage,
    record_cache_hit,
    subscribe_usage_events,
)
from app.core.queue import LocalAsyncTaskQueue
from app.db.database import build_engine, init_db
from app.db.models import Project


def test_subscribe_usage_events_pushes_immediately_from_worker_thread(tmp_path: Path) -> None:
    """Verify `record_api_usage` and `record_cache_hit` on a worker thread push live SSE updates immediately."""

    async def _run() -> list[dict]:
        received: list[dict] = []
        stream = subscribe_usage_events(project_id="proj_live1", storage_root=tmp_path, heartbeat_sec=5.0)

        # 1. Immediate initial snapshot on subscribe
        first = await anext(stream)
        received.append(first)
        assert first["type"] == "snapshot"
        assert first["summary"]["project_call_count"] == 0

        # 2. Simulate an AI reply finishing on a background worker thread (like Autopilot / Stage 2-5)
        def _worker_call() -> None:
            time.sleep(0.05)
            record_api_usage(
                model="gemini-3.8-flash",
                input_tokens=5000,
                output_tokens=1200,
                thought_tokens=800,
                service_tier="flex",
                project_id="proj_live1",
                stage="storyboard",
                storage_root=tmp_path,
            )

        t1 = threading.Thread(target=_worker_call, daemon=True)
        t1.start()

        t_start = time.monotonic()
        second = await asyncio.wait_for(anext(stream), timeout=2.0)
        latency_sec = time.monotonic() - t_start
        t1.join(timeout=2.0)

        received.append(second)
        assert second["type"] == "update"
        assert latency_sec < 1.0  # Instant push, not waiting for job completion!
        assert second["latest_entry"]["stage"] == "storyboard"
        assert second["latest_entry"]["project_id"] == "proj_live1"
        assert second["summary"]["project_call_count"] == 1
        assert second["summary"]["project_total_usd"] > 0
        assert second["summary"]["project_total_inr_with_gst"] > 0

        # 3. Cache hit also pushes immediately
        def _worker_cache() -> None:
            time.sleep(0.03)
            record_cache_hit(
                stage="transcribe",
                model="gemini-3.8-flash",
                saved_usd=0.015,
                project_id="proj_live1",
                storage_root=tmp_path,
            )

        t2 = threading.Thread(target=_worker_cache, daemon=True)
        t2.start()
        third = await asyncio.wait_for(anext(stream), timeout=2.0)
        t2.join(timeout=2.0)

        received.append(third)
        assert third["type"] == "update"
        assert third["latest_entry"]["cached"] is True
        assert third["summary"]["project_cached_hits_count"] == 1

        await stream.aclose()
        return received

    events = asyncio.run(_run())
    assert len(events) == 3


def test_task_queue_automatically_binds_project_cost_context_for_background_jobs(tmp_path: Path) -> None:
    """Verify background jobs (Autopilot & Tabs) automatically inherit `project_id` in `api_cost_context`."""
    db_file = tmp_path / "queue_cost.db"
    eng = build_engine(f"sqlite:///{db_file}")
    init_db(eng)
    SessionCls = sessionmaker(bind=eng, autoflush=False, autocommit=False, expire_on_commit=False)

    with SessionCls() as db:
        db.add(Project(id="proj_ctx99", name="Autopilot Cost Context"))
        db.commit()

    observed: list[tuple[str | None, str]] = []

    async def _run_job() -> None:
        q = LocalAsyncTaskQueue(session_factory=SessionCls)

        def _runner(on_progress):
            on_progress(0.5, "Calling AI...")
            observed.append(get_current_cost_context())
            return {"ok": True}

        job = q.submit(project_id="proj_ctx99", job_type="full_autopilot", runner=_runner)
        async for ev in q.subscribe(job.id):
            if ev.get("status") in ("completed", "failed"):
                break

    try:
        asyncio.run(_run_job())
        assert observed == [("proj_ctx99", "full_autopilot")]
    finally:
        eng.dispose()
