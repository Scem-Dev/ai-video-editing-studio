"""Tests for persistent, workload-normalized, hardware-aware ETA estimation (Autopilot & Tab-by-Tab)."""

from __future__ import annotations

import asyncio
from pathlib import Path

from sqlalchemy.orm import sessionmaker

from app.core.eta_estimator import (
    ETAEstimatorRegistry,
    WorkloadMetrics,
    load_timing_history,
    predict_initial_stage_durations,
)
from app.core.hardware_profile import compute_hardware_profile
from app.core.queue import LocalAsyncTaskQueue
from app.db.database import build_engine, init_db
from app.db.models import Project


def _laptop_hw():
    return compute_hardware_profile(
        cpu_count=4, total_ram_gb=8.0, nvidia_gpu=(None, None), nvenc_ok=False, cuda_ok=False
    )


def _rtx_hw():
    return compute_hardware_profile(
        cpu_count=16, total_ram_gb=32.0, nvidia_gpu=("NVIDIA GeForce RTX 4070", 12.0), nvenc_ok=True, cuda_ok=True
    )


def test_cold_start_eta_adapts_to_hardware_and_workload_size(tmp_path: Path) -> None:
    laptop = _laptop_hw()
    rtx = _rtx_hw()

    small_720 = WorkloadMetrics(clip_count=1, total_media_sec=60.0, total_media_mb=80.0, short_count=1, master_quality="720p")
    heavy_4k = WorkloadMetrics(clip_count=4, total_media_sec=480.0, total_media_mb=2400.0, max_pixels_mp=8.3, short_count=4, master_quality="4k")

    laptop_stages, _, src_l = predict_initial_stage_durations("render_composition", small_720, hw=laptop, storage_root=tmp_path)
    rtx_stages, _, src_r = predict_initial_stage_durations("render_composition", small_720, hw=rtx, storage_root=tmp_path)
    assert src_l == "hardware_prior" and src_r == "hardware_prior"
    # Faster NVIDIA workstation predicts much lower render time than 4-core CPU laptop
    assert rtx_stages["main"] < laptop_stages["main"] * 0.5

    rtx_heavy, _, _ = predict_initial_stage_durations("render_composition", heavy_4k, hw=rtx, storage_root=tmp_path)
    # Larger 4K workload predicts significantly longer time than tiny 720p clip
    assert rtx_heavy["main"] > rtx_stages["main"] * 3.0


def test_eta_remembers_past_runs_and_scales_when_moved_to_faster_pc(tmp_path: Path) -> None:
    laptop = _laptop_hw()
    rtx = _rtx_hw()
    reg = ETAEstimatorRegistry(storage_root=tmp_path)
    w_small = WorkloadMetrics(clip_count=2, total_media_sec=120.0, short_count=1, master_quality="1080p")

    # Record 3 completed `render_composition` runs on the slow laptop (~180s each)
    for idx in range(3):
        jid = f"job_lap_{idx}"
        tr = reg.start_job(job_id=jid, project_id="p1", job_type="render_composition", workload=w_small, hw=laptop)
        reg.update_and_estimate(jid, status="running", progress=0.5, message="Rendering...", now_mono=tr.started_mono + 90.0)
        rec = reg.finish_job(jid, status="completed", now_mono=tr.started_mono + 180.0)
        assert rec is not None

    history = load_timing_history("render_composition", storage_root=tmp_path)
    assert len(history) == 3

    # Next run on the SAME laptop with 2x workload (~240s media) learns from history and scales linearly!
    w_double = WorkloadMetrics(clip_count=2, total_media_sec=240.0, short_count=1, master_quality="1080p")
    pred_same, cnt_same, src_same = predict_initial_stage_durations(
        "render_composition", w_double, hw=laptop, storage_root=tmp_path
    )
    assert src_same == "history"
    assert cnt_same == 3
    assert pred_same["main"] > 240.0

    # Moving that same history onto a fast RTX 4070 workstation automatically scales compute-bound ETA down!
    pred_rtx, cnt_rtx, src_rtx = predict_initial_stage_durations(
        "render_composition", w_double, hw=rtx, storage_root=tmp_path
    )
    assert src_rtx == "history"
    assert cnt_rtx == 3
    assert pred_rtx["main"] < pred_same["main"] * 0.5


def test_autopilot_stage_aware_eta_handles_cached_early_stages_and_per_video_render_speed(tmp_path: Path) -> None:
    rtx = _rtx_hw()
    reg = ETAEstimatorRegistry(storage_root=tmp_path)
    w = WorkloadMetrics(clip_count=3, total_media_sec=300.0, short_count=4, master_quality="1080p")

    tr = reg.start_job(job_id="ap_1", project_id="p1", job_type="full_autopilot", workload=w, hw=rtx)
    t0 = tr.started_mono

    # Stages 1-3 finish super fast (cached! 20s total, reaching progress=0.45)
    reg.update_and_estimate("ap_1", status="running", progress=0.18, message="[2/6] Cached transcript", now_mono=t0 + 6.0)
    reg.update_and_estimate("ap_1", status="running", progress=0.34, message="[3/6] Story plan ready", now_mono=t0 + 14.0)
    eta_s4 = reg.update_and_estimate(
        "ap_1", status="running", progress=0.45, message="[4/6] Stitching A-Roll (1/4)", now_mono=t0 + 20.0
    )
    assert eta_s4 is not None and eta_s4.estimated_remaining_sec is not None
    # Naive linear math `(20 / 0.45) * 0.55 = 24s` would wildly underestimate Stage 5 rendering of 4 shorts!
    # Our stage-aware model knows Stage 5 rendering + Stage 6 export still remain!
    assert eta_s4.estimated_remaining_sec > 45.0

    # Enter Stage 5 Rendering 4 videos: Video 1 takes 30s -> remaining for Videos 2, 3, 4 should reflect ~90s+!
    reg.update_and_estimate(
        "ap_1", status="running", progress=0.60, message="[5/6] Rendering Short (1/4)...", now_mono=t0 + 40.0
    )
    eta_v2 = reg.update_and_estimate(
        "ap_1", status="running", progress=0.70, message="[5/6] Rendering Short (2/4)...", now_mono=t0 + 70.0
    )
    assert eta_v2 is not None and eta_v2.estimated_remaining_sec is not None
    assert eta_v2.estimated_remaining_sec > 55.0
    assert eta_v2.current_stage_key == "5"


def test_task_queue_emits_live_eta_in_sse_payloads(tmp_path: Path) -> None:
    db_file = tmp_path / "eta_queue.db"
    eng = build_engine(f"sqlite:///{db_file}")
    init_db(eng)
    SessionCls = sessionmaker(bind=eng, autoflush=False, autocommit=False, expire_on_commit=False)

    with SessionCls() as db:
        db.add(Project(id="proj_eta1", name="ETA Test"))
        db.commit()

    seen_etas: list[dict] = []

    async def _run() -> None:
        q = LocalAsyncTaskQueue(session_factory=SessionCls)

        def _runner(on_progress):
            on_progress(0.25, "Step 1")
            on_progress(0.75, "Step 2")
            return {"done": True}

        job = q.submit(project_id="proj_eta1", job_type="transcribe", runner=_runner)
        async for ev in q.subscribe(job.id):
            if ev.get("eta"):
                seen_etas.append(ev["eta"])
            if ev.get("status") in ("completed", "failed"):
                break

    try:
        asyncio.run(_run())
        assert len(seen_etas) >= 1
        assert seen_etas[0]["hardware_tier"] in ("compact", "medium", "high")
    finally:
        eng.dispose()
