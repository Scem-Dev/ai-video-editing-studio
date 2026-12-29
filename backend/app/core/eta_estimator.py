"""Persistent, workload-normalized, hardware-aware ETA Estimator for Autopilot & Tab-by-Tab jobs.

Learns from past completed runs stored in `storage/job_timings.jsonl`, normalizes by
workload size (raw media duration, clip count, file size, resolution, short count),
adapts automatically to the host PC's hardware profile (NVIDIA NVENC/CUDA vs CPU cores/RAM),
and blends historical expectations with live in-run throughput per stage.
"""

from __future__ import annotations

import json
import math
import re
import threading
import time
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.config import get_settings
from app.core.hardware_profile import HardwareProfile, get_hardware_profile
from app.db.models import MediaAsset, Project

_TIMINGS_LOCK = threading.Lock()
_MAX_HISTORY_RECORDS = 400

# Autopilot stage progress spans (mirrors autopilot.py `[1/6]` .. `[6/6]`)
_AUTOPILOT_STAGE_RANGES: dict[str, tuple[float, float]] = {
    "1": (0.00, 0.16),  # Scan & B-Roll
    "2": (0.16, 0.30),  # Transcribe
    "3": (0.30, 0.42),  # Story Plan
    "4": (0.42, 0.58),  # Stitch A-Roll
    "5": (0.58, 0.96),  # Compose & Render
    "6": (0.96, 1.00),  # Export & Compress
}

_HQ_STAGE_RANGES: dict[str, tuple[float, float]] = {
    "1": (0.00, 0.35),  # Stitch HQ
    "2": (0.35, 1.00),  # Render & Export HQ
}

# Stages that are mostly cloud AI network latency (NOT accelerated by local GPU/CPU)
_AI_BOUND_JOB_TYPES = {
    "script_director",
    "shorts_planner",
    "storyboard",
    "creative_director",
    "qa_review",
}
_AI_BOUND_AUTOPILOT_STAGES = {"2", "3"}


class JobEtaOut(BaseModel):
    estimated_remaining_sec: float | None = None
    estimated_total_sec: float | None = None
    elapsed_sec: float = 0.0
    confidence: Literal["learning", "medium", "high"] = "learning"
    source: Literal["history", "blended", "hardware_prior", "live"] = "hardware_prior"
    sample_count: int = 0
    current_stage_key: str | None = None
    hardware_tier: str = "medium"


class WorkloadMetrics(BaseModel):
    clip_count: int = 1
    total_media_sec: float = 60.0
    total_media_mb: float = 100.0
    max_pixels_mp: float = 2.07  # 1920x1080
    short_count: int = 1
    master_quality: str = "1080p"


class JobTimingRecord(BaseModel):
    timestamp: str = Field(default_factory=lambda: datetime.now(UTC).isoformat())
    job_type: str
    hardware_key: str
    compute_score: float = 1.0
    video_encoder: str = "libx264"
    workload: WorkloadMetrics = Field(default_factory=WorkloadMetrics)
    workload_units: float = 1.0
    total_duration_sec: float = 1.0
    sec_per_unit: float = 1.0
    stage_durations: dict[str, float] = Field(default_factory=dict)


@dataclass
class ActiveJobTracker:
    job_id: str
    project_id: str
    job_type: str
    started_mono: float
    workload: WorkloadMetrics
    hardware_key: str
    compute_score: float
    video_encoder: str
    performance_tier: str
    prior_total_sec: float
    prior_stage_secs: dict[str, float]
    sample_count: int
    current_stage_key: str = "main"
    stage_started_mono: float = 0.0
    completed_stage_secs: dict[str, float] = field(default_factory=dict)
    stage_progress_start: float = 0.0
    last_progress: float = 0.0
    last_message: str = ""
    last_video_idx: int | None = None
    last_video_total: int | None = None
    video_started_mono: float | None = None
    completed_video_secs: list[float] = field(default_factory=list)
    smoothed_remaining_sec: float | None = None
    last_eta_mono: float = 0.0


def compute_hardware_key_and_score(hw: HardwareProfile | None = None) -> tuple[str, float]:
    """Build a stable hardware fingerprint + relative compute throughput score (1.0 = 4c CPU laptop)."""
    prof = hw or get_hardware_profile()
    gpu_tag = (prof.gpu_name or "cpu").strip().lower()
    gpu_tag = re.sub(r"[^a-z0-9]+", "_", gpu_tag).strip("_")[:36] or "cpu"
    hw_key = f"{prof.video_encoder}|{prof.gpu_vendor}|{gpu_tag}|{prof.cpu_count}c|{int(round(prof.total_ram_gb))}g"

    # Relative video-processing compute score:
    # - 4-core CPU laptop -> ~1.0
    # - 12-core CPU desktop -> ~2.0
    # - RTX 3060 / 3070 Ti / 4070 with NVENC -> ~3.8 - 5.2
    cpu_factor = max(0.75, min(3.0, (prof.cpu_count / 4.0) ** 0.65))
    ram_factor = 0.85 if prof.total_ram_gb < 10.0 else (1.0 if prof.total_ram_gb < 20.0 else 1.15)
    gpu_mult = 1.0
    if prof.nvenc_available:
        vram = prof.gpu_vram_gb or 6.0
        gpu_mult = 2.4 if vram >= 10.0 else (2.1 if vram >= 6.0 else 1.75)
    elif prof.gpu_vendor == "nvidia":
        gpu_mult = 1.35

    score = round(max(0.6, min(8.0, cpu_factor * ram_factor * gpu_mult)), 3)
    return hw_key, score


def _quality_pixel_factor(master_quality: str) -> float:
    q = (master_quality or "1080p").strip().lower()
    if q == "4k":
        return 2.5
    if q == "720p":
        return 0.55
    return 1.0


def compute_workload_units(job_type: str, w: WorkloadMetrics) -> float:
    """Reduce project media metrics into a single workload-size scalar for a given `job_type`."""
    media_min = max(0.15, w.total_media_sec / 60.0)
    clips = max(1, w.clip_count)
    shorts = max(1, w.short_count)
    src_mp_factor = max(0.7, min(3.5, (max(0.5, w.max_pixels_mp) / 2.07) ** 0.55))
    q_factor = _quality_pixel_factor(w.master_quality)

    if job_type in ("full_autopilot",):
        # Weighted combination of raw ingest/transcribe minutes + rendered shorts * quality
        return round(max(0.5, 0.35 * media_min + 0.9 * shorts * q_factor), 3)
    if job_type in ("autopilot_hq_render",):
        return round(max(0.4, shorts * q_factor), 3)
    if job_type in ("render_composition", "stitch_a_roll", "visual_analysis", "qa_review"):
        # Single active short/timeline (~0.75-2.0 min output scaled by resolution)
        est_out_min = max(0.4, min(4.0, media_min / max(1, shorts)))
        return round(max(0.4, est_out_min * q_factor), 3)
    if job_type in ("build_proxy", "import_local_media", "auto_segregate_broll", "scan_folders_vault"):
        return round(max(0.3, media_min * src_mp_factor + 0.15 * clips), 3)
    if job_type in ("transcribe", "audio_sync", "clip_intelligence", "face_scan"):
        return round(max(0.3, media_min + 0.15 * clips), 3)
    if job_type in _AI_BOUND_JOB_TYPES:
        return round(max(0.5, 0.7 + 0.2 * media_min + 0.08 * clips), 3)
    if job_type == "relocate_storage":
        return round(max(0.25, w.total_media_mb / 500.0), 3)
    return round(max(0.5, media_min), 3)


def extract_project_workload(db: Session | None, project_id: str) -> WorkloadMetrics:
    """Inspect SQLite project & MediaAsset rows to measure workload size (fast, zero FFmpeg calls)."""
    if db is None:
        return WorkloadMetrics()
    try:
        proj = db.get(Project, project_id)
        assets = db.scalars(select(MediaAsset).where(MediaAsset.project_id == project_id)).all()
    except Exception:  # noqa: BLE001
        return WorkloadMetrics()

    raw_assets = [a for a in assets if a.role in ("raw_video", "external_audio")] or list(assets)
    clip_count = max(1, len(raw_assets))
    total_sec = sum(float(a.duration_sec or 0.0) for a in raw_assets)
    if total_sec <= 1.0:
        total_sec = clip_count * 45.0

    total_bytes = 0
    max_mp = 2.07
    for a in raw_assets:
        w = int(a.width or 0)
        h = int(a.height or 0)
        if w > 0 and h > 0:
            max_mp = max(max_mp, (w * h) / 1_000_000.0)
        if a.original_path:
            try:
                p = Path(a.original_path)
                if p.is_file():
                    total_bytes += p.stat().st_size
            except OSError:
                pass

    total_mb = round(total_bytes / (1024 * 1024), 2) if total_bytes > 0 else round(total_sec * 1.8, 2)

    master_quality = "1080p"
    short_count = max(1, min(6, int(round(total_sec / 90.0)) or 1))
    if proj is not None:
        raw_sel = getattr(proj, "selected_short_ids_json", None)
        if raw_sel:
            try:
                sel = json.loads(raw_sel)
                if isinstance(sel, list) and sel:
                    short_count = len(sel)
            except Exception:  # noqa: BLE001
                pass
        raw_opts = getattr(proj, "studio_options_json", None)
        if raw_opts:
            try:
                opts = json.loads(raw_opts)
                if isinstance(opts, dict):
                    mq = str(opts.get("master_quality") or "").strip().lower()
                    if mq in ("720p", "1080p", "4k"):
                        master_quality = mq
                    if opts.get("single_stitched_aroll"):
                        short_count = 1
                    else:
                        msl = str(opts.get("max_shorts_limit") or "").strip()
                        if msl.isdigit() and int(msl) >= 1:
                            short_count = min(short_count, int(msl))
            except Exception:  # noqa: BLE001
                pass

    return WorkloadMetrics(
        clip_count=clip_count,
        total_media_sec=round(total_sec, 2),
        total_media_mb=total_mb,
        max_pixels_mp=round(max_mp, 2),
        short_count=max(1, short_count),
        master_quality=master_quality,
    )


def _timings_file(storage_root: Path | None = None) -> Path:
    root = (storage_root or get_settings().storage_path).resolve()
    root.mkdir(parents=True, exist_ok=True)
    return root / "job_timings.jsonl"


def load_timing_history(
    job_type: str | None = None,
    *,
    storage_root: Path | None = None,
) -> list[JobTimingRecord]:
    path = _timings_file(storage_root)
    if not path.is_file():
        return []
    records: list[JobTimingRecord] = []
    with _TIMINGS_LOCK:
        try:
            lines = path.read_text(encoding="utf-8").splitlines()
        except OSError:
            return []
    for line in lines:
        s = line.strip()
        if not s:
            continue
        try:
            rec = JobTimingRecord.model_validate_json(s)
            if job_type is None or rec.job_type == job_type:
                records.append(rec)
        except Exception:  # noqa: BLE001
            continue
    return records


def save_timing_record(record: JobTimingRecord, *, storage_root: Path | None = None) -> None:
    path = _timings_file(storage_root)
    with _TIMINGS_LOCK:
        try:
            existing: list[str] = []
            if path.is_file():
                existing = [ln for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
            existing.append(record.model_dump_json())
            if len(existing) > _MAX_HISTORY_RECORDS:
                existing = existing[-_MAX_HISTORY_RECORDS:]
            tmp = path.with_suffix(".jsonl.tmp")
            tmp.write_text("\n".join(existing) + "\n", encoding="utf-8")
            tmp.replace(path)
        except OSError:
            pass


def _weighted_median(pairs: list[tuple[float, float]]) -> float:
    """Compute weighted median of `(value, weight)` pairs (robust against network/disk outlier spikes)."""
    clean = sorted([(v, w) for v, w in pairs if v > 0 and w > 0], key=lambda item: item[0])
    if not clean:
        return 0.0
    total_w = sum(w for _, w in clean)
    acc = 0.0
    for val, w in clean:
        acc += w
        if acc >= total_w * 0.5:
            return val
    return clean[-1][0]


def _default_stage_priors(
    job_type: str,
    w: WorkloadMetrics,
    compute_score: float,
) -> dict[str, float]:
    """Hardware-scaled cold-start duration priors (in seconds) when no history exists yet."""
    media_min = max(0.2, w.total_media_sec / 60.0)
    shorts = max(1, w.short_count)
    clips = max(1, w.clip_count)
    q_factor = _quality_pixel_factor(w.master_quality)
    src_mp_factor = max(0.75, min(3.2, (max(0.5, w.max_pixels_mp) / 2.07) ** 0.55))
    # Compute divisor scales local FFmpeg/OpenCV stages down smoothly on fast NVIDIA/multi-core hosts
    comp_div = max(0.65, compute_score)

    if job_type == "full_autopilot":
        # Note: autopilot renders 720p draft first unless 4k/1080p auto_render_hq is enabled
        draft_q = min(1.0, q_factor)
        return {
            "1": max(4.0, (6.0 + 4.5 * clips + 4.0 * media_min * src_mp_factor) / comp_div),
            "2": max(6.0, 8.0 + 9.0 * media_min),  # Gemini Flex cloud transcription (not local GPU bound)
            "3": max(8.0, 14.0 + 2.0 * media_min),  # Story planner LLM
            "4": max(6.0, (12.0 * shorts * src_mp_factor) / comp_div),  # Stitch A-Roll
            "5": max(15.0, (65.0 * shorts * draft_q) / comp_div + 18.0 * shorts),  # AI storyboard/dir + FFmpeg render
            "6": max(4.0, (12.0 * shorts) / comp_div),  # Export & <20MB compression
        }

    if job_type == "autopilot_hq_render":
        return {
            "1": max(6.0, (16.0 * shorts * q_factor) / comp_div),
            "2": max(15.0, (85.0 * shorts * q_factor) / comp_div),
        }

    if job_type == "render_composition":
        est_out_min = max(0.4, min(3.5, media_min / max(1, shorts)))
        return {"main": max(8.0, (75.0 * est_out_min * q_factor) / comp_div)}

    if job_type == "stitch_a_roll":
        est_out_min = max(0.4, min(4.0, media_min / max(1, shorts)))
        return {"main": max(6.0, (24.0 * est_out_min * src_mp_factor * q_factor) / comp_div)}

    if job_type in ("transcribe",):
        return {"main": max(5.0, 6.0 + 10.0 * media_min)}

    if job_type in ("script_director", "shorts_planner", "storyboard", "creative_director"):
        return {"main": max(8.0, 14.0 + 2.5 * media_min)}

    if job_type == "qa_review":
        return {"main": max(10.0, 16.0 + 4.0 * media_min)}

    if job_type in ("visual_analysis", "face_scan"):
        return {"main": max(5.0, (18.0 * media_min * src_mp_factor) / comp_div)}

    if job_type in ("build_proxy", "import_local_media", "scan_folders_vault", "auto_segregate_broll"):
        return {"main": max(4.0, (14.0 * media_min * src_mp_factor + 2.5 * clips) / comp_div)}

    if job_type == "audio_sync":
        return {"main": max(4.0, (10.0 * media_min) / comp_div)}

    if job_type == "clip_intelligence":
        return {"main": max(6.0, 8.0 + 5.0 * clips + (6.0 * media_min) / comp_div)}

    if job_type == "relocate_storage":
        return {"main": max(3.0, 2.0 + w.total_media_mb / 120.0)}

    return {"main": max(8.0, (25.0 * media_min) / comp_div)}


def detect_stage_key(job_type: str, message: str, progress: float) -> str:
    """Map `(job_type, message, progress)` onto a canonical stage key."""
    if job_type == "full_autopilot":
        m = re.search(r"\[(\d)\s*/\s*6\]", message or "")
        if m and m.group(1) in _AUTOPILOT_STAGE_RANGES:
            return m.group(1)
        if progress >= 0.96:
            return "6"
        if progress >= 0.58:
            return "5"
        if progress >= 0.42:
            return "4"
        if progress >= 0.30:
            return "3"
        if progress >= 0.16:
            return "2"
        return "1"
    if job_type == "autopilot_hq_render":
        if progress >= 0.35 or re.search(r"render|export|complete", message or "", re.IGNORECASE):
            return "2"
        return "1"
    return "main"


def _detect_video_counter(message: str) -> tuple[int, int] | None:
    m = re.search(r"\((\d+)\s*/\s*(\d+)\)", message or "")
    if m:
        a, b = int(m.group(1)), int(m.group(2))
        if 1 <= a <= b <= 100:
            return a, b
    m2 = re.search(r"A-Roll\s+(\d+)\s*/\s*(\d+)", message or "", re.IGNORECASE)
    if m2:
        a, b = int(m2.group(1)), int(m2.group(2))
        if 1 <= a <= b <= 100:
            return a, b
    return None


def predict_initial_stage_durations(
    job_type: str,
    workload: WorkloadMetrics,
    *,
    hw: HardwareProfile | None = None,
    storage_root: Path | None = None,
) -> tuple[dict[str, float], int, Literal["history", "hardware_prior"]]:
    """Predict stage durations from recency-weighted history on this PC (falling back to cross-PC/hardware priors)."""
    hw_key, compute_score = compute_hardware_key_and_score(hw)
    units = compute_workload_units(job_type, workload)
    defaults = _default_stage_priors(job_type, workload, compute_score)
    history = load_timing_history(job_type, storage_root=storage_root)

    if not history:
        return defaults, 0, "hardware_prior"

    same_hw = [r for r in history if r.hardware_key == hw_key][-20:]
    other_hw = [r for r in history if r.hardware_key != hw_key][-15:]
    is_ai_only_job = job_type in _AI_BOUND_JOB_TYPES

    # Build recency-weighted `(sec_per_unit, weight)` samples
    unit_samples: list[tuple[float, float]] = []
    stage_samples: dict[str, list[tuple[float, float]]] = {k: [] for k in defaults}

    def _collect(recs: list[JobTimingRecord], base_w: float, scale_compute: bool) -> None:
        n = len(recs)
        for idx, rec in enumerate(recs):
            age_from_newest = (n - 1) - idx
            recency_w = base_w * (0.80**age_from_newest)
            ratio = (
                1.0
                if (not scale_compute or is_ai_only_job or compute_score <= 0)
                else max(0.2, min(5.0, rec.compute_score / compute_score))
            )
            eff_spu = rec.sec_per_unit * ratio
            if eff_spu > 0.1:
                unit_samples.append((eff_spu, recency_w))
            rec_units = max(0.25, rec.workload_units)
            for sk, s_dur in (rec.stage_durations or {}).items():
                if sk in stage_samples and s_dur > 0.2:
                    stage_ratio = (
                        1.0
                        if (not scale_compute or (job_type == "full_autopilot" and sk in _AI_BOUND_AUTOPILOT_STAGES))
                        else ratio
                    )
                    stage_samples[sk].append(((s_dur / rec_units) * stage_ratio, recency_w))

    _collect(same_hw, base_w=1.0, scale_compute=False)
    if len(same_hw) < 3 and other_hw:
        _collect(other_hw, base_w=0.45, scale_compute=True)

    sample_count = len(same_hw) if same_hw else len(other_hw)
    if not unit_samples:
        return defaults, 0, "hardware_prior"

    learned_total = _weighted_median(unit_samples) * units
    # Smoothly blend cold-start prior with history during the first 1-2 runs so 1 weird run doesn't dominate
    hist_weight = min(0.92, 0.45 + 0.22 * len(same_hw) + 0.12 * len(other_hw))

    stage_out: dict[str, float] = {}
    if len(defaults) == 1 and "main" in defaults:
        blended = defaults["main"] * (1.0 - hist_weight) + learned_total * hist_weight
        stage_out["main"] = max(2.0, round(blended, 2))
    else:
        for sk, def_sec in defaults.items():
            if stage_samples.get(sk):
                learned_s = _weighted_median(stage_samples[sk]) * units
                stage_out[sk] = max(2.0, round(def_sec * (1.0 - hist_weight) + learned_s * hist_weight, 2))
            else:
                stage_out[sk] = max(2.0, round(def_sec, 2))

    return stage_out, sample_count, "history"


class ETAEstimatorRegistry:
    """In-memory tracker of active jobs paired with persistent `job_timings.jsonl` learning."""

    def __init__(self, storage_root: Path | None = None) -> None:
        self._storage_root = storage_root
        self._lock = threading.Lock()
        self._active: dict[str, ActiveJobTracker] = {}

    def start_job(
        self,
        *,
        job_id: str,
        project_id: str,
        job_type: str,
        db: Session | None = None,
        workload: WorkloadMetrics | None = None,
        hw: HardwareProfile | None = None,
    ) -> ActiveJobTracker:
        eff_hw = hw or get_hardware_profile()
        hw_key, compute_score = compute_hardware_key_and_score(eff_hw)
        w = workload or extract_project_workload(db, project_id)
        prior_stages, sample_count, _src = predict_initial_stage_durations(
            job_type,
            w,
            hw=eff_hw,
            storage_root=self._storage_root,
        )
        prior_total = max(2.0, sum(prior_stages.values()))
        now_m = time.monotonic()
        init_stage = "1" if job_type in ("full_autopilot", "autopilot_hq_render") else "main"
        tracker = ActiveJobTracker(
            job_id=job_id,
            project_id=project_id,
            job_type=job_type,
            started_mono=now_m,
            workload=w,
            hardware_key=hw_key,
            compute_score=compute_score,
            video_encoder=eff_hw.video_encoder,
            performance_tier=eff_hw.performance_tier,
            prior_total_sec=prior_total,
            prior_stage_secs=prior_stages,
            sample_count=sample_count,
            current_stage_key=init_stage,
            stage_started_mono=now_m,
            last_eta_mono=now_m,
        )
        with self._lock:
            self._active[job_id] = tracker
        return tracker

    def update_and_estimate(
        self,
        job_id: str,
        *,
        status: str,
        progress: float,
        message: str,
        now_mono: float | None = None,
    ) -> JobEtaOut | None:
        now_m = now_mono if now_mono is not None else time.monotonic()
        with self._lock:
            tr = self._active.get(job_id)
            if tr is None:
                return None

            p = max(0.0, min(1.0, float(progress or 0.0)))
            elapsed = max(0.0, now_m - tr.started_mono)

            if status in ("completed", "failed", "cancelled", "interrupted"):
                # Close final stage duration
                stage_dt = max(0.0, now_m - tr.stage_started_mono)
                tr.completed_stage_secs[tr.current_stage_key] = (
                    tr.completed_stage_secs.get(tr.current_stage_key, 0.0) + stage_dt
                )
                return JobEtaOut(
                    estimated_remaining_sec=0.0 if status == "completed" else None,
                    estimated_total_sec=round(elapsed, 1),
                    elapsed_sec=round(elapsed, 1),
                    confidence="high" if tr.sample_count >= 3 else ("medium" if tr.sample_count >= 1 else "learning"),
                    source="live",
                    sample_count=tr.sample_count,
                    current_stage_key=tr.current_stage_key,
                    hardware_tier=tr.performance_tier,
                )

            # 1. Detect stage transitions (Autopilot 1..6 or HQ 1..2)
            next_stage = detect_stage_key(tr.job_type, message, p)
            if next_stage != tr.current_stage_key:
                prev_dt = max(0.0, now_m - tr.stage_started_mono)
                tr.completed_stage_secs[tr.current_stage_key] = (
                    tr.completed_stage_secs.get(tr.current_stage_key, 0.0) + prev_dt
                )
                tr.current_stage_key = next_stage
                tr.stage_started_mono = now_m
                tr.stage_progress_start = p
                # Reset per-video counter when entering a new stage
                tr.last_video_idx = None
                tr.last_video_total = None
                tr.video_started_mono = None
                tr.completed_video_secs.clear()

            # 2. Track per-video throughput inside multi-short stages (e.g. `(2/5)` in Stage 5 Render!)
            vc = _detect_video_counter(message)
            if vc is not None:
                v_idx, v_tot = vc
                if tr.last_video_idx is None:
                    tr.last_video_idx = v_idx
                    tr.last_video_total = v_tot
                    tr.video_started_mono = now_m
                elif v_idx > tr.last_video_idx:
                    if tr.video_started_mono is not None:
                        v_dt = max(1.0, now_m - tr.video_started_mono)
                        # Record average per completed video step
                        step_cnt = max(1, v_idx - tr.last_video_idx)
                        for _ in range(step_cnt):
                            tr.completed_video_secs.append(v_dt / step_cnt)
                    tr.last_video_idx = v_idx
                    tr.last_video_total = v_tot
                    tr.video_started_mono = now_m

            tr.last_progress = p
            tr.last_message = message

            # 3. Compute stage-aware remaining time
            stage_elapsed = max(0.0, now_m - tr.stage_started_mono)
            remaining = self._compute_remaining_locked(tr, p, elapsed, stage_elapsed, now_m)

            # Smooth transitions so ETA doesn't jump wildly on a single progress tick
            if tr.smoothed_remaining_sec is not None and elapsed > 2.0:
                dt_since_last = max(0.0, now_m - tr.last_eta_mono)
                decayed_prev = max(1.0, tr.smoothed_remaining_sec - dt_since_last)
                # Allow faster adaptation if our estimate moved significantly (e.g., new stage or video finished)
                alpha = 0.45 if abs(remaining - decayed_prev) > max(15.0, decayed_prev * 0.35) else 0.30
                remaining = decayed_prev * (1.0 - alpha) + remaining * alpha

            remaining = max(1.0, round(remaining, 1))
            tr.smoothed_remaining_sec = remaining
            tr.last_eta_mono = now_m

            source: Literal["history", "blended", "hardware_prior", "live"]
            if tr.sample_count > 0 and p >= 0.08 and elapsed >= 4.0:
                source = "blended"
            elif tr.sample_count > 0:
                source = "history"
            elif p >= 0.15 and elapsed >= 6.0:
                source = "live"
            else:
                source = "hardware_prior"

            confidence: Literal["learning", "medium", "high"]
            if tr.sample_count >= 3 or (tr.completed_video_secs and p >= 0.35):
                confidence = "high"
            elif tr.sample_count >= 1 or (p >= 0.20 and elapsed >= 8.0):
                confidence = "medium"
            else:
                confidence = "learning"

            return JobEtaOut(
                estimated_remaining_sec=remaining,
                estimated_total_sec=round(elapsed + remaining, 1),
                elapsed_sec=round(elapsed, 1),
                confidence=confidence,
                source=source,
                sample_count=tr.sample_count,
                current_stage_key=tr.current_stage_key,
                hardware_tier=tr.performance_tier,
            )

    def _compute_remaining_locked(
        self,
        tr: ActiveJobTracker,
        p: float,
        elapsed: float,
        stage_elapsed: float,
        now_m: float,
    ) -> float:
        # Multi-stage jobs (Autopilot 1..6 or HQ 1..2)
        if tr.job_type in ("full_autopilot", "autopilot_hq_render"):
            ranges = _AUTOPILOT_STAGE_RANGES if tr.job_type == "full_autopilot" else _HQ_STAGE_RANGES
            ordered_keys = list(ranges.keys())
            cur_k = tr.current_stage_key if tr.current_stage_key in ranges else ordered_keys[0]
            cur_idx = ordered_keys.index(cur_k)
            st_lo, st_hi = ranges[cur_k]
            st_span = max(0.01, st_hi - st_lo)
            st_frac = max(0.0, min(0.99, (p - st_lo) / st_span))

            # Compute live speed ratio from completed stages (bounded so 1 cached stage never breaks Stage 5!)
            comp_actual = 0.0
            comp_prior = 0.0
            for k in ordered_keys[:cur_idx]:
                actual_k = tr.completed_stage_secs.get(k, 0.0)
                prior_k = tr.prior_stage_secs.get(k, 0.0)
                # Exclude near-instant (<1.5s) cached/skipped stages from skewing compute speed ratio
                if actual_k >= 1.5 and prior_k >= 1.5:
                    comp_actual += actual_k
                    comp_prior += prior_k

            speed_mult = 1.0
            if comp_prior > 0.0:
                raw_mult = comp_actual / comp_prior
                speed_mult = max(0.45, min(2.4, 0.5 + 0.5 * raw_mult))

            # Current stage remaining
            cur_prior = tr.prior_stage_secs.get(cur_k, 15.0) * speed_mult
            if tr.completed_video_secs and tr.last_video_idx and tr.last_video_total:
                # Direct per-video measurement inside Stage 4 / Stage 5!
                avg_vid_sec = sum(tr.completed_video_secs) / len(tr.completed_video_secs)
                cur_vid_elapsed = max(0.0, now_m - (tr.video_started_mono or now_m))
                cur_vid_rem = max(2.0, avg_vid_sec - cur_vid_elapsed)
                vids_after = max(0, tr.last_video_total - tr.last_video_idx)
                cur_stage_rem = cur_vid_rem + vids_after * avg_vid_sec
                # Also refine speed_mult for subsequent stages based on observed video render speed
                if cur_prior > 5.0:
                    obs_stage_total = stage_elapsed + cur_stage_rem
                    speed_mult = max(0.4, min(2.6, obs_stage_total / max(1.0, tr.prior_stage_secs.get(cur_k, 15.0))))
            elif st_frac >= 0.12 and stage_elapsed >= 3.0:
                live_stage_rem = (stage_elapsed / st_frac) * (1.0 - st_frac)
                prior_stage_rem = max(1.5, cur_prior - stage_elapsed)
                live_w = min(0.75, 0.25 + st_frac * 0.65)
                cur_stage_rem = prior_stage_rem * (1.0 - live_w) + live_stage_rem * live_w
            else:
                cur_stage_rem = max(2.0, cur_prior - stage_elapsed)

            # Future stages remaining
            future_rem = 0.0
            for k in ordered_keys[cur_idx + 1 :]:
                # Keep AI-only stages less sensitive to local GPU speed multiplier
                m_k = 1.0 if (tr.job_type == "full_autopilot" and k in _AI_BOUND_AUTOPILOT_STAGES) else speed_mult
                future_rem += tr.prior_stage_secs.get(k, 10.0) * m_k

            return max(1.0, cur_stage_rem + future_rem)

        # Single-stage Tab-by-Tab jobs (`transcribe`, `stitch_a_roll`, `render_composition`, `storyboard`, etc.)
        prior_total = tr.prior_total_sec
        prior_rem = max(1.5, prior_total - elapsed)

        if p <= 0.04 or elapsed < 2.5:
            return prior_rem

        live_rem = (elapsed / p) * (1.0 - p)
        # Clamp wild early spikes against prior so 1 slow opening frame doesn't show 45m on a 30s render
        lo_bound = max(1.0, prior_rem * 0.30)
        hi_bound = max(prior_total * 2.8, prior_rem * 3.0)
        clamped_live = max(lo_bound, min(hi_bound, live_rem))

        # Blend: early uses history/hardware prior; as p approaches 1.0, trusts live measured pace more
        live_weight = min(0.82, max(0.15, (p - 0.04) * 1.1))
        if tr.sample_count == 0:
            # Without past samples on this PC, trust live measured pace faster
            live_weight = min(0.88, live_weight + 0.15)
        return max(1.0, prior_rem * (1.0 - live_weight) + clamped_live * live_weight)

    def finish_job(
        self,
        job_id: str,
        *,
        status: str,
        now_mono: float | None = None,
    ) -> JobTimingRecord | None:
        """Record completed job timing into persistent `job_timings.jsonl` and clean up tracker."""
        now_m = now_mono if now_mono is not None else time.monotonic()
        with self._lock:
            tr = self._active.pop(job_id, None)
        if tr is None or status != "completed":
            return None

        total_sec = round(max(0.5, now_m - tr.started_mono), 2)
        stage_dt = max(0.0, now_m - tr.stage_started_mono)
        tr.completed_stage_secs[tr.current_stage_key] = round(
            tr.completed_stage_secs.get(tr.current_stage_key, 0.0) + stage_dt, 2
        )
        # Skip ultra-short trivial no-op runs (< 1.0s) from polluting timing history
        if total_sec < 1.0:
            return None

        units = compute_workload_units(tr.job_type, tr.workload)
        rec = JobTimingRecord(
            job_type=tr.job_type,
            hardware_key=tr.hardware_key,
            compute_score=tr.compute_score,
            video_encoder=tr.video_encoder,
            workload=tr.workload,
            workload_units=units,
            total_duration_sec=total_sec,
            sec_per_unit=round(total_sec / max(0.25, units), 3),
            stage_durations={k: round(v, 2) for k, v in tr.completed_stage_secs.items() if v > 0.0},
        )
        save_timing_record(rec, storage_root=self._storage_root)
        return rec

    def get_live_eta(self, job_id: str, *, status: str, progress: float, message: str) -> JobEtaOut | None:
        with self._lock:
            if job_id not in self._active:
                return None
        return self.update_and_estimate(job_id, status=status, progress=progress, message=message)


eta_registry = ETAEstimatorRegistry()
