"""Stage 2 (Transcription, Script Approval, Multi-Short Batch Stitch) & Stage 3 (A-Roll Edit/Download) APIs."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Literal

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile, status
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.ffmpeg_utils import probe_media
from app.core.queue import ProgressCallback, task_queue
from app.core.storage import StorageManager
from app.db.database import SessionLocal, get_db
from app.db.models import ArtifactVersion, MediaAsset, Project
from app.schemas.edl import MasterCutEDL, Resolution
from app.schemas.media import JobOut, parse_studio_options
from app.schemas.script import ApprovedScriptDocument, ScriptProposalDocument
from app.schemas.shorts import PlannedShortVideo, ShortsPlanDocument, StitchedShortStatus
from app.schemas.transcript import TranscriptDocument
from app.services.edl_stitcher import build_master_cut_edl, remap_transcript_to_edl, render_a_roll
from app.services.script_director import generate_script_proposal
from app.services.shorts_planner import generate_shorts_plan
from app.services.transcription import (
    ClipTranscribeSpec,
    format_clip_transcript_txt,
    transcribe_project_clips,
)

router = APIRouter(prefix="/api/projects/{project_id}/script", tags=["script"])


class TranscribeRequest(BaseModel):
    mode: Literal["auto", "gemini", "whisper", "mock"] = "auto"


class PlanShortsRequest(BaseModel):
    num_shorts: int | None = Field(default=None, ge=0, le=60)  # None or 0 = Auto (Max 1m + 2m + 3m stories)
    max_duration_sec: int = Field(default=180, ge=0, le=240)  # 0 = Multi-tier Auto (Max 1m + 2m + 3m together)
    multi_tier_auto: bool | None = None


class BatchStitchShortsRequest(BaseModel):
    selected_short_ids: list[str] | None = None
    shorts_override: list[PlannedShortVideo] | None = None
    cut_padding_preset: Literal["tight", "natural", "custom"] = "tight"
    cut_padding_ms: int = Field(default=50, ge=0, le=1000)
    crossfade_ms: int = Field(default=35, ge=0, le=100)
    denoise_enabled: bool = True
    remove_pauses_over_sec: float | None = Field(default=0.35, ge=0.15, le=3.0)
    remove_filler_words: bool = True
    pacing_speed: float | None = Field(default=None, ge=0.85, le=1.35)


class EditARollRequest(BaseModel):
    excluded_word_ids: list[str] = Field(default_factory=list)
    remove_pauses_over_sec: float | None = Field(default=0.45, ge=0.15, le=3.0)
    remove_filler_words: bool = True
    cut_padding_ms: int | None = Field(default=None, ge=0, le=1000)
    crossfade_ms: int | None = Field(default=None, ge=0, le=100)
    denoise_enabled: bool | None = None


class AIScriptPromptEditRequest(BaseModel):
    prompt: str = Field(..., min_length=3, max_length=1200)
    target_short_id: str | None = None
    reference_paths: list[str] = Field(default_factory=list)
    remember_preference: bool = True


def _resolve_video_source_path(asset: MediaAsset) -> Path:
    if asset.synced_path and Path(asset.synced_path).is_file():
        return Path(asset.synced_path)
    return Path(asset.original_path)


def _probe_target_resolution_and_fps(
    raw_videos: list[MediaAsset],
    asset_paths: dict[str, Path],
    *,
    quality_preset: str = "1080p",
    force_vertical: bool = False,
) -> tuple[Resolution, int]:
    """Probe actual display resolution (including portrait rotation) and cap cleanly to 720p, 1080p, or native 4K."""
    first_path = asset_paths[raw_videos[0].id]
    try:
        first_probe = probe_media(first_path)
        w = first_probe.width or raw_videos[0].width or 1920
        h = first_probe.height or raw_videos[0].height or 1080
        fps = max(24, min(60, int(round(first_probe.fps or raw_videos[0].fps or 30))))
    except Exception:  # noqa: BLE001
        w = raw_videos[0].width or 1920
        h = raw_videos[0].height or 1080
        fps = 30

    q_norm = (quality_preset or "1080p").strip().lower()
    if force_vertical:
        if q_norm == "720p":
            return Resolution(width=720, height=1280), max(24, min(60, fps))
        if q_norm in ("4k", "2160p"):
            return Resolution(width=2160, height=3840), max(24, min(60, fps))
        return Resolution(width=1080, height=1920), max(24, min(60, fps))

    max_short_edge = 720 if q_norm == "720p" else (2160 if q_norm in ("4k", "2160p") else 1080)

    if h > w and w > max_short_edge:
        scale = float(max_short_edge) / w
        w = max_short_edge
        h = max(2, int(round(h * scale / 2.0)) * 2)
    elif w >= h and h > max_short_edge:
        scale = float(max_short_edge) / h
        h = max_short_edge
        w = max(2, int(round(w * scale / 2.0)) * 2)
    return Resolution(width=w, height=h), fps


def _execute_single_stitch(
    *,
    storage: StorageManager,
    project_id: str,
    approved_doc: ApprovedScriptDocument,
    approved_ver: int,
    transcript_doc: TranscriptDocument,
    asset_paths: dict[str, Path],
    asset_durations: dict[str, float],
    resolution: Resolution,
    fps: int,
    on_progress: ProgressCallback,
    short_id: str | None = None,
    short_title: str | None = None,
    set_active: bool = True,
    voiceover_bridge: dict | None = None,
) -> dict:
    edl = build_master_cut_edl(
        approved_doc,
        approved_script_version=approved_ver,
        asset_durations=asset_durations,
        transcript=transcript_doc,
        asset_paths=asset_paths,
        cache_dir=storage.transcripts_dir(project_id),
        fps=fps,
        resolution=resolution,
    )
    stitched_transcript = remap_transcript_to_edl(transcript_doc, edl)
    from app.services.multilingual_understanding import ensure_stitched_clause_translations

    stitched_transcript = ensure_stitched_clause_translations(stitched_transcript)

    with SessionLocal() as inner_db:
        edl_rec = storage.save_versioned_artifact(inner_db, project_id, "master_cut", edl)
        a_roll_ver = edl_rec.version
        edl_rec_id = edl_rec.id

    a_roll_file = storage.renders_dir(project_id) / f"a_roll_v{a_roll_ver}.mp4"
    a_roll_proxy = storage.proxies_dir(project_id) / f"a_roll_v{a_roll_ver}_proxy.mp4"
    audio_preset = "stage_mic_hall"
    with SessionLocal() as p_db:
        p_obj = p_db.get(Project, project_id)
        if p_obj:
            audio_preset = getattr(p_obj, "audio_enhance_preset", "stage_mic_hall") or "stage_mic_hall"
    render_stats = render_a_roll(
        edl,
        asset_paths=asset_paths,
        output_path=a_roll_file,
        proxy_path=a_roll_proxy,
        on_progress=on_progress,
        audio_enhance_preset=audio_preset,
    )

    # Optional 3-Second Cold-Viewer Intro Voiceover Bridge (Gemini 3.8 Flash TTS cloned voice or browser mic!)
    bridge_added_sec = 0.0
    if isinstance(voiceover_bridge, dict):
        from app.services.voice_bridge_service import (
            prepend_voiceover_bridge_to_aroll,
            resolve_bcp47_language,
            synthesize_voiceover_bridge,
        )

        raw_ap = str(voiceover_bridge.get("audio_path") or "").strip()
        bridge_wav = Path(raw_ap) if raw_ap else None
        script_spoken = str(voiceover_bridge.get("script_spoken") or "").strip()
        script_en = str(voiceover_bridge.get("script_en") or "").strip()
        ctx_strategy = str(voiceover_bridge.get("context_strategy") or "").strip()

        # Hands-free auto-synthesis when AI picked `voiceover_bridge_plus_banner` and audio wasn't pre-recorded
        if (bridge_wav is None or not bridge_wav.is_file()) and ctx_strategy == "voiceover_bridge_plus_banner" and script_spoken:
            try:
                on_progress(0.90, "Generating 3s speaker-voice intro bridge (Gemini 3.8 Flash TTS)...")
                auto_wav = storage.proxies_dir(project_id) / "voiceover_bridges" / f"{short_id or f'v{a_roll_ver}'}_auto_tts.wav"
                det_lang = (
                    transcript_doc.clips[0].language
                    if (transcript_doc and transcript_doc.clips)
                    else "en"
                )
                tts_res = synthesize_voiceover_bridge(
                    script_text=script_spoken,
                    output_wav=auto_wav,
                    language_code=resolve_bcp47_language(det_lang, text_hint=script_spoken),
                    project_id=project_id,
                )
                bridge_wav = Path(tts_res["audio_path"])
            except Exception:  # noqa: BLE001
                bridge_wav = None

        if bridge_wav is not None and bridge_wav.is_file():
            try:
                on_progress(0.93, "Stitching 3s voiceover context intro onto A-roll...")
                vis_src = next((p for p in asset_paths.values() if p.is_file()), None)
                _, stitched_transcript, bridge_added_sec = prepend_voiceover_bridge_to_aroll(
                    a_roll_mp4=a_roll_file,
                    stitched_transcript=stitched_transcript,
                    bridge_wav_path=bridge_wav,
                    bridge_script_spoken=script_spoken,
                    bridge_script_en=script_en,
                    visual_source_mp4=vis_src,
                )
                # Refresh browser preview proxy so the 3s intro is audible in preview immediately
                if a_roll_proxy.is_file():
                    from app.services.ingestion import generate_video_proxy

                    try:
                        generate_video_proxy(a_roll_file, a_roll_proxy)
                    except Exception:  # noqa: BLE001
                        pass
                if bridge_added_sec > 0.0:
                    render_stats["duration_sec"] = round(float(render_stats.get("duration_sec") or 0.0) + bridge_added_sec, 3)
                    render_stats["voiceover_bridge_sec"] = bridge_added_sec
            except Exception:  # noqa: BLE001
                bridge_added_sec = 0.0

    with SessionLocal() as inner_db:
        stitched_t_rec = storage.save_versioned_artifact(
            inner_db, project_id, "stitched_transcript", stitched_transcript
        )

    meta_payload = {
        **render_stats,
        "short_id": short_id,
        "short_title": short_title,
        "approved_script_version": approved_ver,
        "stitch_resolution": f"{resolution.width}x{resolution.height}",
        "voiceover_bridge_sec": bridge_added_sec,
    }

    with SessionLocal() as inner_db:
        rec = inner_db.get(ArtifactVersion, edl_rec_id)
        if rec:
            rec.metadata_json = json.dumps(meta_payload)
        proj = inner_db.get(Project, project_id)
        if proj:
            proj.current_stage = max(proj.current_stage, 3)
            proj.status = f"a_roll_v{a_roll_ver}"
            if set_active:
                proj.active_master_cut_version = a_roll_ver
                proj.active_short_id = short_id
            inner_db.commit()

    return {
        "master_cut_version": a_roll_ver,
        "stitched_transcript_version": stitched_t_rec.version,
        "short_id": short_id,
        "short_title": short_title,
        "a_roll_url": storage.to_media_url(a_roll_file),
        "a_roll_proxy_url": storage.to_media_url(a_roll_proxy),
        **render_stats,
    }


def _submit_stitch_job(
    *,
    project_id: str,
    approved_doc: ApprovedScriptDocument,
    approved_ver: int,
    transcript_doc: TranscriptDocument,
    raw_videos: list[MediaAsset],
    short_id: str | None = None,
    short_title: str | None = None,
) -> JobOut:
    storage = StorageManager()
    asset_paths = {a.id: _resolve_video_source_path(a) for a in raw_videos}
    asset_durations = {a.id: float(a.duration_sec or 0.0) for a in raw_videos}
    with SessionLocal() as p_db:
        p_obj = p_db.get(Project, project_id)
        opts = parse_studio_options(p_obj)
    phase1_quality = (
        "720p" if (opts.master_quality == "720p" or not opts.auto_render_high_quality) else opts.master_quality
    )
    resolution, fps = _probe_target_resolution_and_fps(
        raw_videos,
        asset_paths,
        quality_preset=phase1_quality,
        force_vertical=opts.force_vertical_9_16,
    )
    if abs(float(approved_doc.pacing_speed or 1.0) - 1.0) < 0.001 and abs(opts.pacing_speed - 1.0) >= 0.001:
        approved_doc = approved_doc.model_copy(update={"pacing_speed": opts.pacing_speed})

    def _run_stitch(on_progress: ProgressCallback) -> dict:
        on_progress(0.05, "Computing deterministic Master Cut EDL (removing pauses & fillers)...")
        return _execute_single_stitch(
            storage=storage,
            project_id=project_id,
            approved_doc=approved_doc,
            approved_ver=approved_ver,
            transcript_doc=transcript_doc,
            asset_paths=asset_paths,
            asset_durations=asset_durations,
            resolution=resolution,
            fps=fps,
            on_progress=on_progress,
            short_id=short_id,
            short_title=short_title,
            set_active=True,
        )

    job = task_queue.submit(project_id=project_id, job_type="stitch_a_roll", runner=_run_stitch)
    return JobOut.model_validate(job)


def _compute_stitched_shorts_statuses(
    db: Session,
    storage: StorageManager,
    project: Project,
    plan: ShortsPlanDocument,
) -> list[StitchedShortStatus]:
    """Resolve live stitch, storyboard, composition, and final render status for every Short in `plan`."""
    mc_rows = db.scalars(
        select(ArtifactVersion)
        .where(ArtifactVersion.project_id == project.id, ArtifactVersion.artifact_type == "master_cut")
        .order_by(ArtifactVersion.version.desc())
    ).all()

    latest_mc_by_short: dict[str, tuple[ArtifactVersion, dict]] = {}
    for row in mc_rows:
        if not row.metadata_json:
            continue
        try:
            meta = json.loads(row.metadata_json)
        except Exception:  # noqa: BLE001
            continue
        sid = meta.get("short_id")
        if sid and sid not in latest_mc_by_short:
            latest_mc_by_short[str(sid)] = (row, meta)

    active_sid = getattr(project, "active_short_id", None)
    active_mc = getattr(project, "active_master_cut_version", None)
    statuses: list[StitchedShortStatus] = []

    for sh in plan.shorts:
        hit = latest_mc_by_short.get(sh.short_id)
        if not hit:
            statuses.append(
                StitchedShortStatus(
                    short_id=sh.short_id,
                    title=sh.title,
                    is_active=(active_sid == sh.short_id),
                    stage_progress="planned",
                )
            )
            continue

        mc_rec, mc_meta = hit
        mc_ver = mc_rec.version
        sb = storage.load_artifact_for_master_cut(db, project.id, "storyboard", mc_ver)
        comp = storage.load_artifact_for_master_cut(db, project.id, "composition", mc_ver)

        stage_prog: Literal["planned", "stitched", "storyboarded", "composed", "rendered"] = "stitched"
        sb_ver = sb[0].version if sb else None
        comp_ver: int | None = None
        final_url: str | None = None
        final_dl: str | None = None

        if sb:
            stage_prog = "storyboarded"
        if comp:
            comp_ver = comp[0].version
            stage_prog = "composed"
            c_meta = json.loads(comp[0].metadata_json) if comp[0].metadata_json else {}
            out_p = c_meta.get("output_path")
            if out_p and Path(out_p).is_file():
                stage_prog = "rendered"
                final_url = storage.to_media_url(c_meta.get("proxy_path") or out_p)
                final_dl = f"/api/projects/{project.id}/composition/download?version={comp_ver}"

        is_act = (active_sid == sh.short_id) or (active_sid is None and active_mc == mc_ver)
        statuses.append(
            StitchedShortStatus(
                short_id=sh.short_id,
                title=sh.title,
                is_active=is_act,
                master_cut_version=mc_ver,
                stitched_duration_sec=mc_meta.get("duration_sec"),
                measured_lufs=mc_meta.get("measured_lufs"),
                a_roll_url=storage.to_media_url(mc_meta.get("a_roll_path")),
                a_roll_proxy_url=storage.to_media_url(mc_meta.get("a_roll_proxy_path")),
                a_roll_download_url=f"/api/projects/{project.id}/script/a-roll/download?version={mc_ver}",
                stage_progress=stage_prog,
                storyboard_version=sb_ver,
                composition_version=comp_ver,
                final_rendered_url=final_url,
                final_download_url=final_dl,
            )
        )
    return statuses


@router.post("/transcribe", response_model=JobOut, status_code=status.HTTP_202_ACCEPTED)
async def start_transcription(
    project_id: str,
    body: TranscribeRequest | None = None,
    db: Session = Depends(get_db),
):
    project = db.get(Project, project_id)
    if not project:
        raise HTTPException(status_code=404, detail="Project not found")

    raw_videos = db.scalars(
        select(MediaAsset)
        .where(MediaAsset.project_id == project_id, MediaAsset.role == "raw_video")
        .order_by(MediaAsset.order_index)
    ).all()
    if not raw_videos:
        raise HTTPException(status_code=400, detail="Upload at least one raw video before transcribing.")

    storage = StorageManager()
    # Stage-1 Pre-Triage (Addition #3): skip paid audio STT on clips already triaged as pure silent B-roll!
    from app.services.folder_vault import load_folder_vault_index

    ws_raw = getattr(project, "workspace_dir", None)
    work_dir = Path(ws_raw).parent.parent if ws_raw and Path(ws_raw).parent.name == "_ai_studio_data" else None
    work_vault = load_folder_vault_index(work_dir)
    silent_broll_names = {
        c.filename.lower() for c in (work_vault.clips if work_vault else []) if c.triage_bucket == "pure_broll_silent"
    }

    clip_specs: list[ClipTranscribeSpec] = []
    skipped_broll_count = 0
    for a in raw_videos:
        if a.filename.lower() in silent_broll_names and len(raw_videos) > 1:
            skipped_broll_count += 1
            continue
        full_src = _resolve_video_source_path(a)
        audio_src = full_src
        if a.proxy_path and Path(a.proxy_path).is_file():
            audio_src = Path(a.proxy_path)
        clip_specs.append(
            ClipTranscribeSpec(
                asset_id=a.id,
                audio_source_path=audio_src,
                original_path=Path(a.original_path),
                display_name=a.filename,
                known_duration_sec=float(a.duration_sec) if a.duration_sec else None,
                context_hint=f"Project: {project.name} | Clip: {a.filename}",
            )
        )
    req_mode = body.mode if body else "auto"
    mode = parse_studio_options(project).transcribe_mode if req_mode == "auto" else req_mode

    def _run_transcribe(on_progress: ProgressCallback) -> dict:
        from app.services.clip_intelligence import ensure_project_clip_intelligence
        from app.services.multilingual_understanding import ensure_bilingual_transcript

        on_progress(0.05, f"Preparing low-memory incremental transcription for {len(clip_specs)} clip(s)...")
        transcript = transcribe_project_clips(
            project_id,
            clip_specs,
            mode=mode,
            on_progress=lambda p, msg: on_progress(round(0.05 + 0.75 * p, 3), msg),
        )
        on_progress(0.81, "Translating multilingual speech clauses...")
        transcript = ensure_bilingual_transcript(transcript)
        with SessionLocal() as inner_db:
            all_assets = inner_db.scalars(select(MediaAsset).where(MediaAsset.project_id == project_id)).all()
            ensure_project_clip_intelligence(
                project_id=project_id,
                assets=list(all_assets),
                transcript=transcript,
                storage=storage,
                on_progress=lambda p, msg: on_progress(round(0.83 + 0.13 * p, 3), msg),
            )
            on_progress(0.97, "Saving immutable versioned transcript artifact...")
            art = storage.save_versioned_artifact(inner_db, project_id, "transcript", transcript)
            proj = inner_db.get(Project, project_id)
            if proj:
                proj.current_stage = max(proj.current_stage, 2)
                proj.status = "transcribed"
                inner_db.commit()
            version = art.version
        tr_dir = storage.transcripts_dir(project_id)
        return {
            "transcript_version": version,
            "clip_count": len(transcript.clips),
            "transcripts_dir": str(tr_dir),
            "full_transcript_txt_url": storage.to_media_url(tr_dir / "full_project_transcript.txt"),
        }

    job = task_queue.submit(project_id=project_id, job_type="transcribe", runner=_run_transcribe)
    return JobOut.model_validate(job)


@router.get("/transcript")
def get_transcript(project_id: str, version: int | None = None, db: Session = Depends(get_db)):
    storage = StorageManager()
    loaded = storage.load_artifact_json(db, project_id, "transcript", version=version)
    if not loaded:
        raise HTTPException(status_code=404, detail="No transcript generated yet")
    rec, data = loaded
    tr_dir = storage.transcripts_dir(project_id)
    full_txt = tr_dir / "full_project_transcript.txt"
    if not full_txt.is_file():
        try:
            doc = TranscriptDocument.model_validate(data)
            blocks = [f"PROJECT TRANSCRIPT — {project_id}", f"Total Clips: {len(doc.clips)}", "=" * 72, ""]
            for idx, clip in enumerate(doc.clips, start=1):
                txt = format_clip_transcript_txt(clip, clip_index=idx, total_clips=len(doc.clips))
                (tr_dir / f"{idx:03d}_{clip.asset_id}.txt").write_text(txt, encoding="utf-8")
                blocks.append(txt)
            full_txt.write_text("\n".join(blocks), encoding="utf-8")
        except Exception:  # noqa: BLE001
            pass
    txt_files = sorted(p.name for p in tr_dir.glob("*.txt")) if tr_dir.is_dir() else []
    return {
        "version": rec.version,
        "artifact_id": rec.id,
        "transcript": data,
        "transcripts_dir": str(tr_dir),
        "full_transcript_txt_url": storage.to_media_url(full_txt) if full_txt.is_file() else None,
        "txt_files": txt_files,
    }


@router.post("/analyze", response_model=JobOut, status_code=status.HTTP_202_ACCEPTED)
async def run_script_director(project_id: str, db: Session = Depends(get_db)):
    project = db.get(Project, project_id)
    if not project:
        raise HTTPException(status_code=404, detail="Project not found")

    storage = StorageManager()
    loaded = storage.load_artifact_json(db, project_id, "transcript")
    if not loaded:
        raise HTTPException(status_code=400, detail="Run transcription first before Script Director analysis.")

    transcript_rec, transcript_data = loaded
    transcript_doc = TranscriptDocument.model_validate(transcript_data)
    t_ver = transcript_rec.version

    def _run_director(on_progress: ProgressCallback) -> dict:
        from app.services.clip_intelligence import load_compact_clip_intel_for_prompt
        from app.services.skill_evolution import get_active_preferences_prompt

        on_progress(0.12, "Loading per-clip visual intelligence & learned editing rules...")
        with SessionLocal() as inner_db:
            all_assets = list(inner_db.scalars(select(MediaAsset).where(MediaAsset.project_id == project_id)).all())
        visual_intel = load_compact_clip_intel_for_prompt(
            project_id=project_id,
            assets=all_assets,
            transcript=transcript_doc,
            storage=storage,
        )
        prefs = get_active_preferences_prompt(stage="script")
        on_progress(0.25, "Running Script Director AI to cut fillers/pauses & rank repeated takes...")
        proposal = generate_script_proposal(
            transcript_doc,
            transcript_version=t_ver,
            clip_visual_intel=visual_intel,
            learned_preferences_prompt=prefs,
        )
        on_progress(0.85, "Saving immutable script proposal...")
        with SessionLocal() as inner_db:
            art = storage.save_versioned_artifact(inner_db, project_id, "script_proposal", proposal)
            proj = inner_db.get(Project, project_id)
            if proj:
                proj.status = "script_proposed"
                inner_db.commit()
            version = art.version
        return {"proposal_version": version, "segment_count": len(proposal.segments)}

    job = task_queue.submit(project_id=project_id, job_type="script_director", runner=_run_director)
    return JobOut.model_validate(job)


@router.get("/proposal")
def get_script_proposal(project_id: str, version: int | None = None, db: Session = Depends(get_db)):
    storage = StorageManager()
    loaded = storage.load_artifact_json(db, project_id, "script_proposal", version=version)
    if not loaded:
        raise HTTPException(status_code=404, detail="No script proposal generated yet")
    rec, data = loaded
    return {"version": rec.version, "artifact_id": rec.id, "proposal": ScriptProposalDocument.model_validate(data)}


@router.post("/ai-edit", response_model=JobOut, status_code=status.HTTP_202_ACCEPTED)
async def apply_ai_prompt_to_script(
    project_id: str,
    body: AIScriptPromptEditRequest,
    db: Session = Depends(get_db),
):
    """Apply a natural-language AI edit to the Multi-Short Plan and/or Script Proposal using Clip Intelligence."""
    project = db.get(Project, project_id)
    if not project:
        raise HTTPException(status_code=404, detail="Project not found")

    storage = StorageManager()
    loaded_tr = storage.load_artifact_json(db, project_id, "transcript")
    if not loaded_tr:
        raise HTTPException(status_code=400, detail="Run transcription first before AI script editing.")
    tr_doc = TranscriptDocument.model_validate(loaded_tr[1])

    loaded_plan = storage.load_artifact_json(db, project_id, "shorts_plan")
    plan_doc = ShortsPlanDocument.model_validate(loaded_plan[1]) if loaded_plan else None
    plan_parent = loaded_plan[0].version if loaded_plan else None

    loaded_prop = storage.load_artifact_json(db, project_id, "script_proposal")
    prop_doc = ScriptProposalDocument.model_validate(loaded_prop[1]) if loaded_prop else None
    prop_parent = loaded_prop[0].version if loaded_prop else None

    if plan_doc is None and prop_doc is None:
        raise HTTPException(status_code=400, detail="Generate a Shorts Plan or Script Proposal first.")

    def _run_ai_script_edit(on_progress: ProgressCallback) -> dict:
        from app.services.ai_stage_copilot import apply_script_ai_prompt

        on_progress(0.15, "Scanning per-clip visual & speech intelligence for your request...")
        with SessionLocal() as inner_db:
            assets = list(inner_db.scalars(select(MediaAsset).where(MediaAsset.project_id == project_id)).all())

        on_progress(0.45, "Applying AI script & duration edits across segments...")
        res = apply_script_ai_prompt(
            project_id=project_id,
            prompt=body.prompt,
            transcript=tr_doc,
            assets=assets,
            shorts_plan=plan_doc,
            script_proposal=prop_doc,
            target_short_id=body.target_short_id,
            reference_paths=[Path(p) for p in body.reference_paths if p],
            remember_preference=body.remember_preference,
            storage=storage,
        )

        new_plan_ver = None
        new_prop_ver = None
        with SessionLocal() as inner_db:
            if res["updated_shorts_plan"] is not None:
                p_rec = storage.save_versioned_artifact(
                    inner_db,
                    project_id,
                    "shorts_plan",
                    res["updated_shorts_plan"],
                    parent_version=plan_parent,
                )
                new_plan_ver = p_rec.version
            if res["updated_proposal"] is not None:
                pr_rec = storage.save_versioned_artifact(
                    inner_db,
                    project_id,
                    "script_proposal",
                    res["updated_proposal"],
                    parent_version=prop_parent,
                )
                new_prop_ver = pr_rec.version

        on_progress(0.98, res["summary"])
        return {
            "shorts_plan_version": new_plan_ver,
            "script_proposal_version": new_prop_ver,
            "excluded_word_ids": res["excluded_word_ids"],
            "clip_matches_count": len(res["clip_intelligence_matches"]),
            "newly_learned_clip_facts_count": len(res["newly_learned_clip_facts"]),
            "summary": res["summary"],
        }

    job = task_queue.submit(project_id=project_id, job_type="ai_script_edit", runner=_run_ai_script_edit)
    return JobOut.model_validate(job)


# --- Multi-Short (Auto-Count Complete-Story Shorts + Batch Stitch All + Active Switcher) ---


@router.post("/plan-shorts", response_model=JobOut, status_code=status.HTTP_202_ACCEPTED)
async def plan_multiple_shorts(
    project_id: str,
    body: PlanShortsRequest,
    db: Session = Depends(get_db),
):
    project = db.get(Project, project_id)
    if not project:
        raise HTTPException(status_code=404, detail="Project not found")

    storage = StorageManager()
    loaded = storage.load_artifact_json(db, project_id, "transcript")
    if not loaded:
        raise HTTPException(status_code=400, detail="Run transcription first before planning multiple Shorts.")
    transcript_rec, transcript_data = loaded
    transcript_doc = TranscriptDocument.model_validate(transcript_data)
    t_ver = transcript_rec.version
    req_count = body.num_shorts if (body.num_shorts and body.num_shorts > 0) else None
    use_multi_tier = (
        body.multi_tier_auto
        if body.multi_tier_auto is not None
        else (body.max_duration_sec == 0 or (req_count is None and body.max_duration_sec in (120, 180)))
    )
    eff_max_sec = 180 if body.max_duration_sec == 0 else max(20, body.max_duration_sec)

    def _run_plan(on_progress: ProgressCallback) -> dict:
        from app.services.clip_intelligence import load_compact_clip_intel_for_prompt
        from app.services.skill_evolution import get_active_preferences_prompt

        on_progress(0.08, "Loading per-clip visual intelligence (`clip_intel`)...")
        with SessionLocal() as inner_db:
            all_assets = list(inner_db.scalars(select(MediaAsset).where(MediaAsset.project_id == project_id)).all())
        visual_intel = load_compact_clip_intel_for_prompt(
            project_id=project_id,
            assets=all_assets,
            transcript=transcript_doc,
            storage=storage,
        )
        prefs = get_active_preferences_prompt(stage="script")

        if use_multi_tier:
            desc = "maximum 1m (<=60s), 2m (<=120s) & 3m (<=180s) complete-story videos together"
        elif req_count:
            desc = f"up to {req_count} complete-story Shorts (max {eff_max_sec}s each)"
        else:
            desc = f"maximum best complete-story Shorts (max {eff_max_sec}s each)"
        on_progress(0.20, f"AI Story Strategist analyzing whole shoot + clip visuals to extract {desc}...")
        plan = generate_shorts_plan(
            transcript_doc,
            transcript_version=t_ver,
            num_shorts=req_count,
            max_duration_sec=eff_max_sec,
            multi_tier_auto=use_multi_tier,
            clip_visual_intel=visual_intel,
            learned_preferences_prompt=prefs,
        )
        on_progress(0.88, f"Saving immutable Multi-Short plan ({len(plan.shorts)} complete-story Shorts)...")
        with SessionLocal() as inner_db:
            art = storage.save_versioned_artifact(inner_db, project_id, "shorts_plan", plan)
            ver = art.version
        return {"shorts_plan_version": ver, "short_count": len(plan.shorts)}

    job = task_queue.submit(project_id=project_id, job_type="plan_shorts", runner=_run_plan)
    return JobOut.model_validate(job)


@router.get("/shorts-plan")
def get_shorts_plan(project_id: str, version: int | None = None, db: Session = Depends(get_db)):
    project = db.get(Project, project_id)
    if not project:
        raise HTTPException(status_code=404, detail="Project not found")
    storage = StorageManager()
    loaded = storage.load_artifact_json(db, project_id, "shorts_plan", version=version)
    if not loaded:
        raise HTTPException(status_code=404, detail="No Multi-Short plan generated yet")
    rec, data = loaded
    plan = ShortsPlanDocument.model_validate(data)
    statuses = _compute_stitched_shorts_statuses(db, storage, project, plan)
    return {
        "version": rec.version,
        "artifact_id": rec.id,
        "active_short_id": getattr(project, "active_short_id", None),
        "active_master_cut_version": getattr(project, "active_master_cut_version", None),
        "plan": plan,
        "stitched_shorts": statuses,
    }


@router.post("/shorts-plan/stitch-all", response_model=JobOut, status_code=status.HTTP_202_ACCEPTED)
async def approve_and_stitch_all_shorts(
    project_id: str,
    body: BatchStitchShortsRequest,
    db: Session = Depends(get_db),
):
    """Approve and stitch ALL selected Shorts in one batch job so every Short is ready to preview/download/edit."""
    project = db.get(Project, project_id)
    if not project:
        raise HTTPException(status_code=404, detail="Project not found")

    storage = StorageManager()
    loaded_plan = storage.load_artifact_json(db, project_id, "shorts_plan")
    if not loaded_plan:
        raise HTTPException(status_code=404, detail="Generate a Multi-Short plan before batch stitching.")
    plan_rec, plan_data = loaded_plan
    plan = ShortsPlanDocument.model_validate(plan_data)

    # Persist updated segment toggles/edits if user customized segments before clicking Stitch All
    if body.shorts_override:
        plan = plan.model_copy(update={"shorts": body.shorts_override})
        plan_rec = storage.save_versioned_artifact(db, project_id, "shorts_plan", plan, parent_version=plan_rec.version)

    selected_set = set(body.selected_short_ids) if body.selected_short_ids else {s.short_id for s in plan.shorts}
    chosen_shorts = [s for s in plan.shorts if s.short_id in selected_set and any(seg.included for seg in s.segments)]
    if not chosen_shorts:
        raise HTTPException(status_code=400, detail="Select at least one Short with included segments to stitch.")

    # Persist all selected Short IDs so Stages 3–6 work across ALL selected videos together!
    project.selected_short_ids_json = json.dumps([s.short_id for s in chosen_shorts])
    db.commit()

    loaded_tr = storage.load_artifact_json(db, project_id, "transcript", version=plan.transcript_version)
    if not loaded_tr:
        loaded_tr = storage.load_artifact_json(db, project_id, "transcript")
    if not loaded_tr:
        raise HTTPException(status_code=400, detail="Transcript missing for batch stitching.")
    transcript_doc = TranscriptDocument.model_validate(loaded_tr[1])

    raw_videos = list(
        db.scalars(select(MediaAsset).where(MediaAsset.project_id == project_id, MediaAsset.role == "raw_video")).all()
    )
    if not raw_videos:
        raise HTTPException(status_code=400, detail="No raw video assets available.")

    asset_paths = {a.id: _resolve_video_source_path(a) for a in raw_videos}
    asset_durations = {a.id: float(a.duration_sec or 0.0) for a in raw_videos}
    opts = parse_studio_options(project)
    phase1_quality = (
        "720p" if (opts.master_quality == "720p" or not opts.auto_render_high_quality) else opts.master_quality
    )
    effective_pacing = float(body.pacing_speed) if body.pacing_speed is not None else float(opts.pacing_speed)
    resolution, fps = _probe_target_resolution_and_fps(
        raw_videos,
        asset_paths,
        quality_preset=phase1_quality,
        force_vertical=opts.force_vertical_9_16,
    )

    def _run_batch_stitch(on_progress: ProgressCallback) -> dict:
        total = len(chosen_shorts)
        stitched_results: list[dict] = []

        for idx, sh in enumerate(chosen_shorts):
            base_p = idx / float(total)
            span_p = 1.0 / float(total)
            on_progress(
                round(base_p + 0.03 * span_p, 3),
                f"[{idx + 1}/{total}] Stitching {sh.title} (cutting pauses & fillers)...",
            )

            approved_doc = ApprovedScriptDocument(
                project_id=project_id,
                transcript_version=plan.transcript_version,
                cut_padding_preset=body.cut_padding_preset,
                cut_padding_ms=body.cut_padding_ms,
                segments=[seg.model_copy(update={"order": i}) for i, seg in enumerate(sh.segments)],
                approved_by_user=True,
                denoise_enabled=body.denoise_enabled,
                crossfade_ms=body.crossfade_ms,
                target_lufs=-14.0,
                remove_pauses_over_sec=body.remove_pauses_over_sec,
                remove_filler_words=body.remove_filler_words,
                pacing_speed=effective_pacing,
                excluded_word_ids=[],
            )
            with SessionLocal() as inner_db:
                app_rec = storage.save_versioned_artifact(inner_db, project_id, "approved_script", approved_doc)
                app_ver = app_rec.version

            def _sub_progress(sub_pct: float, sub_msg: str, _b=base_p, _s=span_p, _i=idx + 1, _t=total, _tl=sh.title):
                on_progress(round(min(0.99, _b + _s * sub_pct), 3), f"[{_i}/{_t}] {_tl}: {sub_msg}")

            res = _execute_single_stitch(
                storage=storage,
                project_id=project_id,
                approved_doc=approved_doc,
                approved_ver=app_ver,
                transcript_doc=transcript_doc,
                asset_paths=asset_paths,
                asset_durations=asset_durations,
                resolution=resolution,
                fps=fps,
                on_progress=_sub_progress,
                short_id=sh.short_id,
                short_title=sh.title,
                # Activate the first stitched Short as default active Short
                set_active=(idx == 0),
                voiceover_bridge={
                    "audio_path": sh.voiceover_bridge_audio_path,
                    "script_spoken": sh.voiceover_bridge_script_spoken,
                    "script_en": sh.voiceover_bridge_script_en,
                    "context_strategy": sh.context_strategy,
                },
            )
            stitched_results.append(res)

        on_progress(0.99, f"All {total} Shorts stitched & mastered! Select any Short to download or continue editing.")
        return {
            "stitched_count": len(stitched_results),
            "active_short_id": stitched_results[0]["short_id"] if stitched_results else None,
            "active_master_cut_version": stitched_results[0]["master_cut_version"] if stitched_results else None,
            "shorts": stitched_results,
        }

    job = task_queue.submit(project_id=project_id, job_type="stitch_all_shorts", runner=_run_batch_stitch)
    return JobOut.model_validate(job)


@router.post("/shorts-plan/{short_id}/activate")
def activate_stitched_short(project_id: str, short_id: str, db: Session = Depends(get_db)):
    """Select which stitched Short is active across Stages 3–6 (Vision, Storyboard, Timeline, and QA Review)."""
    project = db.get(Project, project_id)
    if not project:
        raise HTTPException(status_code=404, detail="Project not found")

    storage = StorageManager()
    loaded_plan = storage.load_artifact_json(db, project_id, "shorts_plan")
    if not loaded_plan:
        raise HTTPException(status_code=404, detail="No Multi-Short plan found")
    plan = ShortsPlanDocument.model_validate(loaded_plan[1])

    statuses = _compute_stitched_shorts_statuses(db, storage, project, plan)
    target = next((s for s in statuses if s.short_id == short_id), None)
    if not target:
        raise HTTPException(status_code=404, detail=f"Short '{short_id}' not found in plan")
    if target.master_cut_version is None:
        raise HTTPException(
            status_code=400,
            detail=f"Short '{target.title}' is not stitched yet. Click 'Approve & Stitch All Shorts' first.",
        )

    project.active_short_id = short_id
    project.active_master_cut_version = target.master_cut_version
    project.current_stage = max(project.current_stage, 3)
    db.commit()

    return {
        "active_short_id": short_id,
        "active_master_cut_version": target.master_cut_version,
        "title": target.title,
        "stage_progress": target.stage_progress,
    }


@router.post("/shorts-plan/{short_id}/load")
def load_planned_short_into_editor(project_id: str, short_id: str, db: Session = Depends(get_db)):
    """Load one planned Short into this project's Stage 2 Script Editor as the active proposal."""
    storage = StorageManager()
    loaded = storage.load_artifact_json(db, project_id, "shorts_plan")
    if not loaded:
        raise HTTPException(status_code=404, detail="No Multi-Short plan found")
    plan = ShortsPlanDocument.model_validate(loaded[1])
    chosen = next((s for s in plan.shorts if s.short_id == short_id), None)
    if not chosen:
        raise HTTPException(status_code=404, detail=f"Short '{short_id}' not found in plan")

    proposal = ScriptProposalDocument(
        project_id=project_id,
        transcript_version=plan.transcript_version,
        cut_padding_preset="tight",
        cut_padding_ms=50,
        segments=chosen.segments,
    )
    art = storage.save_versioned_artifact(db, project_id, "script_proposal", proposal)
    return {"version": art.version, "proposal": proposal, "loaded_short_title": chosen.title}


@router.post("/shorts-plan/{short_id}/spawn-project", status_code=status.HTTP_201_CREATED)
def spawn_independent_short_project(project_id: str, short_id: str, db: Session = Depends(get_db)):
    """Create a dedicated Studio Project for one Short sharing the same raw media clips on disk (zero copy)."""
    parent_proj = db.get(Project, project_id)
    if not parent_proj:
        raise HTTPException(status_code=404, detail="Source project not found")

    storage = StorageManager()
    loaded_plan = storage.load_artifact_json(db, project_id, "shorts_plan")
    loaded_tr = storage.load_artifact_json(db, project_id, "transcript")
    if not loaded_plan or not loaded_tr:
        raise HTTPException(status_code=404, detail="Shorts plan or transcript missing")

    plan = ShortsPlanDocument.model_validate(loaded_plan[1])
    chosen = next((s for s in plan.shorts if s.short_id == short_id), None)
    if not chosen:
        raise HTTPException(status_code=404, detail=f"Short '{short_id}' not found in plan")

    parent_assets = db.scalars(
        select(MediaAsset).where(MediaAsset.project_id == project_id).order_by(MediaAsset.order_index)
    ).all()

    new_proj = Project(
        name=f"{parent_proj.name} — {chosen.title}"[:195],
        audio_mode=parent_proj.audio_mode,
        style_profile=getattr(parent_proj, "style_profile", "auto") or "auto",
        current_stage=2,
        status="script_proposed",
    )
    db.add(new_proj)
    db.commit()
    db.refresh(new_proj)
    storage.project_dir(new_proj.id)

    asset_id_map: dict[str, str] = {}
    for a in parent_assets:
        cloned = MediaAsset(
            project_id=new_proj.id,
            role=a.role,
            filename=a.filename,
            original_path=a.original_path,
            proxy_path=a.proxy_path,
            synced_path=a.synced_path,
            duration_sec=a.duration_sec,
            width=a.width,
            height=a.height,
            fps=a.fps,
            sample_rate=a.sample_rate,
            channels=a.channels,
            has_audio=a.has_audio,
            sync_offset_ms=a.sync_offset_ms,
            sync_confidence=a.sync_confidence,
            order_index=a.order_index,
        )
        db.add(cloned)
        db.flush()
        asset_id_map[a.id] = cloned.id
    db.commit()

    src_tr = TranscriptDocument.model_validate(loaded_tr[1])
    remapped_tr = src_tr.model_copy(
        update={
            "project_id": new_proj.id,
            "clips": [
                c.model_copy(update={"asset_id": asset_id_map.get(c.asset_id, c.asset_id)}) for c in src_tr.clips
            ],
        }
    )
    tr_art = storage.save_versioned_artifact(db, new_proj.id, "transcript", remapped_tr)

    remapped_segs = [
        seg.model_copy(
            update={
                "takes": [
                    t.model_copy(update={"asset_id": asset_id_map.get(t.asset_id, t.asset_id)}) for t in seg.takes
                ]
            }
        )
        for seg in chosen.segments
    ]
    proposal = ScriptProposalDocument(
        project_id=new_proj.id,
        transcript_version=tr_art.version,
        cut_padding_preset="tight",
        cut_padding_ms=50,
        segments=remapped_segs,
    )
    storage.save_versioned_artifact(db, new_proj.id, "script_proposal", proposal)

    return {"project_id": new_proj.id, "name": new_proj.name}


# --- Stage 3 Approve, Direct A-Roll Edit, Inspect & Download ---


@router.post("/approve", response_model=JobOut, status_code=status.HTTP_202_ACCEPTED)
async def approve_and_stitch(
    project_id: str,
    body: ApprovedScriptDocument,
    db: Session = Depends(get_db),
):
    project = db.get(Project, project_id)
    if not project:
        raise HTTPException(status_code=404, detail="Project not found")

    storage = StorageManager()
    loaded_transcript = storage.load_artifact_json(db, project_id, "transcript", version=body.transcript_version)
    if not loaded_transcript:
        loaded_transcript = storage.load_artifact_json(db, project_id, "transcript")
    if not loaded_transcript:
        raise HTTPException(status_code=400, detail="Missing transcript for script approval.")
    transcript_doc = TranscriptDocument.model_validate(loaded_transcript[1])

    raw_videos = db.scalars(
        select(MediaAsset).where(MediaAsset.project_id == project_id, MediaAsset.role == "raw_video")
    ).all()
    if not raw_videos:
        raise HTTPException(status_code=400, detail="No raw video assets available for stitching.")

    approved_doc = body.model_copy(update={"project_id": project_id, "approved_by_user": True})
    approved_rec = storage.save_versioned_artifact(db, project_id, "approved_script", approved_doc)

    return _submit_stitch_job(
        project_id=project_id,
        approved_doc=approved_doc,
        approved_ver=approved_rec.version,
        transcript_doc=transcript_doc,
        raw_videos=list(raw_videos),
        short_id=None,
        short_title=None,
    )


@router.post("/a-roll/edit", response_model=JobOut, status_code=status.HTTP_202_ACCEPTED)
async def edit_and_restitch_a_roll(
    project_id: str,
    body: EditARollRequest,
    db: Session = Depends(get_db),
):
    """Directly edit the active stitched A-roll (delete struck-out words, tighten pauses/fillers) and re-stitch."""
    project = db.get(Project, project_id)
    if not project:
        raise HTTPException(status_code=404, detail="Project not found")

    storage = StorageManager()
    active_mc = storage.load_active_master_cut(db, project_id)
    prev_short_id: str | None = getattr(project, "active_short_id", None)
    prev_short_title: str | None = None
    target_approved_ver: int | None = None
    if active_mc:
        edl_obj = MasterCutEDL.model_validate(active_mc[1])
        target_approved_ver = edl_obj.approved_script_version
        if active_mc[0].metadata_json:
            mc_meta = json.loads(active_mc[0].metadata_json)
            prev_short_id = mc_meta.get("short_id") or prev_short_id
            prev_short_title = mc_meta.get("short_title")

    loaded_approved = storage.load_artifact_json(db, project_id, "approved_script", version=target_approved_ver)
    if not loaded_approved:
        loaded_approved = storage.load_artifact_json(db, project_id, "approved_script")
    if not loaded_approved:
        raise HTTPException(status_code=400, detail="No approved script found to edit.")
    prev_approved_rec, prev_approved_data = loaded_approved
    base_approved = ApprovedScriptDocument.model_validate(prev_approved_data)

    loaded_tr = storage.load_artifact_json(db, project_id, "transcript", version=base_approved.transcript_version)
    if not loaded_tr:
        loaded_tr = storage.load_artifact_json(db, project_id, "transcript")
    if not loaded_tr:
        raise HTTPException(status_code=400, detail="Transcript missing.")
    transcript_doc = TranscriptDocument.model_validate(loaded_tr[1])

    raw_videos = db.scalars(
        select(MediaAsset).where(MediaAsset.project_id == project_id, MediaAsset.role == "raw_video")
    ).all()
    if not raw_videos:
        raise HTTPException(status_code=400, detail="No raw video assets available.")

    merged_excluded = sorted(set(base_approved.excluded_word_ids) | set(body.excluded_word_ids))
    updated_doc = base_approved.model_copy(
        update={
            "excluded_word_ids": merged_excluded,
            "remove_pauses_over_sec": body.remove_pauses_over_sec,
            "remove_filler_words": body.remove_filler_words,
            "cut_padding_ms": body.cut_padding_ms if body.cut_padding_ms is not None else base_approved.cut_padding_ms,
            "crossfade_ms": body.crossfade_ms if body.crossfade_ms is not None else base_approved.crossfade_ms,
            "denoise_enabled": (
                body.denoise_enabled if body.denoise_enabled is not None else base_approved.denoise_enabled
            ),
        }
    )
    new_rec = storage.save_versioned_artifact(
        db, project_id, "approved_script", updated_doc, parent_version=prev_approved_rec.version
    )

    return _submit_stitch_job(
        project_id=project_id,
        approved_doc=updated_doc,
        approved_ver=new_rec.version,
        transcript_doc=transcript_doc,
        raw_videos=list(raw_videos),
        short_id=prev_short_id,
        short_title=prev_short_title,
    )


@router.get("/a-roll")
def get_latest_a_roll(project_id: str, version: int | None = None, db: Session = Depends(get_db)):
    storage = StorageManager()
    loaded_edl = storage.load_active_master_cut(db, project_id, version=version)
    if not loaded_edl:
        raise HTTPException(status_code=404, detail="No stitched A-roll available yet")
    edl_rec, edl_data = loaded_edl
    edl = MasterCutEDL.model_validate(edl_data)

    loaded_stitched = storage.load_artifact_json(db, project_id, "stitched_transcript", version=edl_rec.version)
    if not loaded_stitched:
        loaded_stitched = storage.load_artifact_json(db, project_id, "stitched_transcript")
    stitched_transcript = loaded_stitched[1] if loaded_stitched else None

    loaded_approved = storage.load_artifact_json(db, project_id, "approved_script", version=edl.approved_script_version)
    approved_settings = loaded_approved[1] if loaded_approved else {}

    meta = json.loads(edl_rec.metadata_json) if edl_rec.metadata_json else {}
    raw_videos = db.scalars(
        select(MediaAsset).where(MediaAsset.project_id == project_id, MediaAsset.role == "raw_video")
    ).all()
    raw_total_sec = round(sum(float(a.duration_sec or 0.0) for a in raw_videos), 3)

    return {
        "version": edl_rec.version,
        "short_id": meta.get("short_id"),
        "short_title": meta.get("short_title"),
        "master_cut": edl,
        "stitched_transcript": stitched_transcript,
        "a_roll_url": storage.to_media_url(meta.get("a_roll_path")),
        "a_roll_proxy_url": storage.to_media_url(meta.get("a_roll_proxy_path")),
        "download_url": f"/api/projects/{project_id}/script/a-roll/download?version={edl_rec.version}",
        "measured_lufs": meta.get("measured_lufs"),
        "measured_tp": meta.get("measured_tp"),
        "raw_total_duration_sec": raw_total_sec,
        "stitched_duration_sec": meta.get("duration_sec") or edl.total_duration_sec,
        "remove_pauses_over_sec": approved_settings.get("remove_pauses_over_sec", 0.45),
        "remove_filler_words": approved_settings.get("remove_filler_words", True),
    }


@router.get("/a-roll/download")
def download_a_roll(project_id: str, version: int | None = None, db: Session = Depends(get_db)):
    project = db.get(Project, project_id)
    if not project:
        raise HTTPException(status_code=404, detail="Project not found")
    storage = StorageManager()
    loaded_edl = storage.load_active_master_cut(db, project_id, version=version)
    if not loaded_edl:
        raise HTTPException(status_code=404, detail="No stitched A-roll available to download")
    edl_rec, _ = loaded_edl
    meta = json.loads(edl_rec.metadata_json) if edl_rec.metadata_json else {}
    file_path = Path(meta.get("a_roll_path") or "")
    if not file_path.is_file():
        raise HTTPException(status_code=404, detail="Stitched A-roll MP4 file missing on disk")

    safe_proj = re.sub(r"[^a-zA-Z0-9_-]+", "_", project.name).strip("_") or "studio"
    short_slug = ""
    if meta.get("short_title"):
        short_slug = "_" + (re.sub(r"[^a-zA-Z0-9_-]+", "_", str(meta["short_title"]))[:40].strip("_"))
    elif meta.get("short_id"):
        short_slug = f"_{meta['short_id']}"
    filename = f"{safe_proj}{short_slug}_stitched_v{edl_rec.version}.mp4"
    return FileResponse(path=str(file_path), media_type="video/mp4", filename=filename)


class AudioPreviewRequest(BaseModel):
    preset: str = "stage_mic_hall"
    start_sec: float = 0.0
    duration_sec: float = 6.0


@router.post("/audio-preview")
def generate_dialogue_audio_ab_preview(
    project_id: str,
    body: AudioPreviewRequest | None = None,
    db: Session = Depends(get_db),
):
    """Generate a fast 6-second Before/After MP3 preview to audition Stage-Mic dialogue cleanup ($0 local)."""
    from app.services.audio_enhancer import render_audio_ab_preview

    project = db.get(Project, project_id)
    if not project:
        raise HTTPException(status_code=404, detail="Project not found")
    storage = StorageManager()
    preset = (body.preset if body else None) or getattr(project, "audio_enhance_preset", "stage_mic_hall")
    st_sec = float(body.start_sec if body else 0.0)
    dur_sec = float(body.duration_sec if body else 6.0)

    # Prefer active stitched A-roll if available, else first raw dialogue clip
    src_path: Path | None = None
    mc_loaded = storage.load_active_master_cut(db, project_id)
    if mc_loaded and mc_loaded[0].metadata_json:
        meta = json.loads(mc_loaded[0].metadata_json)
        p_raw = Path(meta.get("a_roll_path") or "")
        if p_raw.is_file():
            src_path = p_raw
    if src_path is None:
        raw_vids = db.scalars(
            select(MediaAsset)
            .where(MediaAsset.project_id == project_id, MediaAsset.role == "raw_video")
            .order_by(MediaAsset.order_index)
        ).all()
        for a in raw_vids:
            p_cand = _resolve_video_source_path(a)
            if p_cand.is_file() and a.has_audio:
                src_path = p_cand
                break
    if src_path is None:
        raise HTTPException(status_code=400, detail="No video with audio found to preview")

    res = render_audio_ab_preview(
        src_path,
        storage.proxies_dir(project_id) / "audio_preview",
        preset=preset,
        start_sec=st_sec,
        duration_sec=dur_sec,
    )
    return {
        **res,
        "before_url": storage.to_media_url(res["before_path"]),
        "after_url": storage.to_media_url(res["after_path"]),
        "api_cost_inr": 0.0,
    }


class LocalRestitchRequest(BaseModel):
    pause_trim_sec: float = Field(default=0.55, ge=0.15, le=3.0)
    remove_filler_words: bool = True
    audio_enhance_preset: str | None = None


@router.post("/restitch-local", response_model=JobOut, status_code=status.HTTP_202_ACCEPTED)
async def restitch_active_short_locally(
    project_id: str,
    body: LocalRestitchRequest,
    db: Session = Depends(get_db),
):
    """Re-stitch active approved script locally with new pause trim slider & audio preset at ₹0 API cost!"""
    project = db.get(Project, project_id)
    if not project:
        raise HTTPException(status_code=404, detail="Project not found")

    from app.services.audio_enhancer import VALID_AUDIO_PRESETS

    project.pause_trim_sec = float(body.pause_trim_sec)
    if body.audio_enhance_preset in VALID_AUDIO_PRESETS:
        project.audio_enhance_preset = body.audio_enhance_preset
    db.commit()

    storage = StorageManager()
    loaded_app = storage.load_artifact_json(db, project_id, "approved_script")
    loaded_tr = storage.load_artifact_json(db, project_id, "transcript")
    if not loaded_app or not loaded_tr:
        raise HTTPException(status_code=400, detail="Approve or stitch a script first before adjusting pause trim.")

    app_doc = ApprovedScriptDocument.model_validate(loaded_app[1])
    app_doc = app_doc.model_copy(
        update={
            "remove_pauses_over_sec": float(body.pause_trim_sec),
            "remove_filler_words": bool(body.remove_filler_words),
        }
    )
    art_app = storage.save_versioned_artifact(db, project_id, "approved_script", app_doc)
    tr_doc = TranscriptDocument.model_validate(loaded_tr[1])
    raw_videos = db.scalars(
        select(MediaAsset)
        .where(MediaAsset.project_id == project_id, MediaAsset.role == "raw_video")
        .order_by(MediaAsset.order_index)
    ).all()
    return _submit_stitch_job(
        project_id=project_id,
        approved_doc=app_doc,
        approved_ver=art_app.version,
        transcript_doc=tr_doc,
        raw_videos=list(raw_videos),
        short_id=getattr(project, "active_short_id", None),
    )


# ---------------------------------------------------------------------------
# Speaker Voice Cloning (Gemini 3.8 Flash TTS) & 3-Second Intro Voiceover Bridge
# ---------------------------------------------------------------------------


class GenerateVoiceoverBridgeRequest(BaseModel):
    script_spoken: str | None = None
    script_en: str | None = None
    language_code: str | None = None
    voice_profile_id: str | None = None
    prebuilt_voice_name: str = "Charon"


@router.get("/voice-profiles")
def get_project_voice_profiles(project_id: str, db: Session = Depends(get_db)):
    """List saved cloned creator voice profiles + consent phrases + detected project language."""
    project = db.get(Project, project_id)
    if not project:
        raise HTTPException(status_code=404, detail="Project not found")

    from app.services.voice_bridge_service import (
        CONSENT_PHRASES,
        list_voice_profiles,
        resolve_bcp47_language,
    )

    storage = StorageManager()
    detected_lang = "ta-IN"
    loaded_tr = storage.load_artifact_json(db, project_id, "transcript")
    if loaded_tr:
        clips = loaded_tr[1].get("clips") or []
        if clips:
            c0 = clips[0]
            detected_lang = resolve_bcp47_language(
                c0.get("language"),
                text_hint=" ".join(str(w.get("text", "")) for w in (c0.get("words") or [])[:40]),
            )

    return {
        "detected_language_code": detected_lang,
        "tts_model": "gemini-3.8-flash-tts",
        "estimated_cost_per_3s_inr": 0.07,
        "consent_phrases": CONSENT_PHRASES,
        "profiles": list_voice_profiles(),
    }


@router.post("/voice-profiles/register")
async def register_project_cloned_voice(
    project_id: str,
    consent_audio: UploadFile = File(...),
    display_name: str = Form("My Creator Voice"),
    language_code: str = Form("ta-IN"),
    db: Session = Depends(get_db),
):
    """Auto-extract 18s speaker voice sample from raw clips + register permanent Gemini 3.8 Flash TTS cloned voice."""
    project = db.get(Project, project_id)
    if not project:
        raise HTTPException(status_code=404, detail="Project not found")

    storage = StorageManager()
    loaded_tr = storage.load_artifact_json(db, project_id, "transcript")
    if not loaded_tr:
        raise HTTPException(status_code=400, detail="Transcribe your videos first so we can extract a clean voice sample.")
    tr_doc = TranscriptDocument.model_validate(loaded_tr[1])

    raw_videos = list(
        db.scalars(select(MediaAsset).where(MediaAsset.project_id == project_id, MediaAsset.role == "raw_video")).all()
    )
    asset_paths = {a.id: _resolve_video_source_path(a) for a in raw_videos}

    from app.services.voice_bridge_service import (
        extract_speaker_voice_sample,
        register_cloned_voice,
    )

    tmp_dir = storage.proxies_dir(project_id) / "voice_clone"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    sample_wav = tmp_dir / "speaker_sample_24k.wav"
    consent_raw = tmp_dir / f"consent_upload_{Path(consent_audio.filename or 'consent.webm').name}"

    try:
        consent_raw.write_bytes(await consent_audio.read())
        _, det_lang = extract_speaker_voice_sample(tr_doc, asset_paths, sample_wav)
        eff_lang = (language_code or "").strip() or det_lang
        profile = register_cloned_voice(
            display_name=display_name,
            source_sample_wav=sample_wav,
            consent_audio_path=consent_raw,
            language_code=eff_lang,
            source_project_id=project_id,
        )
        return {"profile": profile}
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    finally:
        consent_raw.unlink(missing_ok=True)


@router.post("/shorts-plan/{short_id}/voiceover-bridge/generate")
def generate_short_voiceover_bridge(
    project_id: str,
    short_id: str,
    body: GenerateVoiceoverBridgeRequest,
    db: Session = Depends(get_db),
):
    """Generate a 3s Tamil/multilingual intro voiceover via Gemini 3.8 Flash TTS (~₹0.07) & attach to Short."""
    project = db.get(Project, project_id)
    if not project:
        raise HTTPException(status_code=404, detail="Project not found")

    storage = StorageManager()
    loaded_plan = storage.load_artifact_json(db, project_id, "shorts_plan")
    if not loaded_plan:
        raise HTTPException(status_code=404, detail="No Multi-Short plan found")
    plan_rec, plan_data = loaded_plan
    plan = ShortsPlanDocument.model_validate(plan_data)

    target = next((s for s in plan.shorts if s.short_id == short_id), None)
    if not target:
        raise HTTPException(status_code=404, detail=f"Short '{short_id}' not found")

    script_spoken = (body.script_spoken or target.voiceover_bridge_script_spoken or target.opening_context_headline or target.title).strip()
    script_en = (body.script_en or target.voiceover_bridge_script_en or target.opening_context_headline or script_spoken).strip()
    if not script_spoken:
        raise HTTPException(status_code=400, detail="Enter a short 1-sentence intro script first.")

    from app.services.voice_bridge_service import resolve_bcp47_language, synthesize_voiceover_bridge

    det_lang = body.language_code or ""
    if not det_lang:
        loaded_tr = storage.load_artifact_json(db, project_id, "transcript")
        raw_l = loaded_tr[1]["clips"][0].get("language") if (loaded_tr and loaded_tr[1].get("clips")) else ""
        det_lang = resolve_bcp47_language(raw_l, text_hint=script_spoken)

    out_wav = storage.proxies_dir(project_id) / "voiceover_bridges" / f"{short_id}_tts_v{plan_rec.version + 1}.wav"
    try:
        res = synthesize_voiceover_bridge(
            script_text=script_spoken,
            output_wav=out_wav,
            language_code=det_lang,
            voice_profile_id=body.voice_profile_id,
            prebuilt_voice_name=body.prebuilt_voice_name,
            project_id=project_id,
        )
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    updated_shorts = [
        s.model_copy(
            update={
                "voiceover_bridge_script_spoken": script_spoken,
                "voiceover_bridge_script_en": script_en,
                "voiceover_bridge_audio_path": res["audio_path"],
                "voiceover_bridge_source": res["source"],
                "context_strategy": "voiceover_bridge_plus_banner",
            }
        )
        if s.short_id == short_id
        else s
        for s in plan.shorts
    ]
    new_plan = plan.model_copy(update={"shorts": updated_shorts})
    new_rec = storage.save_versioned_artifact(db, project_id, "shorts_plan", new_plan, parent_version=plan_rec.version)

    return {
        "shorts_plan_version": new_rec.version,
        "short_id": short_id,
        "audio_url": storage.to_media_url(out_wav),
        "duration_sec": res["duration_sec"],
        "source": res["source"],
        "voice_label": res["voice_label"],
        "model": res["model"],
        "language_code": res["language_code"],
    }


@router.post("/shorts-plan/{short_id}/voiceover-bridge/upload")
async def upload_short_voiceover_bridge(
    project_id: str,
    short_id: str,
    audio: UploadFile = File(...),
    script_spoken: str = Form(""),
    script_en: str = Form(""),
    db: Session = Depends(get_db),
):
    """Upload a 3-second browser-recorded mic intro, normalize to -14 LUFS WAV, and attach to Short."""
    project = db.get(Project, project_id)
    if not project:
        raise HTTPException(status_code=404, detail="Project not found")

    storage = StorageManager()
    loaded_plan = storage.load_artifact_json(db, project_id, "shorts_plan")
    if not loaded_plan:
        raise HTTPException(status_code=404, detail="No Multi-Short plan found")
    plan_rec, plan_data = loaded_plan
    plan = ShortsPlanDocument.model_validate(plan_data)

    target = next((s for s in plan.shorts if s.short_id == short_id), None)
    if not target:
        raise HTTPException(status_code=404, detail=f"Short '{short_id}' not found")

    from app.services.voice_bridge_service import normalize_uploaded_mic_bridge

    bridges_dir = storage.proxies_dir(project_id) / "voiceover_bridges"
    bridges_dir.mkdir(parents=True, exist_ok=True)
    raw_in = bridges_dir / f".raw_mic_{short_id}_{Path(audio.filename or 'mic.webm').name}"
    out_wav = bridges_dir / f"{short_id}_mic_v{plan_rec.version + 1}.wav"

    try:
        raw_in.write_bytes(await audio.read())
        _, dur_sec = normalize_uploaded_mic_bridge(raw_in, out_wav)
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=400, detail=f"Could not process recorded mic audio: {exc}") from exc
    finally:
        raw_in.unlink(missing_ok=True)

    eff_spoken = script_spoken.strip() or target.voiceover_bridge_script_spoken or target.opening_context_headline
    eff_en = script_en.strip() or target.voiceover_bridge_script_en or eff_spoken

    updated_shorts = [
        s.model_copy(
            update={
                "voiceover_bridge_script_spoken": eff_spoken,
                "voiceover_bridge_script_en": eff_en,
                "voiceover_bridge_audio_path": str(out_wav),
                "voiceover_bridge_source": "browser_mic",
                "context_strategy": "voiceover_bridge_plus_banner",
            }
        )
        if s.short_id == short_id
        else s
        for s in plan.shorts
    ]
    new_plan = plan.model_copy(update={"shorts": updated_shorts})
    new_rec = storage.save_versioned_artifact(db, project_id, "shorts_plan", new_plan, parent_version=plan_rec.version)

    return {
        "shorts_plan_version": new_rec.version,
        "short_id": short_id,
        "audio_url": storage.to_media_url(out_wav),
        "duration_sec": dur_sec,
        "source": "browser_mic",
    }


@router.delete("/shorts-plan/{short_id}/voiceover-bridge")
def delete_short_voiceover_bridge(project_id: str, short_id: str, db: Session = Depends(get_db)):
    """Remove an attached 3-second voiceover bridge from a Short."""
    storage = StorageManager()
    loaded_plan = storage.load_artifact_json(db, project_id, "shorts_plan")
    if not loaded_plan:
        raise HTTPException(status_code=404, detail="No Multi-Short plan found")
    plan_rec, plan_data = loaded_plan
    plan = ShortsPlanDocument.model_validate(plan_data)

    updated_shorts = [
        s.model_copy(
            update={
                "voiceover_bridge_audio_path": None,
                "voiceover_bridge_source": "none",
                "context_strategy": "context_banner_only" if s.opening_context_headline else "native_clear",
            }
        )
        if s.short_id == short_id
        else s
        for s in plan.shorts
    ]
    new_plan = plan.model_copy(update={"shorts": updated_shorts})
    new_rec = storage.save_versioned_artifact(db, project_id, "shorts_plan", new_plan, parent_version=plan_rec.version)
    return {"shorts_plan_version": new_rec.version, "short_id": short_id, "removed": True}
