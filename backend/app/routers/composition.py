"""Stage 4B Creative Director Composition generation, manual editing, rollback, and full rendering APIs."""

from __future__ import annotations

import gc
import json
import re
from pathlib import Path
from typing import Literal

from fastapi import APIRouter, Depends, HTTPException, status
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.cost_tracker import api_cost_context
from app.core.ffmpeg_utils import probe_media
from app.core.queue import ProgressCallback, task_queue
from app.core.storage import StorageManager
from app.db.database import SessionLocal, get_db
from app.db.models import ArtifactVersion, MediaAsset, Project
from app.schemas.composition import CompositionDocument
from app.schemas.media import JobOut, StudioOptions, parse_studio_options
from app.schemas.storyboard import StoryboardDocument
from app.schemas.transcript import TranscriptDocument
from app.schemas.visual_analysis import VisualAnalysisDocument
from app.services.broll_engine import resolve_broll_clip
from app.services.creative_director import generate_composition
from app.services.effect_registry import get_effect_registry
from app.services.render_engine import render_composition
from app.services.skill_evolution import get_active_preferences_prompt, record_skill_usage

router = APIRouter(prefix="/api/projects/{project_id}/composition", tags=["composition"])


class GenerateBRollRequest(BaseModel):
    prompt: str = Field(..., min_length=2, max_length=400)
    duration_sec: float = Field(default=3.0, ge=1.0, le=10.0)
    layout: str = Field(default="top_card", pattern="^(fullscreen|top_card)$")
    art_style: str = Field(default="photorealistic")


class GenerateCompositionRequest(BaseModel):
    enable_veo_broll: bool | None = None
    enable_story_breather_pauses: bool | None = None
    enable_split_screen_hook: bool | None = None
    enable_follow_cta: bool | None = None
    follow_handle: str | None = None
    enable_visual_qa: bool | None = None
    export_davinci_package: bool | None = None
    subtitle_style_override: Literal[
        "auto", "cinematic_dual_font", "cinematic_two_line", "cinematic_word_highlight"
    ] | None = None


def _resolve_effective_studio_options(project: Project, body: GenerateCompositionRequest | None) -> StudioOptions:
    """Resolve effective Tab 3 options: Tab 1 Project `studio_options` with optional per-call overrides."""
    base = parse_studio_options(project).model_dump()
    if body is not None:
        for k, v in body.model_dump(exclude_none=True).items():
            if k in base:
                base[k] = v
    return StudioOptions.model_validate(base)


def _infer_render_quality_tag(width: int | None, height: int | None) -> str:
    short_edge = min(int(width or 0), int(height or 0))
    if short_edge >= 2000:
        return "4k"
    if short_edge >= 1000:
        return "1080p"
    return "720p"


@router.post("/generate", response_model=JobOut, status_code=status.HTTP_202_ACCEPTED)
async def start_creative_director(
    project_id: str,
    body: GenerateCompositionRequest | None = None,
    db: Session = Depends(get_db),
):
    project = db.get(Project, project_id)
    if not project:
        raise HTTPException(status_code=404, detail="Project not found")

    storage = StorageManager()
    loaded_edl = storage.load_active_master_cut(db, project_id)
    if not loaded_edl:
        raise HTTPException(status_code=400, detail="Stitch A-roll before running Creative Director.")
    edl_rec, edl_data = loaded_edl
    meta = json.loads(edl_rec.metadata_json) if edl_rec.metadata_json else {}
    master_file = Path(meta.get("a_roll_path") or "")
    a_roll_path = storage.ensure_short_ai_proxy(
        project_id, meta.get("a_roll_proxy_path"), master_file, f"a_roll_v{edl_rec.version}"
    )
    if not a_roll_path.is_file():
        raise HTTPException(status_code=404, detail="A-roll video file not found.")
    # Resolve true high-res master dimensions (e.g. 1080x1920) so composition & AI B-roll render at Full HD!
    from app.schemas.edl import Resolution

    edl_res = edl_data.get("resolution") if isinstance(edl_data, dict) else None
    if master_file.is_file():
        try:
            mp = probe_media(master_file)
            target_res = Resolution(width=mp.width or 1080, height=mp.height or 1920)
        except Exception:  # noqa: BLE001
            target_res = Resolution.model_validate(edl_res) if edl_res else None
    else:
        target_res = Resolution.model_validate(edl_res) if edl_res else None

    loaded_sb = storage.load_artifact_for_master_cut(db, project_id, "storyboard", edl_rec.version)
    if not loaded_sb:
        raise HTTPException(status_code=400, detail="Generate a Storyboard in Stage 4 for this Short first.")
    sb_rec, sb_data = loaded_sb
    storyboard = StoryboardDocument.model_validate(sb_data)

    loaded_st = storage.load_artifact_json(db, project_id, "stitched_transcript", version=edl_rec.version)
    if not loaded_st:
        loaded_st = storage.load_artifact_json(db, project_id, "stitched_transcript")
    if not loaded_st:
        raise HTTPException(status_code=400, detail="Stitched transcript missing.")
    stitched_transcript = TranscriptDocument.model_validate(loaded_st[1])

    loaded_va = storage.load_artifact_for_master_cut(
        db, project_id, "visual_analysis", edl_rec.version, field_name="a_roll_version"
    )
    visual_analysis = VisualAnalysisDocument.model_validate(loaded_va[1]) if loaded_va else None
    loaded_pool = storage.load_artifact_json(db, project_id, "media_pool")
    media_pool_data = loaded_pool[1] if loaded_pool else None
    style_profile = getattr(project, "style_profile", "auto") or "auto"
    subtitles_enabled = bool(getattr(project, "subtitles_enabled", True))
    subtitle_mode = getattr(project, "subtitle_mode", "english_clause") or "english_clause"
    editing_intensity = getattr(project, "editing_intensity", "medium") or "medium"
    visual_style_mode = getattr(project, "visual_style_mode", "ai_all_combined") or "ai_all_combined"
    color_palette_id = getattr(project, "color_palette_id", "auto") or "auto"
    master_cut_ver = edl_rec.version
    sb_ver = sb_rec.version

    def _run_director(on_progress: ProgressCallback) -> dict:
        on_progress(
            0.2,
            f"Running Creative Director AI ({editing_intensity}, {visual_style_mode}) & generating B-roll...",
        )
        registry = get_effect_registry()
        learned_prefs = get_active_preferences_prompt(stage="style")
        with SessionLocal() as inner_db:
            prev = storage.load_artifact_json(inner_db, project_id, "composition")
            next_ver = (prev[0].version + 1) if prev else 1

        working_dir = (
            Path(project.workspace_dir).parent.parent
            if getattr(project, "workspace_dir", None) and Path(project.workspace_dir).parent.name == "_ai_studio_data"
            else None
        )
        broll_dir = Path(project.broll_folder_path) if getattr(project, "broll_folder_path", None) else None
        memes_dir = (
            Path(project.comedy_memes_folder_path) if getattr(project, "comedy_memes_folder_path", None) else None
        )
        faces_dir = Path(project.faces_folder_path) if getattr(project, "faces_folder_path", None) else None
        from app.core.cost_tracker import get_billing_settings

        allow_paid_ai = bool(
            getattr(project, "allow_paid_ai_broll", True) or get_billing_settings().allow_paid_ai_broll
        )
        brand_pid = getattr(project, "brand_profile_id", None)
        req_opts = _resolve_effective_studio_options(project, body)
        project_brief = {
            "company_name": str(getattr(project, "company_name", "") or "").strip(),
            "speaker_name": str(getattr(project, "speaker_name", "") or "").strip(),
            "business_vertical": str(getattr(project, "business_vertical", "") or "").strip(),
            "social_handle": str(getattr(project, "social_handle", "") or "").strip(),
            "key_terms": str(getattr(project, "key_terms", "") or "").strip(),
        }

        # Resolve active Short's Cold-Viewer Clarity metadata from shorts_plan (if available)
        cold_viewer_ctx_single: dict[str, Any] | None = None
        with SessionLocal() as inner_db:
            loaded_sp_s = storage.load_artifact_json(inner_db, project_id, "shorts_plan")
            if loaded_sp_s and getattr(project, "active_short_id", None):
                for _sh in (loaded_sp_s[1].get("shorts") or []):
                    if _sh.get("short_id") == project.active_short_id:
                        cold_viewer_ctx_single = _sh
                        break

        comp = generate_composition(
            project_id=project_id,
            master_cut_version=master_cut_ver,
            a_roll_path=a_roll_path,
            storyboard=storyboard,
            storyboard_version=sb_ver,
            stitched_transcript=stitched_transcript,
            registry=registry,
            visual_analysis=visual_analysis,
            target_resolution=target_res,
            style_profile=style_profile,
            media_pool=media_pool_data,
            project_raw_dir=storage.raw_dir(project_id),
            broll_cache_dir=storage.broll_cache_dir(project_id),
            composition_version=next_ver,
            subtitles_enabled=subtitles_enabled,
            subtitle_mode=subtitle_mode,
            editing_intensity=editing_intensity,
            visual_style_mode=visual_style_mode,
            learned_preferences_prompt=learned_prefs,
            working_folder=working_dir,
            broll_folder=broll_dir,
            comedy_memes_folder=memes_dir,
            faces_folder=faces_dir,
            allow_paid_ai_broll=allow_paid_ai,
            enable_veo_broll=bool(req_opts.enable_veo_broll),
            enable_story_breather_pauses=bool(req_opts.enable_story_breather_pauses),
            enable_split_screen_hook=bool(req_opts.enable_split_screen_hook),
            enable_follow_cta=bool(req_opts.enable_follow_cta),
            follow_handle=str(req_opts.follow_handle or ""),
            subtitle_style_override=str(req_opts.subtitle_style_override or "auto"),
            brand_profile_id=brand_pid,
            color_palette_id=color_palette_id,
            project_brief=project_brief,
            cold_viewer_context=cold_viewer_ctx_single,
        )
        record_skill_usage([ev.effect_id for ev in comp.events])
        from app.services.brand_profiles import record_rendered_video_effects

        record_rendered_video_effects(
            video_id=f"{project_id}_mc{master_cut_ver}_c{next_ver}",
            effect_ids=[ev.effect_id for ev in comp.events],
            brand_id=brand_pid,
        )
        # Pre-Render 2-Layer Visual QA & Auto-Repair Gate (Snap -> Inspect -> Fix BEFORE rendering!)
        qa_summary_dict = None
        if req_opts.enable_visual_qa:
            try:
                on_progress(0.74, "Running Pre-Render AI Visual QA & Auto-Fix on edit snapshots...")
                from app.services.visual_qa_gate import run_pre_render_visual_qa

                qa_src_video = master_file if master_file.is_file() else a_roll_path
                comp, qa_rep = run_pre_render_visual_qa(
                    a_roll_path=qa_src_video,
                    composition=comp,
                    registry=registry,
                    output_dir=storage.proxies_dir(project_id) / "visual_qa",
                    visual_analysis=visual_analysis,
                    stitched_transcript=stitched_transcript,
                    subtitles_enabled=subtitles_enabled,
                    subtitle_mode=subtitle_mode,
                    max_rounds=5,
                    max_replacement_attempts=4,
                    use_ai_critic=True,
                    working_folder=working_dir,
                )
                qa_rep = qa_rep.model_copy(
                    update={
                        "before_sheet_url": (
                            storage.to_media_url(Path(qa_rep.before_sheet_path)) if qa_rep.before_sheet_path else None
                        ),
                        "after_sheet_url": (
                            storage.to_media_url(Path(qa_rep.after_sheet_path)) if qa_rep.after_sheet_path else None
                        ),
                    }
                )
                with SessionLocal() as inner_db:
                    storage.save_versioned_artifact(inner_db, project_id, "pre_render_visual_qa", qa_rep)
                qa_summary_dict = {
                    "score": qa_rep.overall_score,
                    "passed": qa_rep.passed_count,
                    "fixed": qa_rep.fixed_count,
                    "dropped": qa_rep.dropped_count,
                }
            except Exception:  # noqa: BLE001
                qa_summary_dict = None

        on_progress(0.88, "Saving immutable validated composition...")
        with SessionLocal() as inner_db:
            prev_short = storage.load_artifact_for_master_cut(inner_db, project_id, "composition", master_cut_ver)
            parent_v = prev_short[0].version if prev_short else None
            art = storage.save_versioned_artifact(
                inner_db,
                project_id,
                "composition",
                comp.model_copy(update={"parent_version": parent_v}),
                parent_version=parent_v,
            )
            proj = inner_db.get(Project, project_id)
            if proj:
                proj.current_stage = max(proj.current_stage, 5)
                proj.status = "composed"
                inner_db.commit()
            ver = art.version
        return {"composition_version": ver, "event_count": len(comp.events), "visual_qa": qa_summary_dict}

    job = task_queue.submit(project_id=project_id, job_type="creative_director", runner=_run_director)
    return JobOut.model_validate(job)


class RunSelectedShortsRequest(GenerateCompositionRequest):
    selected_short_ids: list[str] | None = None
    max_ai_check_mb: float = Field(default=18.0, ge=5.0, le=19.0)


@router.post("/run-selected", response_model=JobOut, status_code=status.HTTP_202_ACCEPTED)
async def compose_and_render_selected_shorts(
    project_id: str,
    render_final: bool = True,
    body: RunSelectedShortsRequest | None = None,
    db: Session = Depends(get_db),
):
    """Run Creative Director + researched AI B-roll + Final HD Render across ONLY the selected stitched Shorts!"""
    project = db.get(Project, project_id)
    if not project:
        raise HTTPException(status_code=404, detail="Project not found")

    req_batch = body or RunSelectedShortsRequest()
    eff_opts = _resolve_effective_studio_options(project, body)
    explicit_ids = req_batch.selected_short_ids if req_batch.selected_short_ids is not None else None
    enable_story_pauses = bool(eff_opts.enable_story_breather_pauses)
    if explicit_ids is not None:
        project.selected_short_ids_json = json.dumps([str(x) for x in explicit_ids if x])
        db.commit()

    storage = StorageManager()
    targets = storage.resolve_selected_stitched_shorts(db, project_id, selected_short_ids=explicit_ids)
    if not targets:
        raise HTTPException(
            status_code=400,
            detail="No selected stitched Shorts found. Check at least one stitched Short first.",
        )

    loaded_pool = storage.load_artifact_json(db, project_id, "media_pool")
    media_pool_data = loaded_pool[1] if loaded_pool else None
    style_profile = getattr(project, "style_profile", "auto") or "auto"
    subtitles_enabled = bool(getattr(project, "subtitles_enabled", True))
    subtitle_mode = getattr(project, "subtitle_mode", "english_clause") or "english_clause"
    editing_intensity = getattr(project, "editing_intensity", "medium") or "medium"
    visual_style_mode = getattr(project, "visual_style_mode", "ai_all_combined") or "ai_all_combined"
    color_palette_id = getattr(project, "color_palette_id", "auto") or "auto"

    def _run_batch_compose_render(on_progress: ProgressCallback) -> dict:
        _pool_holder: list[Any] = []
        try:
            return _run_batch_compose_render_inner(on_progress, _pool_holder)
        finally:
            for _p in _pool_holder:
                _p.shutdown(wait=True, cancel_futures=True)

    def _run_batch_compose_render_inner(on_progress: ProgressCallback, _pool_holder: list[Any]) -> dict:
        from concurrent.futures import Future, ThreadPoolExecutor, wait
        import threading

        from app.core.hardware_profile import get_hardware_profile
        from app.core.queue import JobCancelledError, check_not_cancelled
        from app.schemas.edl import Resolution
        from app.services.storyboard_agent import generate_storyboard
        from app.services.visual_analysis import analyze_video_visuals

        registry = get_effect_registry()
        learned_prefs = get_active_preferences_prompt(stage="style")
        total = len(targets)
        completed_shorts: list[dict] = []
        failed_shorts: list[dict] = []
        round_palette_counts: dict[str, int] = {}
        round_skill_counts: dict[str, int] = {}
        round_broll_usage: dict[str, int] = {}

        hw = get_hardware_profile()
        render_workers = max(1, int(getattr(hw, "batch_render_workers", 1))) if (render_final and total > 1) else 1
        results_lock = threading.Lock()
        prog_lock = threading.Lock()
        highest_p = [0.0]

        def _safe_progress(pct: float, msg: str) -> None:
            with prog_lock:
                eff_p = max(highest_p[0], min(0.99, float(pct)))
                highest_p[0] = eff_p
            on_progress(round(eff_p, 3), msg)

        render_pool = (
            ThreadPoolExecutor(max_workers=render_workers, thread_name_prefix="gpu-batch-render")
            if render_workers > 1
            else None
        )
        if render_pool is not None:
            _pool_holder.append(render_pool)
        pending_renders: list[Future] = []

        def _drain_one_render_if_busy() -> None:
            while len(pending_renders) >= render_workers * 2:
                done_set, _ = wait(pending_renders, return_when="FIRST_COMPLETED")
                for fut in done_set:
                    pending_renders.remove(fut)
                    fut.result()  # propagate JobCancelledError cleanly

        for idx, item in enumerate(targets):
            check_not_cancelled()
            mc_ver = int(item["master_cut_version"])
            meta = item["edl_meta"]
            edl_data = item["edl_data"]
            master_file = Path(meta.get("a_roll_path") or "")
            proxy_or_full = storage.ensure_short_ai_proxy(
                project_id, meta.get("a_roll_proxy_path"), master_file, f"a_roll_v{mc_ver}"
            )
            if not proxy_or_full.is_file() or not master_file.is_file():
                continue

            base_p = idx / float(total)
            span_p = 1.0 / float(total)
            title = item["title"]

            # Smart Resume: if this Short already rendered a valid `final_v*.mp4`, skip re-rendering it!
            if render_final:
                with SessionLocal() as inner_db:
                    existing_comp = storage.load_artifact_for_master_cut(inner_db, project_id, "composition", mc_ver)
                if existing_comp is not None:
                    ex_rec, ex_comp_data = existing_comp
                    ex_meta = json.loads(ex_rec.metadata_json) if ex_rec.metadata_json else {}
                    ex_out = Path(str(ex_meta.get("output_path") or ""))
                    if not ex_out.is_file():
                        ex_out = storage.renders_dir(project_id) / f"final_v{ex_rec.version}.mp4"
                    if ex_out.is_file() and ex_out.stat().st_size > 10_240:
                        on_progress(
                            round(min(0.99, base_p + span_p * 0.95), 3),
                            f"[{idx + 1}/{total}] Resumed already-rendered Short: {title}",
                        )
                        completed_shorts.append(
                            {
                                "short_id": item["short_id"],
                                "composition_version": ex_rec.version,
                                "resumed": True,
                            }
                        )
                        continue

            try:
                mp = probe_media(master_file)
                target_res = Resolution(width=mp.width or 1080, height=mp.height or 1920)
            except Exception:  # noqa: BLE001
                edl_res = edl_data.get("resolution") if isinstance(edl_data, dict) else None
                target_res = Resolution.model_validate(edl_res) if edl_res else Resolution(width=1080, height=1920)

            with SessionLocal() as inner_db:
                loaded_st = storage.load_artifact_json(inner_db, project_id, "stitched_transcript", version=mc_ver)
                if not loaded_st:
                    continue
                st_doc = TranscriptDocument.model_validate(loaded_st[1])
                loaded_va = storage.load_artifact_for_master_cut(
                    inner_db, project_id, "visual_analysis", mc_ver, field_name="a_roll_version"
                )
                va = VisualAnalysisDocument.model_validate(loaded_va[1]) if loaded_va else None
                va_ver = loaded_va[0].version if loaded_va else None
                loaded_sb = storage.load_artifact_for_master_cut(inner_db, project_id, "storyboard", mc_ver)

            if va is None:
                on_progress(round(base_p + 0.08 * span_p, 3), f"[{idx + 1}/{total}] Vision tracking: {title}...")
                va = analyze_video_visuals(proxy_or_full, project_id=project_id, a_roll_version=mc_ver)
                with SessionLocal() as inner_db:
                    va_rec = storage.save_versioned_artifact(inner_db, project_id, "visual_analysis", va)
                    va_ver = va_rec.version

            if loaded_sb is None:
                on_progress(round(base_p + 0.22 * span_p, 3), f"[{idx + 1}/{total}] Storyboarding: {title}...")
                kf_dir = storage.project_dir(project_id) / "proxies" / f"storyboard_kf_v{mc_ver}"
                sb_doc = generate_storyboard(
                    project_id=project_id,
                    master_cut_version=mc_ver,
                    a_roll_path=proxy_or_full,
                    stitched_transcript=st_doc,
                    registry=registry,
                    visual_analysis=va,
                    visual_analysis_version=va_ver,
                    keyframes_dir=kf_dir,
                    style_profile=style_profile,
                    media_pool=media_pool_data,
                    subtitles_enabled=subtitles_enabled,
                    subtitle_mode=subtitle_mode,
                    editing_intensity=editing_intensity,
                    visual_style_mode=visual_style_mode,
                    learned_preferences_prompt=learned_prefs,
                )
                with SessionLocal() as inner_db:
                    sb_rec = storage.save_versioned_artifact(inner_db, project_id, "storyboard", sb_doc)
                    sb_ver = sb_rec.version
            else:
                sb_ver = loaded_sb[0].version
                sb_doc = StoryboardDocument.model_validate(loaded_sb[1])

            on_progress(
                round(base_p + 0.42 * span_p, 3),
                f"[{idx + 1}/{total}] Creative Director & AI B-Roll: {title}...",
            )
            with SessionLocal() as inner_db:
                prev_any = storage.load_artifact_json(inner_db, project_id, "composition")
                next_comp_ver = (prev_any[0].version + 1) if prev_any else 1
                prev_short = storage.load_artifact_for_master_cut(inner_db, project_id, "composition", mc_ver)
                parent_v = prev_short[0].version if prev_short else None

            working_dir_b = (
                Path(project.workspace_dir).parent.parent
                if getattr(project, "workspace_dir", None)
                and Path(project.workspace_dir).parent.name == "_ai_studio_data"
                else None
            )
            broll_dir_b = Path(project.broll_folder_path) if getattr(project, "broll_folder_path", None) else None
            memes_dir_b = (
                Path(project.comedy_memes_folder_path) if getattr(project, "comedy_memes_folder_path", None) else None
            )
            faces_dir_b = Path(project.faces_folder_path) if getattr(project, "faces_folder_path", None) else None
            project_brief_b = {
                "company_name": str(getattr(project, "company_name", "") or "").strip(),
                "speaker_name": str(getattr(project, "speaker_name", "") or "").strip(),
                "business_vertical": str(getattr(project, "business_vertical", "") or "").strip(),
                "social_handle": str(getattr(project, "social_handle", "") or "").strip(),
                "key_terms": str(getattr(project, "key_terms", "") or "").strip(),
            }
            allow_paid_ai_b = bool(getattr(project, "allow_paid_ai_broll", False))
            brand_pid_b = getattr(project, "brand_profile_id", None)

            # Resolve this Short's Cold-Viewer Clarity metadata from shorts_plan
            cold_viewer_ctx_b: dict[str, Any] | None = None
            with SessionLocal() as inner_db:
                loaded_sp_b = storage.load_artifact_json(inner_db, project_id, "shorts_plan")
                if loaded_sp_b:
                    for _sh in (loaded_sp_b[1].get("shorts") or []):
                        if _sh.get("short_id") == item.get("short_id"):
                            cold_viewer_ctx_b = _sh
                            break

            comp = generate_composition(
                project_id=project_id,
                master_cut_version=mc_ver,
                a_roll_path=proxy_or_full,
                storyboard=sb_doc,
                storyboard_version=sb_ver,
                stitched_transcript=st_doc,
                registry=registry,
                visual_analysis=va,
                target_resolution=target_res,
                style_profile=style_profile,
                media_pool=media_pool_data,
                project_raw_dir=storage.raw_dir(project_id),
                broll_cache_dir=storage.broll_cache_dir(project_id),
                composition_version=next_comp_ver,
                subtitles_enabled=subtitles_enabled,
                subtitle_mode=subtitle_mode,
                editing_intensity=editing_intensity,
                visual_style_mode=visual_style_mode,
                learned_preferences_prompt=learned_prefs,
                working_folder=working_dir_b,
                broll_folder=broll_dir_b,
                comedy_memes_folder=memes_dir_b,
                faces_folder=faces_dir_b,
                allow_paid_ai_broll=allow_paid_ai_b,
                enable_veo_broll=bool(eff_opts.enable_veo_broll),
                enable_story_breather_pauses=enable_story_pauses,
                enable_split_screen_hook=bool(eff_opts.enable_split_screen_hook),
                enable_follow_cta=bool(eff_opts.enable_follow_cta),
                follow_handle=str(eff_opts.follow_handle or ""),
                subtitle_style_override=str(eff_opts.subtitle_style_override or "auto"),
                video_title=title,
                brand_profile_id=brand_pid_b,
                color_palette_id=color_palette_id,
                round_palette_counts=round_palette_counts,
                round_skill_counts=round_skill_counts,
                round_broll_usage=round_broll_usage,
                project_brief=project_brief_b,
                cold_viewer_context=cold_viewer_ctx_b,
            )
            record_skill_usage([ev.effect_id for ev in comp.events])
            from app.services.brand_profiles import record_rendered_video_effects

            record_rendered_video_effects(
                video_id=f"{project_id}_mc{mc_ver}_c{next_comp_ver}",
                effect_ids=[ev.effect_id for ev in comp.events],
                brand_id=brand_pid_b,
            )
            if eff_opts.enable_visual_qa:
                try:
                    on_progress(
                        round(base_p + 0.50 * span_p, 3),
                        f"[{idx + 1}/{total}] Pre-Render Visual QA & Auto-Fix: {title}...",
                    )
                    from app.services.visual_qa_gate import run_pre_render_visual_qa

                    comp, qa_rep_b = run_pre_render_visual_qa(
                        a_roll_path=master_file,
                        composition=comp,
                        registry=registry,
                        output_dir=storage.proxies_dir(project_id) / "visual_qa",
                        visual_analysis=va,
                        stitched_transcript=st_doc,
                        subtitles_enabled=subtitles_enabled,
                        subtitle_mode=subtitle_mode,
                        max_rounds=5,
                        max_replacement_attempts=4,
                        use_ai_critic=True,
                        video_title=title,
                        working_folder=working_dir_b,
                    )
                    qa_rep_b = qa_rep_b.model_copy(
                        update={
                            "before_sheet_url": (
                                storage.to_media_url(Path(qa_rep_b.before_sheet_path))
                                if qa_rep_b.before_sheet_path
                                else None
                            ),
                            "after_sheet_url": (
                                storage.to_media_url(Path(qa_rep_b.after_sheet_path))
                                if qa_rep_b.after_sheet_path
                                else None
                            ),
                        }
                    )
                    with SessionLocal() as inner_db:
                        storage.save_versioned_artifact(inner_db, project_id, "pre_render_visual_qa", qa_rep_b)
                except Exception:  # noqa: BLE001
                    pass
            with SessionLocal() as inner_db:
                comp_rec = storage.save_versioned_artifact(
                    inner_db,
                    project_id,
                    "composition",
                    comp.model_copy(update={"parent_version": parent_v}),
                    parent_version=parent_v,
                )
                comp_rec_id = comp_rec.id
                comp_ver = comp_rec.version

            if render_final:
                def _render_and_deliver_short(
                    *,
                    _idx: int = idx,
                    _item: dict = item,
                    _title: str = title,
                    _base_p: float = base_p,
                    _span_p: float = span_p,
                    _master_file: Path = master_file,
                    _comp: CompositionDocument = comp,
                    _comp_ver: int = comp_ver,
                    _comp_rec_id: str = comp_rec_id,
                    _va: VisualAnalysisDocument | None = va,
                    _st_doc: TranscriptDocument = st_doc,
                    _target_res: Resolution = target_res,
                    _edl_data: Any = edl_data,
                    _broll_dir_b: Path | None = broll_dir_b,
                ) -> None:
                    def _sub_prog(p: float, m: str) -> None:
                        _safe_progress(
                            _base_p + _span_p * (0.58 + 0.32 * p),
                            f"[{_idx + 1}/{total}] {_title}: {m}",
                        )

                    out_mp4 = storage.renders_dir(project_id) / f"final_v{_comp_ver}.mp4"
                    proxy_mp4 = storage.proxies_dir(project_id) / f"final_v{_comp_ver}_proxy.mp4"
                    try:
                        stats = render_composition(
                            _master_file,
                            _comp,
                            out_mp4,
                            registry=registry,
                            visual_analysis=_va,
                            stitched_transcript=_st_doc,
                            proxy_path=proxy_mp4,
                            apply_placement_solver=False,
                            subtitles_enabled=subtitles_enabled,
                            subtitle_mode=subtitle_mode,
                            on_progress=_sub_prog,
                        )
                    except JobCancelledError:
                        raise
                    except Exception as render_exc:  # noqa: BLE001
                        # Never let one Short's render/cleanup error crash the entire batch!
                        with results_lock:
                            failed_shorts.append(
                                {"short_id": _item["short_id"], "title": _title, "error": str(render_exc)[:240]}
                            )
                        gc.collect()
                        return

                    # Export full master -> Final_Edited_Videos/ + <20MB copy -> AI_Check_Under_20MB/
                    try:
                        from app.services.export_delivery import (
                            deliver_rendered_video_to_working_folders,
                            resolve_project_delivery_folders,
                        )

                        _safe_progress(
                            _base_p + _span_p * 0.92,
                            f"[{_idx + 1}/{total}] Exporting Master & <20MB AI Check copy: {_title}...",
                        )
                        with SessionLocal() as inner_db:
                            proj_del = inner_db.get(Project, project_id)
                            assets_del = list(
                                inner_db.scalars(select(MediaAsset).where(MediaAsset.project_id == project_id)).all()
                            )
                        if proj_del is not None:
                            del_dirs = resolve_project_delivery_folders(proj_del, assets_del, storage)
                            del_info = deliver_rendered_video_to_working_folders(
                                out_mp4,
                                title=_title,
                                index=_idx + 1,
                                working_dir=del_dirs["working_dir"],
                                stitched_transcript=_st_doc,
                                subtitles_enabled=subtitles_enabled,
                                subtitle_mode=subtitle_mode,
                                max_ai_check_mb=float(req_batch.max_ai_check_mb),
                            )
                            stats.update(del_info)
                            rendered_q = _infer_render_quality_tag(_target_res.width, _target_res.height)
                            stats["render_quality"] = rendered_q
                            stats["target_hq_quality"] = eff_opts.master_quality
                            stats["awaiting_hq_upgrade"] = bool(
                                rendered_q == "720p" and eff_opts.master_quality in ("1080p", "4k")
                            )
                            if eff_opts.export_davinci_package:
                                try:
                                    from app.schemas.edl import MasterCutEDL
                                    from app.services.davinci_exporter import export_davinci_resolve_package

                                    edl_obj = (
                                        MasterCutEDL.model_validate(_edl_data) if isinstance(_edl_data, dict) else None
                                    )
                                    asset_map = {
                                        a.id: Path(a.original_path)
                                        for a in assets_del
                                        if a.original_path and Path(a.original_path).is_file()
                                    }
                                    pkg_dir = (
                                        del_dirs["davinci_exports_dir"]
                                        / f"{Path(del_info['final_path']).stem}_DaVinci_Resolve"
                                    )
                                    dv = export_davinci_resolve_package(
                                        package_dir=pkg_dir,
                                        project_name=_title,
                                        edl=edl_obj,
                                        composition=_comp,
                                        asset_paths=asset_map,
                                        a_roll_path=_master_file,
                                        stitched_transcript=_st_doc,
                                        visual_analysis=_va,
                                        registry=registry,
                                        subtitles_enabled=subtitles_enabled,
                                        subtitle_mode=subtitle_mode,
                                        broll_folder=_broll_dir_b,
                                        working_folder=del_dirs["working_dir"],
                                        render_alpha_overlays=True,
                                    )
                                    stats["davinci_package_dir"] = str(dv.get("package_dir") or "")
                                    stats["davinci_fcpxml_path"] = str(dv.get("fcpxml_path") or "")
                                except Exception:  # noqa: BLE001
                                    pass
                    except Exception:  # noqa: BLE001
                        pass

                    with results_lock:
                        done_n = len(completed_shorts) + 1
                        completed_shorts.append({"short_id": _item["short_id"], "composition_version": _comp_ver})
                    with SessionLocal() as inner_db:
                        rec = inner_db.get(ArtifactVersion, _comp_rec_id)
                        if rec:
                            rec.metadata_json = json.dumps(stats)
                        proj = inner_db.get(Project, project_id)
                        if proj:
                            proj.current_stage = max(proj.current_stage, 6)
                            proj.status = f"rendered_batch_{done_n}"
                            inner_db.commit()
                    gc.collect()

                if render_pool is not None:
                    _drain_one_render_if_busy()
                    pending_renders.append(render_pool.submit(_render_and_deliver_short))
                else:
                    _render_and_deliver_short()
            else:
                with results_lock:
                    completed_shorts.append({"short_id": item["short_id"], "composition_version": comp_ver})
                gc.collect()

        # Wait for all parallel GPU render workers to finish cleanly
        for fut in pending_renders:
            fut.result()

        if failed_shorts and not completed_shorts:
            raise RuntimeError(f"All {len(failed_shorts)} Short(s) failed to render: {failed_shorts[0]['error']}")
        done_msg = f"Finished building & rendering {len(completed_shorts)}/{total} selected Short(s)!"
        if failed_shorts:
            done_msg += f" ({len(failed_shorts)} skipped due to render error)"
        on_progress(0.99, done_msg)
        return {
            "completed_count": len(completed_shorts),
            "failed_count": len(failed_shorts),
            "shorts": completed_shorts,
            "failed_shorts": failed_shorts,
        }

    job = task_queue.submit(project_id=project_id, job_type="compose_render_batch", runner=_run_batch_compose_render)
    return JobOut.model_validate(job)


@router.get("")
def get_composition(project_id: str, version: int | None = None, db: Session = Depends(get_db)):
    storage = StorageManager()
    active_edl = storage.load_active_master_cut(db, project_id)
    if version is not None:
        loaded = storage.load_artifact_json(db, project_id, "composition", version=version)
    elif active_edl:
        loaded = storage.load_artifact_for_master_cut(db, project_id, "composition", active_edl[0].version)
    else:
        loaded = storage.load_artifact_json(db, project_id, "composition")
    if not loaded:
        raise HTTPException(status_code=404, detail="No composition generated yet")
    rec, data = loaded
    meta = json.loads(rec.metadata_json) if rec.metadata_json else {}

    target_mc_ver = int(data.get("master_cut_version") or (active_edl[0].version if active_edl else 0))
    if target_mc_ver > 0:
        scoped = storage.list_artifacts_for_master_cut(db, project_id, "composition", target_mc_ver)
        versions = [r.version for r, _ in scoped]
    else:
        versions = list(
            db.scalars(
                select(ArtifactVersion.version)
                .where(ArtifactVersion.project_id == project_id, ArtifactVersion.artifact_type == "composition")
                .order_by(ArtifactVersion.version.desc())
            ).all()
        )

    return {
        "version": rec.version,
        "artifact_id": rec.id,
        "available_versions": list(versions),
        "composition": CompositionDocument.model_validate(data),
        "rendered_url": storage.to_media_url(meta.get("output_path")),
        "rendered_proxy_url": storage.to_media_url(meta.get("proxy_path")),
    }


@router.put("")
def save_edited_composition(project_id: str, body: CompositionDocument, db: Session = Depends(get_db)):
    project = db.get(Project, project_id)
    if not project:
        raise HTTPException(status_code=404, detail="Project not found")

    registry = get_effect_registry()
    errors = registry.validate_composition(body)
    if errors:
        raise HTTPException(status_code=422, detail="; ".join(errors))

    storage = StorageManager()
    active_edl = storage.load_active_master_cut(db, project_id)
    mc_ver = active_edl[0].version if active_edl else body.master_cut_version
    prev_short = storage.load_artifact_for_master_cut(db, project_id, "composition", mc_ver)
    parent_v = prev_short[0].version if prev_short else None
    prev_any = storage.load_artifact_json(db, project_id, "composition")
    next_v = (prev_any[0].version + 1) if prev_any else 1

    clean = body.model_copy(
        update={
            "project_id": project_id,
            "master_cut_version": mc_ver,
            "composition_version": next_v,
            "parent_version": parent_v,
        }
    )
    rec = storage.save_versioned_artifact(db, project_id, "composition", clean, parent_version=parent_v)
    return {"version": rec.version, "artifact_id": rec.id, "composition": clean}


@router.post("/render", response_model=JobOut, status_code=status.HTTP_202_ACCEPTED)
async def render_latest_composition(
    project_id: str,
    version: int | None = None,
    db: Session = Depends(get_db),
):
    project = db.get(Project, project_id)
    if not project:
        raise HTTPException(status_code=404, detail="Project not found")

    storage = StorageManager()
    if version is not None:
        loaded_comp = storage.load_artifact_json(db, project_id, "composition", version=version)
    else:
        active_edl = storage.load_active_master_cut(db, project_id)
        loaded_comp = (
            storage.load_artifact_for_master_cut(db, project_id, "composition", active_edl[0].version)
            if active_edl
            else storage.load_artifact_json(db, project_id, "composition")
        )
    if not loaded_comp:
        raise HTTPException(status_code=400, detail="Generate a composition before rendering.")
    comp_rec, comp_data = loaded_comp
    comp = CompositionDocument.model_validate(comp_data)
    comp_rec_id = comp_rec.id
    comp_ver = comp_rec.version

    loaded_edl = storage.load_artifact_json(db, project_id, "master_cut", version=comp.master_cut_version)
    if not loaded_edl:
        loaded_edl = storage.load_active_master_cut(db, project_id)
    if not loaded_edl:
        raise HTTPException(status_code=400, detail="Master cut A-roll not found.")
    edl_meta = json.loads(loaded_edl[0].metadata_json) if loaded_edl[0].metadata_json else {}
    a_roll_path = Path(edl_meta.get("a_roll_path") or "")
    if not a_roll_path.is_file():
        raise HTTPException(status_code=404, detail="High-res A-roll video file not found.")

    loaded_st = storage.load_artifact_json(db, project_id, "stitched_transcript", version=comp.master_cut_version)
    if not loaded_st:
        loaded_st = storage.load_artifact_json(db, project_id, "stitched_transcript")
    stitched_transcript = TranscriptDocument.model_validate(loaded_st[1]) if loaded_st else None
    loaded_va = storage.load_artifact_for_master_cut(
        db, project_id, "visual_analysis", comp.master_cut_version, field_name="a_roll_version"
    )
    visual_analysis = VisualAnalysisDocument.model_validate(loaded_va[1]) if loaded_va else None

    subtitles_enabled = bool(getattr(project, "subtitles_enabled", True))
    subtitle_mode = getattr(project, "subtitle_mode", "english_clause") or "english_clause"
    render_brand_pid = getattr(project, "brand_profile_id", None)

    def _run_render(on_progress: ProgressCallback) -> dict:
        registry = get_effect_registry()
        record_skill_usage([ev.effect_id for ev in comp.events])
        from app.services.brand_profiles import record_rendered_video_effects

        record_rendered_video_effects(
            video_id=f"{project_id}_mc{comp.master_cut_version}_c{comp_ver}",
            effect_ids=[ev.effect_id for ev in comp.events],
            brand_id=render_brand_pid,
        )
        out_mp4 = storage.renders_dir(project_id) / f"final_v{comp_ver}.mp4"
        proxy_mp4 = storage.proxies_dir(project_id) / f"final_v{comp_ver}_proxy.mp4"
        stats = render_composition(
            a_roll_path,
            comp,
            out_mp4,
            registry=registry,
            visual_analysis=visual_analysis,
            stitched_transcript=stitched_transcript,
            proxy_path=proxy_mp4,
            apply_placement_solver=False,
            subtitles_enabled=subtitles_enabled,
            subtitle_mode=subtitle_mode,
            on_progress=lambda p, m: on_progress(round(p * 0.88, 3), m),
        )
        # Always export cleanly to Final_Edited_Videos/ AND <20MB copy to AI_Check_Under_20MB/!
        try:
            from app.services.export_delivery import (
                deliver_rendered_video_to_working_folders,
                resolve_project_delivery_folders,
            )

            on_progress(0.92, "Exporting Final Master & <20MB AI Check copy to Working Folder...")
            with SessionLocal() as inner_db:
                proj_del = inner_db.get(Project, project_id)
                assets_del = list(
                    inner_db.scalars(select(MediaAsset).where(MediaAsset.project_id == project_id)).all()
                )
            if proj_del is not None:
                short_title = str(edl_meta.get("short_title") or proj_del.name or f"Video_v{comp_ver}")
                del_dirs = resolve_project_delivery_folders(proj_del, assets_del, storage)
                del_info = deliver_rendered_video_to_working_folders(
                    out_mp4,
                    title=short_title,
                    index=max(1, int(comp.master_cut_version or 1)),
                    working_dir=del_dirs["working_dir"],
                    stitched_transcript=stitched_transcript,
                    subtitles_enabled=subtitles_enabled,
                    subtitle_mode=subtitle_mode,
                    max_ai_check_mb=18.0,
                )
                stats.update(del_info)
                proj_opts = parse_studio_options(proj_del)
                out_probe = probe_media(out_mp4)
                rendered_q = _infer_render_quality_tag(out_probe.width, out_probe.height)
                stats["render_quality"] = rendered_q
                stats["target_hq_quality"] = proj_opts.master_quality
                stats["awaiting_hq_upgrade"] = bool(
                    rendered_q == "720p" and proj_opts.master_quality in ("1080p", "4k")
                )
                if proj_opts.export_davinci_package:
                    try:
                        from app.schemas.edl import MasterCutEDL
                        from app.services.davinci_exporter import export_davinci_resolve_package

                        edl_obj = None
                        with SessionLocal() as inner_db:
                            mc_loaded = storage.load_artifact_json(
                                inner_db, project_id, "master_cut", version=comp.master_cut_version
                            )
                            if mc_loaded and isinstance(mc_loaded[1], dict):
                                edl_obj = MasterCutEDL.model_validate(mc_loaded[1])
                        asset_map = {
                            a.id: Path(a.original_path)
                            for a in assets_del
                            if a.original_path and Path(a.original_path).is_file()
                        }
                        pkg_dir = (
                            del_dirs["davinci_exports_dir"]
                            / f"{Path(del_info['final_path']).stem}_DaVinci_Resolve"
                        )
                        broll_dir_s = (
                            Path(proj_del.broll_folder_path)
                            if getattr(proj_del, "broll_folder_path", None)
                            else None
                        )
                        dv = export_davinci_resolve_package(
                            package_dir=pkg_dir,
                            project_name=short_title,
                            edl=edl_obj,
                            composition=comp,
                            asset_paths=asset_map,
                            a_roll_path=a_roll_path,
                            stitched_transcript=stitched_transcript,
                            visual_analysis=visual_analysis,
                            registry=registry,
                            subtitles_enabled=subtitles_enabled,
                            subtitle_mode=subtitle_mode,
                            broll_folder=broll_dir_s,
                            working_folder=del_dirs["working_dir"],
                            render_alpha_overlays=True,
                        )
                        stats["davinci_package_dir"] = str(dv.get("package_dir") or "")
                        stats["davinci_fcpxml_path"] = str(dv.get("fcpxml_path") or "")
                    except Exception:  # noqa: BLE001
                        pass
        except Exception:  # noqa: BLE001
            pass

        with SessionLocal() as inner_db:
            rec = inner_db.get(ArtifactVersion, comp_rec_id)
            if rec:
                rec.metadata_json = json.dumps(stats)
            proj = inner_db.get(Project, project_id)
            if proj:
                proj.current_stage = max(proj.current_stage, 6)
                proj.status = f"rendered_v{comp_ver}"
                inner_db.commit()
        on_progress(1.0, "Final render & <20MB Working-Folder export complete!")
        return {
            "composition_version": comp_ver,
            "rendered_url": storage.to_media_url(out_mp4),
            "rendered_proxy_url": storage.to_media_url(proxy_mp4),
            **stats,
        }

    job = task_queue.submit(project_id=project_id, job_type="render_composition", runner=_run_render)
    return JobOut.model_validate(job)


class RenderHQStepByStepRequest(BaseModel):
    selected_short_ids: list[str] | None = None
    master_quality: Literal["1080p", "4k"] = "1080p"


@router.post("/render-hq", response_model=JobOut, status_code=status.HTTP_202_ACCEPTED)
async def render_approved_hq_step_by_step(
    project_id: str,
    body: RenderHQStepByStepRequest,
    db: Session = Depends(get_db),
):
    """Upgrade approved 720p draft Shorts in Step-by-Step mode to full 1080p or 4K HQ Masters."""
    project = db.get(Project, project_id)
    if not project:
        raise HTTPException(status_code=404, detail="Project not found")

    storage = StorageManager()
    opts = parse_studio_options(project)
    subtitles_enabled = bool(getattr(project, "subtitles_enabled", True))
    subtitle_mode = getattr(project, "subtitle_mode", "english_clause") or "english_clause"
    audio_preset = getattr(project, "audio_enhance_preset", "stage_mic_hall") or "stage_mic_hall"

    # Find all rendered Shorts (filtered to selected_short_ids if specified)
    mc_rows = db.scalars(
        select(ArtifactVersion)
        .where(ArtifactVersion.project_id == project_id, ArtifactVersion.artifact_type == "master_cut")
        .order_by(ArtifactVersion.version.desc())
    ).all()
    latest_mc_by_sid: dict[str, tuple[ArtifactVersion, dict]] = {}
    ordered_sids: list[str] = []
    for row in mc_rows:
        if not row.metadata_json:
            continue
        try:
            meta = json.loads(row.metadata_json)
        except Exception:  # noqa: BLE001
            continue
        sid = meta.get("short_id")
        if sid and str(sid) not in latest_mc_by_sid:
            latest_mc_by_sid[str(sid)] = (row, meta)
            ordered_sids.append(str(sid))
    ordered_sids.reverse()

    chosen_set = set(body.selected_short_ids) if body.selected_short_ids else None
    target_items: list[dict] = []
    for idx, sid in enumerate(ordered_sids, start=1):
        if chosen_set is not None and sid not in chosen_set:
            continue
        mc_rec, mc_meta = latest_mc_by_sid[sid]
        loaded_c = storage.load_artifact_for_master_cut(db, project_id, "composition", mc_rec.version)
        if not loaded_c:
            continue
        target_items.append(
            {
                "index": idx,
                "short_id": sid,
                "title": str(mc_meta.get("short_title") or sid),
                "master_cut_version": mc_rec.version,
                "mc_meta": mc_meta,
                "comp_rec_id": loaded_c[0].id,
                "comp_version": loaded_c[0].version,
            }
        )
    if not target_items:
        # Fallback for single non-plan A-Roll project
        active_edl = storage.load_active_master_cut(db, project_id)
        if active_edl:
            loaded_c = storage.load_artifact_for_master_cut(db, project_id, "composition", active_edl[0].version)
            if loaded_c:
                mc_meta = json.loads(active_edl[0].metadata_json) if active_edl[0].metadata_json else {}
                target_items.append(
                    {
                        "index": 1,
                        "short_id": str(mc_meta.get("short_id") or "main"),
                        "title": str(mc_meta.get("short_title") or project.name or "Video"),
                        "master_cut_version": active_edl[0].version,
                        "mc_meta": mc_meta,
                        "comp_rec_id": loaded_c[0].id,
                        "comp_version": loaded_c[0].version,
                    }
                )
    if not target_items:
        raise HTTPException(status_code=400, detail="No rendered Shorts found to upgrade to High Quality.")

    raw_videos = list(
        db.scalars(
            select(MediaAsset)
            .where(MediaAsset.project_id == project_id, MediaAsset.role == "raw_video")
            .order_by(MediaAsset.order_index.asc())
        ).all()
    )
    all_assets = list(db.scalars(select(MediaAsset).where(MediaAsset.project_id == project_id)).all())

    def _run_hq_upgrade(on_progress: ProgressCallback) -> dict:
        from app.routers.script import _probe_target_resolution_and_fps, _resolve_video_source_path
        from app.schemas.edl import MasterCutEDL
        from app.services.edl_stitcher import render_a_roll
        from app.services.export_delivery import (
            deliver_rendered_video_to_working_folders,
            resolve_project_delivery_folders,
        )

        registry = get_effect_registry()
        asset_paths = {a.id: _resolve_video_source_path(a) for a in raw_videos}
        hq_res, hq_fps = _probe_target_resolution_and_fps(
            raw_videos,
            asset_paths,
            quality_preset=body.master_quality,
            force_vertical=opts.force_vertical_9_16,
        )
        with SessionLocal() as inner_db:
            proj_row = inner_db.get(Project, project_id)
            del_dirs = resolve_project_delivery_folders(proj_row or project, all_assets, storage)
            broll_dir_hq = (
                Path(proj_row.broll_folder_path)
                if proj_row and getattr(proj_row, "broll_folder_path", None)
                else None
            )

        total = len(target_items)
        upgraded: list[dict] = []

        for idx, item in enumerate(target_items):
            base_p = idx / float(total)
            span_p = 1.0 / float(total)
            title = item["title"]
            mc_ver = int(item["master_cut_version"])
            comp_ver = int(item["comp_version"])
            comp_rec_id = item["comp_rec_id"]

            with SessionLocal() as inner_db:
                mc_loaded = storage.load_artifact_json(inner_db, project_id, "master_cut", version=mc_ver)
                comp_loaded = storage.load_artifact_json(inner_db, project_id, "composition", version=comp_ver)
                st_loaded = storage.load_artifact_json(inner_db, project_id, "stitched_transcript", version=mc_ver)
                if not st_loaded:
                    st_loaded = storage.load_artifact_json(inner_db, project_id, "stitched_transcript")
                va_loaded = storage.load_artifact_for_master_cut(
                    inner_db, project_id, "visual_analysis", mc_ver, field_name="a_roll_version"
                )
            if not mc_loaded or not comp_loaded:
                continue

            comp_doc = CompositionDocument.model_validate(comp_loaded[1])
            st_doc = TranscriptDocument.model_validate(st_loaded[1]) if st_loaded else None
            va_doc = VisualAnalysisDocument.model_validate(va_loaded[1]) if va_loaded else None

            # Re-stitch A-Roll from original full-res source at 1080p / 4K!
            hq_aroll_path = Path(item["mc_meta"].get("a_roll_path") or "")
            edl_obj: MasterCutEDL | None = None
            try:
                edl_obj = MasterCutEDL.model_validate(mc_loaded[1])
                hq_edl = edl_obj.model_copy(update={"resolution": hq_res, "fps": hq_fps})
                hq_aroll_target = storage.renders_dir(project_id) / f"a_roll_v{mc_ver}_{body.master_quality}.mp4"
                on_progress(
                    round(base_p + 0.1 * span_p, 3),
                    f"[{idx + 1}/{total}] Re-stitching {body.master_quality.upper()} A-Roll: {title}...",
                )
                render_a_roll(
                    hq_edl,
                    asset_paths=asset_paths,
                    output_path=hq_aroll_target,
                    proxy_path=None,
                    audio_enhance_preset=audio_preset,
                )
                if hq_aroll_target.is_file():
                    hq_aroll_path = hq_aroll_target
            except Exception:  # noqa: BLE001
                pass

            if not hq_aroll_path.is_file():
                continue

            hq_comp = comp_doc.model_copy(update={"resolution": hq_res, "fps": hq_fps})
            out_hq_mp4 = storage.renders_dir(project_id) / f"final_v{comp_ver}_{body.master_quality}.mp4"
            proxy_mp4 = storage.proxies_dir(project_id) / f"final_v{comp_ver}_proxy.mp4"
            on_progress(
                round(base_p + 0.35 * span_p, 3),
                f"[{idx + 1}/{total}] Rendering {body.master_quality.upper()} Master: {title}...",
            )
            stats = render_composition(
                hq_aroll_path,
                hq_comp,
                out_hq_mp4,
                registry=registry,
                visual_analysis=va_doc,
                stitched_transcript=st_doc,
                proxy_path=proxy_mp4,
                apply_placement_solver=False,
                subtitles_enabled=subtitles_enabled,
                subtitle_mode=subtitle_mode,
                on_progress=lambda p, m, _b=base_p, _s=span_p, _i=idx + 1, _t=total, _tl=title: on_progress(
                    round(min(0.99, _b + _s * (0.35 + 0.50 * p)), 3), f"[{_i}/{_t}] {_tl}: {m}"
                ),
            )
            del_info = deliver_rendered_video_to_working_folders(
                out_hq_mp4,
                title=title,
                index=int(item["index"]),
                working_dir=del_dirs["working_dir"],
                stitched_transcript=st_doc,
                subtitles_enabled=subtitles_enabled,
                subtitle_mode=subtitle_mode,
                max_ai_check_mb=18.0,
            )
            stats.update(del_info)
            stats["render_quality"] = body.master_quality
            stats["target_hq_quality"] = body.master_quality
            stats["awaiting_hq_upgrade"] = False

            if opts.export_davinci_package:
                try:
                    from app.services.davinci_exporter import export_davinci_resolve_package

                    asset_map = {
                        a.id: Path(a.original_path)
                        for a in all_assets
                        if a.original_path and Path(a.original_path).is_file()
                    }
                    pkg_dir = (
                        del_dirs["davinci_exports_dir"] / f"{Path(del_info['final_path']).stem}_DaVinci_Resolve"
                    )
                    dv = export_davinci_resolve_package(
                        package_dir=pkg_dir,
                        project_name=title,
                        edl=edl_obj,
                        composition=hq_comp,
                        asset_paths=asset_map,
                        a_roll_path=hq_aroll_path,
                        stitched_transcript=st_doc,
                        visual_analysis=va_doc,
                        registry=registry,
                        subtitles_enabled=subtitles_enabled,
                        subtitle_mode=subtitle_mode,
                        broll_folder=broll_dir_hq,
                        working_folder=del_dirs["working_dir"],
                        render_alpha_overlays=True,
                    )
                    stats["davinci_package_dir"] = str(dv.get("package_dir") or "")
                    stats["davinci_fcpxml_path"] = str(dv.get("fcpxml_path") or "")
                except Exception:  # noqa: BLE001
                    pass

            with SessionLocal() as inner_db:
                rec = inner_db.get(ArtifactVersion, comp_rec_id)
                if rec:
                    rec.metadata_json = json.dumps(stats)
                proj_u = inner_db.get(Project, project_id)
                if proj_u:
                    proj_u.status = f"rendered_hq_{body.master_quality}"
                inner_db.commit()

            upgraded.append(
                {
                    "short_id": item["short_id"],
                    "title": title,
                    "composition_version": comp_ver,
                    "master_quality": body.master_quality,
                    "final_path": del_info["final_path"],
                    "final_mb": del_info["final_mb"],
                    "ai_check_path": del_info["ai_check_path"],
                    "ai_check_mb": del_info["ai_check_mb"],
                }
            )
            gc.collect()

        on_progress(1.0, f"Upgraded {len(upgraded)} video(s) to {body.master_quality.upper()} HQ Masters!")
        return {"upgraded_count": len(upgraded), "master_quality": body.master_quality, "items": upgraded}

    job = task_queue.submit(project_id=project_id, job_type="step_hq_render", runner=_run_hq_upgrade)
    return JobOut.model_validate(job)


@router.get("/download")
def download_final_render(project_id: str, version: int | None = None, db: Session = Depends(get_db)):
    project = db.get(Project, project_id)
    if not project:
        raise HTTPException(status_code=404, detail="Project not found")
    storage = StorageManager()
    if version is not None:
        loaded = storage.load_artifact_json(db, project_id, "composition", version=version)
    else:
        active_edl = storage.load_active_master_cut(db, project_id)
        loaded = (
            storage.load_artifact_for_master_cut(db, project_id, "composition", active_edl[0].version)
            if active_edl
            else storage.load_artifact_json(db, project_id, "composition")
        )
    if not loaded:
        raise HTTPException(status_code=404, detail="No rendered composition available")
    rec, data = loaded
    meta = json.loads(rec.metadata_json) if rec.metadata_json else {}
    file_path = Path(meta.get("output_path") or "")
    if not file_path.is_file():
        raise HTTPException(status_code=404, detail="Rendered MP4 file missing on disk")
    safe_proj = re.sub(r"[^a-zA-Z0-9_-]+", "_", project.name).strip("_") or "studio"
    short_slug = ""
    mc_ver = int(data.get("master_cut_version") or 0) if isinstance(data, dict) else 0
    if mc_ver > 0:
        mc_loaded = storage.load_artifact_json(db, project_id, "master_cut", version=mc_ver)
        if mc_loaded and mc_loaded[0].metadata_json:
            mc_meta = json.loads(mc_loaded[0].metadata_json)
            if mc_meta.get("short_title"):
                short_slug = "_" + (re.sub(r"[^a-zA-Z0-9_-]+", "_", str(mc_meta["short_title"]))[:36].strip("_"))
    return FileResponse(
        path=str(file_path),
        media_type="video/mp4",
        filename=f"{safe_proj}{short_slug}_final_v{rec.version}.mp4",
    )


@router.get("/download-under-20mb")
def download_under_20mb_render(project_id: str, version: int | None = None, db: Session = Depends(get_db)):
    """Download the <20MB AI-Check compressed MP4 (generating it on-demand if this render predated auto-export)."""
    project = db.get(Project, project_id)
    if not project:
        raise HTTPException(status_code=404, detail="Project not found")
    storage = StorageManager()
    if version is not None:
        loaded = storage.load_artifact_json(db, project_id, "composition", version=version)
    else:
        active_edl = storage.load_active_master_cut(db, project_id)
        loaded = (
            storage.load_artifact_for_master_cut(db, project_id, "composition", active_edl[0].version)
            if active_edl
            else storage.load_artifact_json(db, project_id, "composition")
        )
    if not loaded:
        raise HTTPException(status_code=404, detail="No rendered composition available")
    rec, data = loaded
    meta = json.loads(rec.metadata_json) if rec.metadata_json else {}
    ai_path = Path(str(meta.get("ai_check_path") or ""))
    if not ai_path.is_file():
        src_mp4 = Path(str(meta.get("output_path") or ""))
        if not src_mp4.is_file():
            raise HTTPException(status_code=404, detail="Rendered MP4 file missing on disk")
        from app.services.export_delivery import (
            deliver_rendered_video_to_working_folders,
            resolve_project_delivery_folders,
        )

        assets = list(db.scalars(select(MediaAsset).where(MediaAsset.project_id == project_id)).all())
        del_dirs = resolve_project_delivery_folders(project, assets, storage)
        mc_ver = int(data.get("master_cut_version") or 1) if isinstance(data, dict) else 1
        mc_loaded = storage.load_artifact_json(db, project_id, "master_cut", version=mc_ver)
        mc_meta = json.loads(mc_loaded[0].metadata_json) if (mc_loaded and mc_loaded[0].metadata_json) else {}
        title = str(mc_meta.get("short_title") or project.name or f"Video_v{rec.version}")
        del_info = deliver_rendered_video_to_working_folders(
            src_mp4,
            title=title,
            index=max(1, mc_ver),
            working_dir=del_dirs["working_dir"],
            max_ai_check_mb=18.0,
        )
        meta.update(del_info)
        rec.metadata_json = json.dumps(meta)
        db.commit()
        ai_path = Path(str(del_info["ai_check_path"]))

    return FileResponse(path=str(ai_path), media_type="video/mp4", filename=ai_path.name)


@router.post("/generate-broll")
def generate_custom_ai_broll(project_id: str, body: GenerateBRollRequest, db: Session = Depends(get_db)):
    """Generate a bespoke AI B-roll image + animated Ken Burns clip matching this project's 9:16 or 16:9 framing."""
    project = db.get(Project, project_id)
    if not project:
        raise HTTPException(status_code=404, detail="Project not found")

    storage = StorageManager()
    w, h = 1080, 1920
    loaded_edl = storage.load_active_master_cut(db, project_id)
    if loaded_edl:
        meta = json.loads(loaded_edl[0].metadata_json) if loaded_edl[0].metadata_json else {}
        a_roll = Path(meta.get("a_roll_path") or "")
        if a_roll.is_file():
            try:
                p = probe_media(a_roll)
                if p.width and p.height:
                    w, h = p.width, p.height
            except Exception:  # noqa: BLE001
                pass

    broll_dir = (
        Path(project.broll_folder_path).resolve()
        if getattr(project, "broll_folder_path", None) and Path(project.broll_folder_path).is_dir()
        else None
    )
    ws_raw = getattr(project, "workspace_dir", None)
    work_dir = Path(ws_raw).parent.parent if ws_raw and Path(ws_raw).parent.name == "_ai_studio_data" else None
    with api_cost_context(project_id, "ai_broll_image"):
        asset = resolve_broll_clip(
            body.prompt[:120],
            ai_prompt=body.prompt,
            art_style=body.art_style,
            working_folder=work_dir,
            broll_folder=broll_dir,
            cache_dir=storage.broll_cache_dir(project_id),
            min_duration_sec=body.duration_sec,
            width=w,
            height=h,
            allow_ai_generation=True,
            allow_procedural_fallback=True,
        )
    if not asset:
        raise HTTPException(status_code=500, detail="Failed to generate AI B-roll clip")

    return {
        "source": asset.source,
        "title": asset.title,
        "resolved_path": str(asset.path),
        "media_url": storage.to_media_url(asset.path),
        "image_url": storage.to_media_url(asset.image_path) if asset.image_path else None,
        "duration_sec": asset.duration_sec,
        "width": asset.width,
        "height": asset.height,
        "orientation": asset.orientation,
        "layout": body.layout,
        "prompt": body.prompt,
    }


class SwapCompositionEventRequest(BaseModel):
    event_id: str = Field(..., min_length=1)
    composition_version: int | None = None
    delete_event: bool = False
    new_effect_id: str | None = None
    media_path: str | None = None
    insert_mode: str | None = None  # cutaway_insert_pause_aroll | overlay_ducked_sfx | overlay_muted
    broll_volume_db: float | None = None
    source_start_sec: float | None = None
    parameters_patch: dict | None = None
    blacklist_old_effect: bool = False


@router.post("/swap-event")
def swap_composition_event_zero_api(
    project_id: str,
    body: SwapCompositionEventRequest,
    db: Session = Depends(get_db),
):
    """Swap a motion graphic (from GIF gallery), swap B-roll/meme + 3-mode audio, or remove an event at ₹0 API!"""
    from app.services.brand_profiles import set_effect_blacklist

    project = db.get(Project, project_id)
    if not project:
        raise HTTPException(status_code=404, detail="Project not found")

    storage = StorageManager()
    if body.composition_version is not None:
        loaded = storage.load_artifact_json(db, project_id, "composition", version=body.composition_version)
    else:
        loaded = storage.load_active_composition(db, project_id)
    if not loaded:
        raise HTTPException(status_code=404, detail="No composition found to edit")

    parent_rec, comp_data = loaded
    comp = CompositionDocument.model_validate(comp_data)
    registry = get_effect_registry()

    target_ev = next((e for e in comp.events if e.event_id == body.event_id), None)
    if not target_ev:
        raise HTTPException(status_code=404, detail=f"Event '{body.event_id}' not found in composition")

    if body.blacklist_old_effect:
        set_effect_blacklist(
            target_ev.effect_id,
            blacklisted=True,
            brand_id=getattr(project, "brand_profile_id", None),
        )

    updated_events = []
    for ev in comp.events:
        if ev.event_id != body.event_id:
            updated_events.append(ev)
            continue
        if body.delete_event:
            continue
        new_eff_id = body.new_effect_id or ev.effect_id
        new_params = dict(ev.parameters)
        new_track = ev.track
        if body.new_effect_id and body.new_effect_id != ev.effect_id:
            reg_new = registry.get(body.new_effect_id)
            if not reg_new:
                raise HTTPException(status_code=400, detail=f"Unknown effect plugin '{body.new_effect_id}'")
            new_track = reg_new.manifest.default_track
            # Carry over common text/color parameters while initializing new plugin's defaults
            carried_text = (
                new_params.get("headline")
                or new_params.get("title")
                or new_params.get("text")
                or new_params.get("value_text")
                or ""
            )
            rebuilt: dict = {}
            props_new = (reg_new.manifest.parameters_schema or {}).get("properties", {})
            for pname, pspec in props_new.items():
                if not isinstance(pspec, dict):
                    continue
                if pname in new_params:
                    rebuilt[pname] = new_params[pname]
                elif pspec.get("default") is not None:
                    rebuilt[pname] = pspec["default"]
                elif pspec.get("type") == "string" and carried_text:
                    rebuilt[pname] = carried_text
            new_params = rebuilt

        if body.media_path is not None:
            new_params["media_path"] = body.media_path
            new_params["resolved_path"] = body.media_path
        if body.insert_mode is not None:
            new_params["insert_mode"] = body.insert_mode
        if body.broll_volume_db is not None:
            new_params["broll_volume_db"] = float(body.broll_volume_db)
        if body.source_start_sec is not None:
            new_params["source_start_sec"] = max(0.0, float(body.source_start_sec))
        if body.parameters_patch:
            new_params.update(body.parameters_patch)

        updated_events.append(
            ev.model_copy(update={"effect_id": new_eff_id, "track": new_track, "parameters": new_params})
        )

    latest_any = storage.load_artifact_json(db, project_id, "composition")
    next_ver = (latest_any[0].version + 1) if latest_any else (parent_rec.version + 1)
    new_comp = comp.model_copy(
        update={
            "composition_version": next_ver,
            "parent_version": parent_rec.version,
            "events": updated_events,
        }
    )
    art = storage.save_versioned_artifact(db, project_id, "composition", new_comp, parent_version=parent_rec.version)
    return {
        "version": art.version,
        "parent_version": parent_rec.version,
        "api_cost_inr": 0.0,
        "composition": new_comp.model_dump(mode="json"),
    }


@router.get("/export/srt")
def export_subtitles_srt(
    project_id: str,
    version: int | None = None,
    db: Session = Depends(get_db),
):
    """1-Click broadcast `.srt` subtitle export for Premiere Pro / DaVinci Resolve / CapCut (₹0)."""
    from fastapi.responses import PlainTextResponse

    from app.services.fcpxml_exporter import build_srt_subtitles

    project = db.get(Project, project_id)
    if not project:
        raise HTTPException(status_code=404, detail="Project not found")
    storage = StorageManager()
    mc_loaded = storage.load_active_master_cut(db, project_id)
    mc_ver = version or (mc_loaded[0].version if mc_loaded else None)
    loaded_st = storage.load_artifact_json(db, project_id, "stitched_transcript", version=mc_ver)
    if not loaded_st:
        raise HTTPException(status_code=404, detail="No stitched transcript available to export")
    st_doc = TranscriptDocument.model_validate(loaded_st[1])
    sub_mode = getattr(project, "subtitle_mode", "english_clause") or "english_clause"
    srt_text = build_srt_subtitles(st_doc, subtitle_mode=sub_mode)
    fname = f"{project.name.strip().replace(' ', '_')}_subtitles.srt"
    return PlainTextResponse(
        content=srt_text,
        media_type="application/x-subrip",
        headers={"Content-Disposition": f'attachment; filename="{fname}"'},
    )


@router.get("/export/fcpxml")
def export_timeline_fcpxml(
    project_id: str,
    version: int | None = None,
    db: Session = Depends(get_db),
):
    """1-Click FCPXML 1.10 timeline export for DaVinci Resolve & Adobe Premiere Pro (₹0)."""
    from fastapi.responses import Response

    from app.db.models import MediaAsset
    from app.schemas.edl import MasterCutEDL
    from app.services.audio_mixer import ensure_starter_sfx_library
    from app.services.fcpxml_exporter import build_fcpxml_timeline

    project = db.get(Project, project_id)
    if not project:
        raise HTTPException(status_code=404, detail="Project not found")

    storage = StorageManager()
    comp_loaded = (
        storage.load_artifact_json(db, project_id, "composition", version=version)
        if version is not None
        else storage.load_active_composition(db, project_id)
    )
    comp = CompositionDocument.model_validate(comp_loaded[1]) if comp_loaded else None
    mc_ver = comp.master_cut_version if comp else None
    mc_loaded = (
        storage.load_artifact_json(db, project_id, "master_cut", version=mc_ver)
        if mc_ver is not None
        else storage.load_active_master_cut(db, project_id)
    )
    if not mc_loaded and not comp:
        raise HTTPException(status_code=404, detail="No stitched cut or composition available to export")

    edl: MasterCutEDL | None = None
    a_roll_path: Path | None = None
    if mc_loaded and isinstance(mc_loaded[1], dict):
        mc_data = mc_loaded[1]
        if mc_data.get("clips"):
            edl = MasterCutEDL.model_validate(mc_data)
        for pk in ("original_aroll_path", "a_roll_path"):
            p_raw = mc_data.get(pk)
            if p_raw and Path(str(p_raw)).is_file():
                a_roll_path = Path(str(p_raw))
                break
    if a_roll_path is None and mc_loaded and mc_loaded[0].metadata_json:
        meta = json.loads(mc_loaded[0].metadata_json)
        p_raw = meta.get("a_roll_path")
        if p_raw and Path(p_raw).is_file():
            a_roll_path = Path(p_raw)

    eff_mc_ver = mc_loaded[0].version if mc_loaded else mc_ver
    st_loaded = storage.load_artifact_json(db, project_id, "stitched_transcript", version=eff_mc_ver)
    st_doc = TranscriptDocument.model_validate(st_loaded[1]) if st_loaded else None

    assets = db.scalars(select(MediaAsset).where(MediaAsset.project_id == project_id)).all()
    asset_paths = {a.id: Path(a.synced_path or a.original_path) for a in assets}
    sub_mode = getattr(project, "subtitle_mode", "english_clause") or "english_clause"

    sfx_catalog = ensure_starter_sfx_library()
    sfx_map = {k: v for k, v in sfx_catalog.items() if v.is_file()}
    music_p = (
        sfx_catalog.get(comp.audio_mix.music_track_id)
        if (comp and comp.audio_mix and comp.audio_mix.music_track_id)
        else None
    )

    xml_str = build_fcpxml_timeline(
        project_name=project.name,
        edl=edl,
        composition=comp,
        asset_paths=asset_paths,
        a_roll_path=a_roll_path,
        stitched_transcript=st_doc,
        subtitle_mode=sub_mode,
        sfx_files_by_id=sfx_map,
        music_file_path=music_p if (music_p and music_p.is_file()) else None,
        include_native_titles=True,
    )
    fname = f"{project.name.strip().replace(' ', '_')}_timeline.fcpxml"
    return Response(
        content=xml_str.encode("utf-8"),
        media_type="application/xml",
        headers={"Content-Disposition": f'attachment; filename="{fname}"'},
    )


@router.post("/export/davinci")
def export_davinci_resolve_bundle(
    project_id: str,
    version: int | None = None,
    build_zip: bool = True,
    db: Session = Depends(get_db),
):
    """Export complete editable DaVinci Resolve package (FCPXML + Alpha ProRes 4444 MOVs + LUTs + SFX + SRT, ₹0)."""
    from app.db.models import MediaAsset
    from app.schemas.edl import MasterCutEDL
    from app.schemas.visual_analysis import VisualAnalysisDocument
    from app.services.autopilot import _resolve_working_dir
    from app.services.davinci_exporter import _safe_slug, export_davinci_resolve_package, zip_davinci_package

    project = db.get(Project, project_id)
    if not project:
        raise HTTPException(status_code=404, detail="Project not found")

    storage = StorageManager()
    comp_loaded = (
        storage.load_artifact_json(db, project_id, "composition", version=version)
        if version is not None
        else storage.load_active_composition(db, project_id)
    )
    comp = CompositionDocument.model_validate(comp_loaded[1]) if comp_loaded else None
    comp_ver = comp_loaded[0].version if comp_loaded else (version or 1)
    mc_ver = comp.master_cut_version if comp else None
    mc_loaded = (
        storage.load_artifact_json(db, project_id, "master_cut", version=mc_ver)
        if mc_ver is not None
        else storage.load_active_master_cut(db, project_id)
    )
    if not mc_loaded and not comp:
        raise HTTPException(status_code=404, detail="No stitched cut or composition available to export")

    edl: MasterCutEDL | None = None
    a_roll_path: Path | None = None
    orig_a_roll_path: Path | None = None
    if mc_loaded and isinstance(mc_loaded[1], dict):
        mc_data = mc_loaded[1]
        if mc_data.get("clips"):
            edl = MasterCutEDL.model_validate(mc_data)
        p_eff = mc_data.get("a_roll_path")
        if p_eff and Path(str(p_eff)).is_file():
            a_roll_path = Path(str(p_eff))
        p_orig = mc_data.get("original_aroll_path")
        if p_orig and Path(str(p_orig)).is_file():
            orig_a_roll_path = Path(str(p_orig))
    if a_roll_path is None and mc_loaded and mc_loaded[0].metadata_json:
        meta = json.loads(mc_loaded[0].metadata_json)
        p_raw = meta.get("a_roll_path")
        if p_raw and Path(p_raw).is_file():
            a_roll_path = Path(p_raw)

    eff_mc_ver = mc_loaded[0].version if mc_loaded else mc_ver
    st_loaded = storage.load_artifact_json(db, project_id, "stitched_transcript", version=eff_mc_ver)
    st_doc = TranscriptDocument.model_validate(st_loaded[1]) if st_loaded else None

    va_loaded = storage.load_artifact_json(db, project_id, "visual_analysis")
    va_doc = VisualAnalysisDocument.model_validate(va_loaded[1]) if va_loaded else None

    assets = list(db.scalars(select(MediaAsset).where(MediaAsset.project_id == project_id)).all())
    asset_paths = {a.id: Path(a.synced_path or a.original_path) for a in assets}
    if a_roll_path is None and assets:
        first_vid = next(
            (Path(a.original_path) for a in assets if a.original_path and Path(a.original_path).is_file()), None
        )
        a_roll_path = first_vid

    working_dir = _resolve_working_dir(project, assets, storage)
    broll_dir = Path(project.broll_folder_path).resolve() if getattr(project, "broll_folder_path", None) else None
    sub_mode = getattr(project, "subtitle_mode", "english_clause") or "english_clause"

    slug = _safe_slug(project.name, "AI_Video")
    exports_root = (working_dir / "DaVinci_Resolve_Exports").resolve()
    package_dir = exports_root / f"{slug}_v{comp_ver}_DaVinci_Resolve"

    manifest = export_davinci_resolve_package(
        package_dir=package_dir,
        project_name=project.name,
        edl=edl,
        composition=comp,
        asset_paths=asset_paths,
        a_roll_path=a_roll_path,
        original_a_roll_path=orig_a_roll_path,
        stitched_transcript=st_doc,
        visual_analysis=va_doc,
        registry=get_effect_registry(),
        subtitle_mode=sub_mode,
        broll_folder=broll_dir,
        working_folder=working_dir,
        render_alpha_overlays=True,
    )

    download_zip_url: str | None = None
    if build_zip:
        zips_dir = storage.project_dir(project_id) / "davinci_zips"
        zip_name = f"{slug}_v{comp_ver}_DaVinci_Resolve.zip"
        zip_davinci_package(package_dir, zips_dir / zip_name)
        download_zip_url = f"/api/projects/{project_id}/composition/export/davinci/download?filename={zip_name}"

    return {**manifest, "download_zip_url": download_zip_url}


@router.get("/export/davinci/download")
def download_davinci_zip(project_id: str, filename: str, db: Session = Depends(get_db)):
    """Download a generated DaVinci Resolve editable `.zip` package."""
    from fastapi.responses import FileResponse

    project = db.get(Project, project_id)
    if not project:
        raise HTTPException(status_code=404, detail="Project not found")
    safe_name = Path(filename).name
    if not safe_name.endswith(".zip"):
        raise HTTPException(status_code=400, detail="Invalid DaVinci archive filename")
    storage = StorageManager()
    zip_path = (storage.project_dir(project_id) / "davinci_zips" / safe_name).resolve()
    if not zip_path.is_file():
        raise HTTPException(status_code=404, detail="DaVinci archive not found — export it first")
    return FileResponse(path=str(zip_path), filename=safe_name, media_type="application/zip")
