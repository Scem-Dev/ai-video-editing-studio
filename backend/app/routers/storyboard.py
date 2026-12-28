"""Stage 4A Visual Storyboarding API endpoints."""

from __future__ import annotations

import json
from pathlib import Path

from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.queue import ProgressCallback, task_queue
from app.core.storage import StorageManager
from app.db.database import SessionLocal, get_db
from app.db.models import MediaAsset, Project
from app.schemas.media import JobOut
from app.schemas.storyboard import StoryboardDocument
from app.schemas.transcript import TranscriptDocument
from app.schemas.visual_analysis import VisualAnalysisDocument
from app.services.effect_registry import get_effect_registry
from app.services.skill_evolution import get_active_preferences_prompt
from app.services.storyboard_agent import generate_storyboard, render_storyboard_previews
from app.services.visual_analysis import analyze_video_visuals

router = APIRouter(prefix="/api/projects/{project_id}/storyboard", tags=["storyboard"])


class AIStoryboardPromptEditRequest(BaseModel):
    prompt: str = Field(..., min_length=3, max_length=1200)
    target_beat_id: str | None = None
    reference_paths: list[str] = Field(default_factory=list)
    create_reusable_skill: bool = True


def _attach_keyframe_urls(data: dict, storage: StorageManager) -> dict:
    beats = []
    for beat in data.get("beats", []):
        b = dict(beat)
        b["keyframe_url"] = storage.to_media_url(b.get("keyframe_path"))
        b["preview_image_url"] = storage.to_media_url(b.get("preview_image_path"))
        b["motion_preview_urls"] = [
            u for u in (storage.to_media_url(p) for p in (b.get("motion_preview_paths") or [])) if u
        ]
        beats.append(b)
    return {**data, "beats": beats}


@router.post("/generate", response_model=JobOut, status_code=status.HTTP_202_ACCEPTED)
async def start_storyboard_generation(project_id: str, db: Session = Depends(get_db)):
    project = db.get(Project, project_id)
    if not project:
        raise HTTPException(status_code=404, detail="Project not found")

    storage = StorageManager()
    loaded_edl = storage.load_active_master_cut(db, project_id)
    if not loaded_edl:
        raise HTTPException(status_code=400, detail="Stitch A-roll in Stage 3 before generating a storyboard.")
    edl_rec, _ = loaded_edl
    meta = json.loads(edl_rec.metadata_json) if edl_rec.metadata_json else {}
    master_cut_file = Path(meta.get("a_roll_path") or meta.get("a_roll_proxy_path") or "")
    a_roll_path = storage.ensure_short_ai_proxy(
        project_id, meta.get("a_roll_proxy_path"), master_cut_file, f"a_roll_v{edl_rec.version}"
    )
    if not a_roll_path.is_file():
        raise HTTPException(status_code=404, detail="Rendered A-roll file not found.")

    loaded_st = storage.load_artifact_json(db, project_id, "stitched_transcript", version=edl_rec.version)
    if not loaded_st:
        loaded_st = storage.load_artifact_json(db, project_id, "stitched_transcript")
    if not loaded_st:
        raise HTTPException(status_code=400, detail="Stitched transcript missing.")
    stitched_transcript = TranscriptDocument.model_validate(loaded_st[1])

    loaded_va = storage.load_artifact_for_master_cut(
        db, project_id, "visual_analysis", edl_rec.version, field_name="a_roll_version"
    )
    existing_va = VisualAnalysisDocument.model_validate(loaded_va[1]) if loaded_va else None
    existing_va_ver = loaded_va[0].version if loaded_va else None
    loaded_pool = storage.load_artifact_json(db, project_id, "media_pool")
    media_pool_data = loaded_pool[1] if loaded_pool else None
    style_profile = getattr(project, "style_profile", "auto") or "auto"
    subtitles_enabled = bool(getattr(project, "subtitles_enabled", True))
    subtitle_mode = getattr(project, "subtitle_mode", "english_clause") or "english_clause"
    editing_intensity = getattr(project, "editing_intensity", "medium") or "medium"
    visual_style_mode = getattr(project, "visual_style_mode", "ai_all_combined") or "ai_all_combined"
    master_cut_ver = edl_rec.version

    def _run_storyboard(on_progress: ProgressCallback) -> dict:
        va = existing_va
        va_ver = existing_va_ver
        if va is None:
            on_progress(0.15, "Running automatic vision tracking & safe-zone analysis on A-roll...")
            va = analyze_video_visuals(a_roll_path, project_id=project_id, a_roll_version=master_cut_ver)
            with SessionLocal() as inner_db:
                va_rec = storage.save_versioned_artifact(inner_db, project_id, "visual_analysis", va)
                va_ver = va_rec.version

        on_progress(
            0.45,
            f"Extracting keyframes & running AI Storyboarding ({editing_intensity}, {visual_style_mode})...",
        )
        registry = get_effect_registry()
        learned_prefs = get_active_preferences_prompt(stage="storyboard")
        kf_dir = storage.project_dir(project_id) / "proxies" / f"storyboard_kf_v{master_cut_ver}"
        storyboard = generate_storyboard(
            project_id=project_id,
            master_cut_version=master_cut_ver,
            a_roll_path=a_roll_path,
            stitched_transcript=stitched_transcript,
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

        on_progress(0.9, "Saving immutable versioned storyboard...")
        with SessionLocal() as inner_db:
            sb_rec = storage.save_versioned_artifact(inner_db, project_id, "storyboard", storyboard)
            proj = inner_db.get(Project, project_id)
            if proj:
                proj.current_stage = max(proj.current_stage, 4)
                proj.status = "storyboarded"
                inner_db.commit()
            ver = sb_rec.version
        return {"storyboard_version": ver, "beat_count": len(storyboard.beats)}

    job = task_queue.submit(project_id=project_id, job_type="generate_storyboard", runner=_run_storyboard)
    return JobOut.model_validate(job)


@router.post("/generate-selected", response_model=JobOut, status_code=status.HTTP_202_ACCEPTED)
async def generate_storyboards_for_selected_shorts(project_id: str, db: Session = Depends(get_db)):
    """Generate AI Storyboards + 3-frame animated previews across ALL selected stitched Shorts in one batch job."""
    project = db.get(Project, project_id)
    if not project:
        raise HTTPException(status_code=404, detail="Project not found")

    storage = StorageManager()
    targets = storage.resolve_selected_stitched_shorts(db, project_id)
    if not targets:
        raise HTTPException(status_code=400, detail="No selected stitched Shorts found.")

    loaded_pool = storage.load_artifact_json(db, project_id, "media_pool")
    media_pool_data = loaded_pool[1] if loaded_pool else None
    style_profile = getattr(project, "style_profile", "auto") or "auto"
    subtitles_enabled = bool(getattr(project, "subtitles_enabled", True))
    subtitle_mode = getattr(project, "subtitle_mode", "english_clause") or "english_clause"
    editing_intensity = getattr(project, "editing_intensity", "medium") or "medium"
    visual_style_mode = getattr(project, "visual_style_mode", "ai_all_combined") or "ai_all_combined"

    def _run_batch_sb(on_progress: ProgressCallback) -> dict:
        registry = get_effect_registry()
        learned_prefs = get_active_preferences_prompt(stage="storyboard")
        total = len(targets)
        generated = 0
        for idx, item in enumerate(targets):
            mc_ver = int(item["master_cut_version"])
            meta = item["edl_meta"]
            master_cut_file = Path(meta.get("a_roll_path") or meta.get("a_roll_proxy_path") or "")
            a_roll_path = storage.ensure_short_ai_proxy(
                project_id, meta.get("a_roll_proxy_path"), master_cut_file, f"a_roll_v{mc_ver}"
            )
            if not a_roll_path.is_file():
                continue

            base_p = idx / float(total)
            span_p = 1.0 / float(total)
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

            if va is None:
                on_progress(
                    round(base_p + 0.12 * span_p, 3),
                    f"[{idx + 1}/{total}] Vision tracking: {item['title']}...",
                )
                va = analyze_video_visuals(a_roll_path, project_id=project_id, a_roll_version=mc_ver)
                with SessionLocal() as inner_db:
                    va_rec = storage.save_versioned_artifact(inner_db, project_id, "visual_analysis", va)
                    va_ver = va_rec.version

            on_progress(
                round(base_p + 0.45 * span_p, 3),
                f"[{idx + 1}/{total}] Storyboarding & rendering animated previews: {item['title']}...",
            )
            kf_dir = storage.project_dir(project_id) / "proxies" / f"storyboard_kf_v{mc_ver}"
            sb = generate_storyboard(
                project_id=project_id,
                master_cut_version=mc_ver,
                a_roll_path=a_roll_path,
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
                storage.save_versioned_artifact(inner_db, project_id, "storyboard", sb)
                proj = inner_db.get(Project, project_id)
                if proj:
                    proj.current_stage = max(proj.current_stage, 4)
                    proj.status = "storyboarded"
                    inner_db.commit()
            generated += 1

        on_progress(0.99, f"Generated Storyboards & animated previews for all {generated} selected Short(s)!")
        return {"generated_storyboards_count": generated}

    job = task_queue.submit(project_id=project_id, job_type="generate_storyboard_batch", runner=_run_batch_sb)
    return JobOut.model_validate(job)


@router.get("/selected")
def get_selected_shorts_storyboards(project_id: str, db: Session = Depends(get_db)):
    """Return Storyboards (with animated preview URLs) for ALL selected stitched Shorts together."""
    storage = StorageManager()
    targets = storage.resolve_selected_stitched_shorts(db, project_id)
    items = []
    for item in targets:
        mc_ver = int(item["master_cut_version"])
        loaded = storage.load_artifact_for_master_cut(db, project_id, "storyboard", mc_ver)
        items.append(
            {
                "short_id": item["short_id"],
                "title": item["title"],
                "master_cut_version": mc_ver,
                "version": loaded[0].version if loaded else None,
                "storyboard": _attach_keyframe_urls(loaded[1], storage) if loaded else None,
            }
        )
    return {"items": items}


@router.get("")
def get_storyboard(project_id: str, version: int | None = None, db: Session = Depends(get_db)):
    storage = StorageManager()
    if version is not None:
        loaded = storage.load_artifact_json(db, project_id, "storyboard", version=version)
    else:
        active_edl = storage.load_active_master_cut(db, project_id)
        if active_edl:
            loaded = storage.load_artifact_for_master_cut(db, project_id, "storyboard", active_edl[0].version)
        else:
            loaded = storage.load_artifact_json(db, project_id, "storyboard")
    if not loaded:
        raise HTTPException(status_code=404, detail="No storyboard generated yet")
    rec, data = loaded
    return {
        "version": rec.version,
        "artifact_id": rec.id,
        "storyboard": _attach_keyframe_urls(data, storage),
    }


@router.put("")
def save_edited_storyboard(project_id: str, body: StoryboardDocument, db: Session = Depends(get_db)):
    project = db.get(Project, project_id)
    if not project:
        raise HTTPException(status_code=404, detail="Project not found")
    storage = StorageManager()
    active_edl = storage.load_active_master_cut(db, project_id)
    mc_ver = active_edl[0].version if active_edl else body.master_cut_version
    latest = storage.load_artifact_for_master_cut(db, project_id, "storyboard", mc_ver)
    parent_ver = latest[0].version if latest else None

    clean = body.model_copy(update={"project_id": project_id, "master_cut_version": mc_ver})
    loaded_st = storage.load_artifact_json(db, project_id, "stitched_transcript", version=mc_ver)
    if not loaded_st:
        loaded_st = storage.load_artifact_json(db, project_id, "stitched_transcript")
    stitched_t = TranscriptDocument.model_validate(loaded_st[1]) if loaded_st else None
    loaded_va = storage.load_artifact_for_master_cut(
        db, project_id, "visual_analysis", mc_ver, field_name="a_roll_version"
    )
    va_doc = VisualAnalysisDocument.model_validate(loaded_va[1]) if loaded_va else None
    all_latest = storage.load_artifact_json(db, project_id, "storyboard")
    next_ver = (all_latest[0].version if all_latest else 0) + 1
    prev_dir = storage.project_dir(project_id) / "proxies" / f"storyboard_prev_v{next_ver}"
    clean = render_storyboard_previews(
        clean,
        registry=get_effect_registry(),
        stitched_transcript=stitched_t,
        visual_analysis=va_doc,
        previews_dir=prev_dir,
        subtitles_enabled=bool(getattr(project, "subtitles_enabled", True)),
        subtitle_mode=getattr(project, "subtitle_mode", "english_clause") or "english_clause",
        visual_style_mode=getattr(project, "visual_style_mode", "ai_all_combined") or "ai_all_combined",
    )
    rec = storage.save_versioned_artifact(db, project_id, "storyboard", clean, parent_version=parent_ver)
    return {
        "version": rec.version,
        "artifact_id": rec.id,
        "storyboard": _attach_keyframe_urls(clean.model_dump(mode="json"), storage),
    }


@router.post("/ai-edit", response_model=JobOut, status_code=status.HTTP_202_ACCEPTED)
async def apply_ai_prompt_to_storyboard(
    project_id: str,
    body: AIStoryboardPromptEditRequest,
    db: Session = Depends(get_db),
):
    """Apply an AI prompt + optional reference image/video to the Storyboard, learning reusable custom skills!"""
    project = db.get(Project, project_id)
    if not project:
        raise HTTPException(status_code=404, detail="Project not found")

    storage = StorageManager()
    active_edl = storage.load_active_master_cut(db, project_id)
    if active_edl:
        mc_ver = active_edl[0].version
        loaded_sb = storage.load_artifact_for_master_cut(db, project_id, "storyboard", mc_ver)
    else:
        loaded_sb = storage.load_artifact_json(db, project_id, "storyboard")
        mc_ver = int(loaded_sb[1].get("master_cut_version", 1)) if loaded_sb else 1
    if not loaded_sb:
        raise HTTPException(status_code=400, detail="Generate a storyboard first before prompting changes.")

    sb_parent = loaded_sb[0].version
    sb_doc = StoryboardDocument.model_validate(loaded_sb[1])

    loaded_st = storage.load_artifact_json(db, project_id, "stitched_transcript", version=mc_ver)
    if not loaded_st:
        loaded_st = storage.load_artifact_json(db, project_id, "stitched_transcript")
    st_doc = TranscriptDocument.model_validate(loaded_st[1]) if loaded_st else None

    loaded_raw_tr = storage.load_artifact_json(db, project_id, "transcript")
    raw_tr = TranscriptDocument.model_validate(loaded_raw_tr[1]) if loaded_raw_tr else None

    loaded_va = storage.load_artifact_for_master_cut(
        db, project_id, "visual_analysis", mc_ver, field_name="a_roll_version"
    )
    va_doc = VisualAnalysisDocument.model_validate(loaded_va[1]) if loaded_va else None

    sub_en = bool(getattr(project, "subtitles_enabled", True))
    sub_mode = getattr(project, "subtitle_mode", "english_clause") or "english_clause"
    intensity = getattr(project, "editing_intensity", "medium") or "medium"
    vis_mode = getattr(project, "visual_style_mode", "ai_all_combined") or "ai_all_combined"

    def _run_sb_ai_edit(on_progress: ProgressCallback) -> dict:
        from app.services.ai_stage_copilot import apply_storyboard_ai_prompt

        on_progress(0.20, "Analyzing reference style & updating Storyboard animations...")
        with SessionLocal() as inner_db:
            assets = list(inner_db.scalars(select(MediaAsset).where(MediaAsset.project_id == project_id)).all())
            all_latest = storage.load_artifact_json(inner_db, project_id, "storyboard")
            next_ver = (all_latest[0].version if all_latest else 0) + 1

        prev_dir = storage.project_dir(project_id) / "proxies" / f"storyboard_prev_v{next_ver}"
        res = apply_storyboard_ai_prompt(
            project_id=project_id,
            prompt=body.prompt,
            storyboard=sb_doc,
            stitched_transcript=st_doc,
            visual_analysis=va_doc,
            registry=get_effect_registry(),
            assets=assets,
            raw_transcript=raw_tr,
            target_beat_id=body.target_beat_id,
            reference_paths=[Path(p) for p in body.reference_paths if p],
            create_reusable_skill=body.create_reusable_skill,
            subtitles_enabled=sub_en,
            subtitle_mode=sub_mode,
            editing_intensity=intensity,
            visual_style_mode=vis_mode,
            previews_dir=prev_dir,
            storage=storage,
        )

        on_progress(0.88, "Saving updated Storyboard & 3-frame animated previews...")
        with SessionLocal() as inner_db:
            rec = storage.save_versioned_artifact(
                inner_db, project_id, "storyboard", res["storyboard"], parent_version=sb_parent
            )
            ver = rec.version

        return {
            "storyboard_version": ver,
            "created_skill": res["created_skill"],
        }

    job = task_queue.submit(project_id=project_id, job_type="ai_storyboard_edit", runner=_run_sb_ai_edit)
    return JobOut.model_validate(job)
