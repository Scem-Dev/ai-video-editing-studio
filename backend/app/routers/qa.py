"""Stage 5 Multimodal QA Critic Self-Review, Selective Patch Apply, and Auto-Refine API endpoints."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Literal

from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.config import get_settings
from app.core.ffmpeg_utils import probe_media
from app.core.queue import ProgressCallback, task_queue
from app.core.storage import StorageManager
from app.db.database import SessionLocal, get_db
from app.db.models import ArtifactVersion, MediaAsset, Project
from app.schemas.composition import CompositionDocument
from app.schemas.media import JobOut
from app.schemas.qa_report import QACritiqueReport
from app.schemas.transcript import TranscriptDocument
from app.schemas.visual_analysis import VisualAnalysisDocument
from app.services.effect_registry import get_effect_registry
from app.services.export_delivery import (
    deliver_rendered_video_to_working_folders,
    resolve_project_delivery_folders,
)
from app.services.qa_critic import apply_qa_patches, evaluate_rendered_video
from app.services.render_engine import render_composition

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/projects/{project_id}/qa", tags=["qa"])


class QAReviewRequest(BaseModel):
    mode: Literal["review", "auto_refine"] = "review"
    max_iterations: int = Field(default=2, ge=1, le=5)
    composition_version: int | None = None
    target_short_ids: list[str] | None = None


class ApplyPatchesRequest(BaseModel):
    qa_report_version: int | None = None
    selected_patch_ids: list[str] = Field(min_length=1)
    auto_render: bool = True


def _list_all_stitched_shorts(db: Session, project_id: str) -> list[dict[str, Any]]:
    """Return all stitched Shorts (latest master_cut per short_id) in creation order."""
    mc_rows = db.scalars(
        select(ArtifactVersion)
        .where(ArtifactVersion.project_id == project_id, ArtifactVersion.artifact_type == "master_cut")
        .order_by(ArtifactVersion.version.desc())
    ).all()
    latest_by_sid: dict[str, tuple[ArtifactVersion, dict[str, Any]]] = {}
    ordered_sids: list[str] = []
    for row in mc_rows:
        if not row.metadata_json:
            continue
        try:
            meta = json.loads(row.metadata_json)
        except Exception:  # noqa: BLE001
            continue
        sid = meta.get("short_id")
        if sid and str(sid) not in latest_by_sid:
            latest_by_sid[str(sid)] = (row, meta)
            ordered_sids.append(str(sid))
    ordered_sids.reverse()
    out: list[dict[str, Any]] = []
    for idx, sid in enumerate(ordered_sids, start=1):
        rec, meta = latest_by_sid[sid]
        out.append(
            {
                "index": idx,
                "short_id": sid,
                "title": str(meta.get("short_title") or sid),
                "master_cut_version": rec.version,
            }
        )
    return out


def _deliver_qa_render_to_working_folders(
    db: Session,
    storage: StorageManager,
    project_id: str,
    out_mp4: Path,
    *,
    master_cut_ver: int,
    stitched_transcript: TranscriptDocument | None,
    subtitles_enabled: bool,
    subtitle_mode: str,
    title_hint: str | None = None,
    index_hint: int | None = None,
) -> dict[str, Any]:
    """Export a QA-refined or patched render into `Final_Edited_Videos/` and `AI_Check_Under_20MB/`."""
    if not out_mp4.is_file():
        return {}
    project = db.get(Project, project_id)
    if not project:
        return {}
    raw_assets = list(
        db.scalars(select(MediaAsset).where(MediaAsset.project_id == project_id)).all()
    )
    folders = resolve_project_delivery_folders(project, raw_assets, storage)
    title = title_hint or project.name or out_mp4.stem
    index = index_hint or 1
    if not title_hint or not index_hint:
        for item in _list_all_stitched_shorts(db, project_id):
            if int(item["master_cut_version"]) == int(master_cut_ver):
                title = title_hint or item["title"]
                index = index_hint or int(item["index"])
                break
    try:
        return deliver_rendered_video_to_working_folders(
            out_mp4,
            title=title,
            index=index,
            working_dir=folders["working_dir"],
            stitched_transcript=stitched_transcript,
            subtitles_enabled=subtitles_enabled,
            subtitle_mode=subtitle_mode,
        )
    except Exception as exc:  # noqa: BLE001
        logger.warning("Working-folder delivery skipped during QA render: %s", exc)
        return {}


def _find_latest_rendered_composition(
    db: Session,
    storage: StorageManager,
    project_id: str,
) -> tuple[ArtifactVersion, dict[str, Any]] | None:
    """Fallback finder: locate the newest composition in the project that has an actual rendered video."""
    comp_rows = db.scalars(
        select(ArtifactVersion)
        .where(ArtifactVersion.project_id == project_id, ArtifactVersion.artifact_type == "composition")
        .order_by(ArtifactVersion.version.desc())
    ).all()
    for row in comp_rows:
        meta = json.loads(row.metadata_json) if row.metadata_json else {}
        out_p = meta.get("output_path") or meta.get("proxy_path")
        if out_p and Path(out_p).is_file():
            loaded = storage.load_artifact_json(db, project_id, "composition", version=row.version)
            if loaded:
                return loaded
    return None


def _resolve_a_roll_path(db: Session, storage: StorageManager, project_id: str, master_cut_ver: int) -> Path:
    loaded = storage.load_artifact_json(db, project_id, "master_cut", version=master_cut_ver)
    if not loaded:
        loaded = storage.load_artifact_json(db, project_id, "master_cut")
    if not loaded:
        raise HTTPException(status_code=400, detail="Master cut A-roll missing.")
    meta = json.loads(loaded[0].metadata_json) if loaded[0].metadata_json else {}
    p = Path(meta.get("a_roll_path") or "")
    if not p.is_file():
        raise HTTPException(status_code=404, detail="A-roll video file not found.")
    return p


@router.post("/review", response_model=JobOut, status_code=status.HTTP_202_ACCEPTED)
async def run_qa_review(project_id: str, body: QAReviewRequest, db: Session = Depends(get_db)):
    project = db.get(Project, project_id)
    if not project:
        raise HTTPException(status_code=404, detail="Project not found")

    storage = StorageManager()
    if body.composition_version is not None:
        loaded_comp = storage.load_artifact_json(db, project_id, "composition", version=body.composition_version)
    else:
        active_edl = storage.load_active_master_cut(db, project_id)
        loaded_comp = (
            storage.load_artifact_for_master_cut(db, project_id, "composition", active_edl[0].version)
            if active_edl
            else storage.load_artifact_json(db, project_id, "composition")
        )
        # If the active Short hasn't been rendered yet, fall back to the newest rendered Short!
        if loaded_comp:
            c_meta_check = json.loads(loaded_comp[0].metadata_json) if loaded_comp[0].metadata_json else {}
            if not (c_meta_check.get("output_path") or c_meta_check.get("proxy_path")):
                fallback_comp = _find_latest_rendered_composition(db, storage, project_id)
                if fallback_comp:
                    loaded_comp = fallback_comp
        else:
            loaded_comp = _find_latest_rendered_composition(db, storage, project_id)
    if not loaded_comp:
        raise HTTPException(status_code=400, detail="Render a composition before running QA Critic review.")
    comp_rec, comp_data = loaded_comp
    comp_meta = json.loads(comp_rec.metadata_json) if comp_rec.metadata_json else {}
    master_rendered = Path(comp_meta.get("output_path") or comp_meta.get("proxy_path") or "")
    rendered_path = storage.ensure_short_ai_proxy(
        project_id, comp_meta.get("proxy_path"), master_rendered, f"final_v{comp_rec.version}"
    )
    if not rendered_path.is_file():
        raise HTTPException(status_code=400, detail="Composition has not been rendered yet. Render final video first.")

    subtitles_enabled = bool(getattr(project, "subtitles_enabled", True))
    subtitle_mode = getattr(project, "subtitle_mode", "english_clause") or "english_clause"

    initial_comp = CompositionDocument.model_validate(comp_data)
    a_roll_path = _resolve_a_roll_path(db, storage, project_id, initial_comp.master_cut_version)
    loaded_st = storage.load_artifact_json(
        db, project_id, "stitched_transcript", version=initial_comp.master_cut_version
    )
    if not loaded_st:
        loaded_st = storage.load_artifact_json(db, project_id, "stitched_transcript")
    stitched_transcript = TranscriptDocument.model_validate(loaded_st[1]) if loaded_st else None
    loaded_va = storage.load_artifact_for_master_cut(
        db, project_id, "visual_analysis", initial_comp.master_cut_version, field_name="a_roll_version"
    )
    visual_analysis = VisualAnalysisDocument.model_validate(loaded_va[1]) if loaded_va else None

    settings = get_settings()
    max_iters = min(body.max_iterations, max(1, settings.max_auto_refine_iterations))

    def _run_qa(on_progress: ProgressCallback) -> dict:
        registry = get_effect_registry()
        curr_comp = initial_comp
        curr_video = rendered_path
        duration = probe_media(a_roll_path).duration_sec
        iterations_run = 0
        last_report_ver = 0
        last_comp_ver = curr_comp.composition_version

        total_loops = max_iters if body.mode == "auto_refine" else 1
        for it in range(1, total_loops + 1):
            iterations_run = it
            base_pct = (it - 1) / float(total_loops)
            on_progress(
                min(0.9, base_pct + 0.15 / total_loops),
                f"QA Critic watching final_v{curr_comp.composition_version}.mp4 (pass {it}/{total_loops})...",
            )
            report = evaluate_rendered_video(
                rendered_video_path=curr_video,
                composition=curr_comp,
                stitched_transcript=stitched_transcript,
                iteration=it,
            )
            with SessionLocal() as inner_db:
                rep_rec = storage.save_versioned_artifact(inner_db, project_id, "qa_report", report)
                last_report_ver = rep_rec.version

            if body.mode == "review" or report.approved_as_is or not report.patches:
                break

            # Auto-Refine Mode: apply all valid patches -> composition_v{n+1} -> re-render
            on_progress(
                min(0.92, base_pct + 0.45 / total_loops),
                f"Auto-Refine applying {len(report.patches)} patch(es) and re-rendering...",
            )
            with SessionLocal() as inner_db:
                prev = storage.load_artifact_json(inner_db, project_id, "composition")
                next_ver = (prev[0].version + 1) if prev else (curr_comp.composition_version + 1)

            patched_comp, applied, _rejected = apply_qa_patches(
                curr_comp,
                report.patches,
                registry=registry,
                total_duration_sec=duration,
                next_version=next_ver,
            )
            if not applied:
                break

            with SessionLocal() as inner_db:
                new_comp_rec = storage.save_versioned_artifact(
                    inner_db,
                    project_id,
                    "composition",
                    patched_comp,
                    parent_version=curr_comp.composition_version,
                )
                new_comp_rec_id = new_comp_rec.id
                last_comp_ver = new_comp_rec.version

            out_mp4 = storage.renders_dir(project_id) / f"final_v{last_comp_ver}.mp4"
            proxy_mp4 = storage.proxies_dir(project_id) / f"final_v{last_comp_ver}_proxy.mp4"
            render_stats = render_composition(
                a_roll_path,
                patched_comp,
                out_mp4,
                registry=registry,
                visual_analysis=visual_analysis,
                stitched_transcript=stitched_transcript,
                proxy_path=proxy_mp4,
                apply_placement_solver=False,
                subtitles_enabled=subtitles_enabled,
                subtitle_mode=subtitle_mode,
            )
            with SessionLocal() as inner_db:
                delivery = _deliver_qa_render_to_working_folders(
                    inner_db,
                    storage,
                    project_id,
                    out_mp4,
                    master_cut_ver=patched_comp.master_cut_version,
                    stitched_transcript=stitched_transcript,
                    subtitles_enabled=subtitles_enabled,
                    subtitle_mode=subtitle_mode,
                )
                if delivery:
                    render_stats.update(delivery)
                rec = inner_db.get(ArtifactVersion, new_comp_rec_id)
                if rec:
                    rec.metadata_json = json.dumps(render_stats)
                proj = inner_db.get(Project, project_id)
                if proj:
                    proj.status = f"qa_refined_v{last_comp_ver}"
                inner_db.commit()

            curr_comp = patched_comp
            curr_video = proxy_mp4 if proxy_mp4.is_file() else out_mp4

        return {
            "mode": body.mode,
            "iterations_run": iterations_run,
            "latest_qa_report_version": last_report_ver,
            "latest_composition_version": last_comp_ver,
        }

    job = task_queue.submit(project_id=project_id, job_type=f"qa_{body.mode}", runner=_run_qa)
    return JobOut.model_validate(job)


@router.post("/review-selected", response_model=JobOut, status_code=status.HTTP_202_ACCEPTED)
async def run_qa_review_for_selected_shorts(
    project_id: str,
    body: QAReviewRequest,
    db: Session = Depends(get_db),
):
    """Run Multimodal QA Critic (and optional Auto-Refine) across ALL selected rendered Shorts in one batch job."""
    project = db.get(Project, project_id)
    if not project:
        raise HTTPException(status_code=404, detail="Project not found")

    storage = StorageManager()
    all_stitched = _list_all_stitched_shorts(db, project_id)
    if body.target_short_ids:
        chosen_set = set(body.target_short_ids)
        targets = [t for t in all_stitched if t["short_id"] in chosen_set]
    else:
        targets = storage.resolve_selected_stitched_shorts(db, project_id)
        if not targets:
            targets = all_stitched
    if not targets:
        raise HTTPException(status_code=400, detail="No matching rendered Shorts selected for QA review.")

    subtitles_enabled = bool(getattr(project, "subtitles_enabled", True))
    subtitle_mode = getattr(project, "subtitle_mode", "english_clause") or "english_clause"
    settings = get_settings()
    max_iters = min(body.max_iterations, max(1, settings.max_auto_refine_iterations))

    def _run_batch_qa(on_progress: ProgressCallback) -> dict:
        registry = get_effect_registry()
        total = len(targets)
        reviewed = 0

        for idx, item in enumerate(targets):
            mc_ver = int(item["master_cut_version"])
            title = item["title"]
            base_p = idx / float(total)
            span_p = 1.0 / float(total)

            with SessionLocal() as inner_db:
                loaded_comp = storage.load_artifact_for_master_cut(inner_db, project_id, "composition", mc_ver)
                if not loaded_comp:
                    continue
                comp_rec, comp_data = loaded_comp
                comp_meta = json.loads(comp_rec.metadata_json) if comp_rec.metadata_json else {}
                master_rendered = Path(comp_meta.get("output_path") or comp_meta.get("proxy_path") or "")
                rendered_path = storage.ensure_short_ai_proxy(
                    project_id, comp_meta.get("proxy_path"), master_rendered, f"final_v{comp_rec.version}"
                )
                if not rendered_path.is_file():
                    continue
                curr_comp = CompositionDocument.model_validate(comp_data)
                a_roll_path = _resolve_a_roll_path(inner_db, storage, project_id, mc_ver)
                loaded_st = storage.load_artifact_json(inner_db, project_id, "stitched_transcript", version=mc_ver)
                st_doc = TranscriptDocument.model_validate(loaded_st[1]) if loaded_st else None
                loaded_va = storage.load_artifact_for_master_cut(
                    inner_db, project_id, "visual_analysis", mc_ver, field_name="a_roll_version"
                )
                va = VisualAnalysisDocument.model_validate(loaded_va[1]) if loaded_va else None

            duration = probe_media(a_roll_path).duration_sec
            curr_video = rendered_path
            loops = max_iters if body.mode == "auto_refine" else 1

            for it in range(1, loops + 1):
                on_progress(
                    round(base_p + span_p * (0.2 + 0.6 * (it - 1) / max(loops, 1)), 3),
                    f"[{idx + 1}/{total}] QA Critic reviewing {title} (pass {it}/{loops})...",
                )
                report = evaluate_rendered_video(
                    rendered_video_path=curr_video,
                    composition=curr_comp,
                    stitched_transcript=st_doc,
                    iteration=it,
                )
                with SessionLocal() as inner_db:
                    storage.save_versioned_artifact(inner_db, project_id, "qa_report", report)

                if body.mode == "review" or report.approved_as_is or not report.patches:
                    break

                with SessionLocal() as inner_db:
                    prev_any = storage.load_artifact_json(inner_db, project_id, "composition")
                    next_ver = (prev_any[0].version + 1) if prev_any else (curr_comp.composition_version + 1)

                patched_comp, applied, _ = apply_qa_patches(
                    curr_comp,
                    report.patches,
                    registry=registry,
                    total_duration_sec=duration,
                    next_version=next_ver,
                )
                if not applied:
                    break

                with SessionLocal() as inner_db:
                    new_rec = storage.save_versioned_artifact(
                        inner_db,
                        project_id,
                        "composition",
                        patched_comp,
                        parent_version=curr_comp.composition_version,
                    )
                    new_rec_id = new_rec.id
                    new_ver = new_rec.version

                out_mp4 = storage.renders_dir(project_id) / f"final_v{new_ver}.mp4"
                proxy_mp4 = storage.proxies_dir(project_id) / f"final_v{new_ver}_proxy.mp4"
                r_stats = render_composition(
                    a_roll_path,
                    patched_comp,
                    out_mp4,
                    registry=registry,
                    visual_analysis=va,
                    stitched_transcript=st_doc,
                    proxy_path=proxy_mp4,
                    apply_placement_solver=False,
                    subtitles_enabled=subtitles_enabled,
                    subtitle_mode=subtitle_mode,
                )
                with SessionLocal() as inner_db:
                    delivery = _deliver_qa_render_to_working_folders(
                        inner_db,
                        storage,
                        project_id,
                        out_mp4,
                        master_cut_ver=mc_ver,
                        stitched_transcript=st_doc,
                        subtitles_enabled=subtitles_enabled,
                        subtitle_mode=subtitle_mode,
                        title_hint=title,
                        index_hint=int(item.get("index") or (idx + 1)),
                    )
                    if delivery:
                        r_stats.update(delivery)
                    rec_u = inner_db.get(ArtifactVersion, new_rec_id)
                    if rec_u:
                        rec_u.metadata_json = json.dumps(r_stats)
                    inner_db.commit()
                curr_comp = patched_comp
                curr_video = proxy_mp4 if proxy_mp4.is_file() else out_mp4

            reviewed += 1

        on_progress(0.99, f"QA review completed across {reviewed} selected Short(s)!")
        return {"reviewed_shorts_count": reviewed}

    job = task_queue.submit(project_id=project_id, job_type=f"qa_batch_{body.mode}", runner=_run_batch_qa)
    return JobOut.model_validate(job)


@router.post("/apply-patches", response_model=JobOut, status_code=status.HTTP_202_ACCEPTED)
async def apply_selected_qa_patches(project_id: str, body: ApplyPatchesRequest, db: Session = Depends(get_db)):
    project = db.get(Project, project_id)
    if not project:
        raise HTTPException(status_code=404, detail="Project not found")

    storage = StorageManager()
    loaded_rep = storage.load_artifact_json(db, project_id, "qa_report", version=body.qa_report_version)
    if not loaded_rep:
        raise HTTPException(status_code=404, detail="QA report not found")
    report = QACritiqueReport.model_validate(loaded_rep[1])

    loaded_comp = storage.load_artifact_json(db, project_id, "composition", version=report.composition_version_reviewed)
    if not loaded_comp:
        loaded_comp = storage.load_artifact_json(db, project_id, "composition")
    if not loaded_comp:
        raise HTTPException(status_code=404, detail="Target composition not found")
    base_comp = CompositionDocument.model_validate(loaded_comp[1])

    a_roll_path = _resolve_a_roll_path(db, storage, project_id, base_comp.master_cut_version)
    loaded_st = storage.load_artifact_json(db, project_id, "stitched_transcript", version=base_comp.master_cut_version)
    if not loaded_st:
        loaded_st = storage.load_artifact_json(db, project_id, "stitched_transcript")
    stitched_transcript = TranscriptDocument.model_validate(loaded_st[1]) if loaded_st else None
    loaded_va = storage.load_artifact_for_master_cut(
        db, project_id, "visual_analysis", base_comp.master_cut_version, field_name="a_roll_version"
    )
    if not loaded_va:
        loaded_va = storage.load_artifact_json(db, project_id, "visual_analysis")
    visual_analysis = VisualAnalysisDocument.model_validate(loaded_va[1]) if loaded_va else None
    subtitles_enabled = bool(getattr(project, "subtitles_enabled", True))
    subtitle_mode = getattr(project, "subtitle_mode", "english_clause") or "english_clause"

    def _apply_and_render(on_progress: ProgressCallback) -> dict:
        registry = get_effect_registry()
        duration = probe_media(a_roll_path).duration_sec
        on_progress(0.15, f"Applying {len(body.selected_patch_ids)} approved QA patch(es)...")

        with SessionLocal() as inner_db:
            prev = storage.load_artifact_json(inner_db, project_id, "composition")
            next_ver = (prev[0].version + 1) if prev else (base_comp.composition_version + 1)

        patched, applied, rejected = apply_qa_patches(
            base_comp,
            report.patches,
            registry=registry,
            selected_patch_ids=body.selected_patch_ids,
            total_duration_sec=duration,
            next_version=next_ver,
        )
        if not applied:
            raise ValueError("No selected patches could be applied cleanly: " + "; ".join(rejected))

        with SessionLocal() as inner_db:
            comp_rec = storage.save_versioned_artifact(
                inner_db, project_id, "composition", patched, parent_version=base_comp.composition_version
            )
            comp_rec_id = comp_rec.id
            comp_ver = comp_rec.version

        render_stats: dict = {}
        if body.auto_render:
            on_progress(0.35, f"Re-rendering final_v{comp_ver}.mp4 with approved QA fixes...")
            out_mp4 = storage.renders_dir(project_id) / f"final_v{comp_ver}.mp4"
            proxy_mp4 = storage.proxies_dir(project_id) / f"final_v{comp_ver}_proxy.mp4"
            render_stats = render_composition(
                a_roll_path,
                patched,
                out_mp4,
                registry=registry,
                visual_analysis=visual_analysis,
                stitched_transcript=stitched_transcript,
                proxy_path=proxy_mp4,
                apply_placement_solver=False,
                subtitles_enabled=subtitles_enabled,
                subtitle_mode=subtitle_mode,
                on_progress=on_progress,
            )
            with SessionLocal() as inner_db:
                delivery = _deliver_qa_render_to_working_folders(
                    inner_db,
                    storage,
                    project_id,
                    out_mp4,
                    master_cut_ver=patched.master_cut_version,
                    stitched_transcript=stitched_transcript,
                    subtitles_enabled=subtitles_enabled,
                    subtitle_mode=subtitle_mode,
                )
                if delivery:
                    render_stats.update(delivery)
                rec = inner_db.get(ArtifactVersion, comp_rec_id)
                if rec:
                    rec.metadata_json = json.dumps(render_stats)
                proj = inner_db.get(Project, project_id)
                if proj:
                    proj.status = f"qa_patched_v{comp_ver}"
                inner_db.commit()

        return {
            "new_composition_version": comp_ver,
            "applied_patch_ids": applied,
            "rejected_patches": rejected,
            **render_stats,
        }

    job = task_queue.submit(project_id=project_id, job_type="qa_apply_patches", runner=_apply_and_render)
    return JobOut.model_validate(job)


@router.get("/reports")
def list_qa_reports_and_renders(project_id: str, db: Session = Depends(get_db)):
    project = db.get(Project, project_id)
    active_sid = getattr(project, "active_short_id", None) if project else None
    storage = StorageManager()
    active_edl = storage.load_active_master_cut(db, project_id)
    active_mc_ver = active_edl[0].version if active_edl else None

    raw_assets = list(
        db.scalars(select(MediaAsset).where(MediaAsset.project_id == project_id)).all()
    )
    export_folders: dict[str, str] | None = None
    if project:
        folders = resolve_project_delivery_folders(project, raw_assets, storage)
        export_folders = {
            "working_dir": str(folders["working_dir"]),
            "final_edited_folder": str(folders["final_edited_dir"]),
            "ai_check_under_20mb_folder": str(folders["ai_check_dir"]),
            "davinci_exports_folder": str(folders["davinci_exports_dir"]),
        }

    # Pre-load all QA reports once so we can attach latest QA score & issue counts per Short AND per version!
    rep_rows = db.scalars(
        select(ArtifactVersion)
        .where(ArtifactVersion.project_id == project_id, ArtifactVersion.artifact_type == "qa_report")
        .order_by(ArtifactVersion.version.desc())
    ).all()
    parsed_reports: list[tuple[int, QACritiqueReport]] = []
    latest_report_by_comp_ver: dict[int, QACritiqueReport] = {}
    for row in rep_rows:
        try:
            data = json.loads(Path(row.file_path).read_text(encoding="utf-8"))
            rep_obj = QACritiqueReport.model_validate(data)
            parsed_reports.append((row.version, rep_obj))
            if rep_obj.composition_version_reviewed not in latest_report_by_comp_ver:
                latest_report_by_comp_ver[rep_obj.composition_version_reviewed] = rep_obj
        except Exception:  # noqa: BLE001
            continue

    # Pre-load all compositions once (oldest -> newest) and map by master_cut_version
    comp_rows = db.scalars(
        select(ArtifactVersion)
        .where(ArtifactVersion.project_id == project_id, ArtifactVersion.artifact_type == "composition")
        .order_by(ArtifactVersion.version.asc())
    ).all()
    comps_by_mc: dict[int, list[tuple[ArtifactVersion, dict[str, Any]]]] = {}
    all_rendered_mc_order: list[int] = []
    for row in comp_rows:
        try:
            c_data = json.loads(Path(row.file_path).read_text(encoding="utf-8"))
            mc_v = int(c_data.get("master_cut_version") or 0)
        except Exception:  # noqa: BLE001
            continue
        meta = json.loads(row.metadata_json) if row.metadata_json else {}
        comps_by_mc.setdefault(mc_v, []).append((row, meta))
        if meta.get("output_path") or meta.get("proxy_path"):
            all_rendered_mc_order.append(mc_v)

    # Determine which master_cut_version to display:
    # Prefer the active Short if rendered; otherwise fall back to the newest rendered Short.
    effective_mc_ver = active_mc_ver
    active_has_render = any(
        (m.get("output_path") or m.get("proxy_path"))
        for _, m in comps_by_mc.get(int(active_mc_ver or -1), [])
    )
    if (effective_mc_ver is None or not active_has_render) and all_rendered_mc_order:
        effective_mc_ver = all_rendered_mc_order[-1]

    # Build rendered candidate Shorts list across ALL stitched Shorts (never hide a rendered Short!)
    all_stitched = _list_all_stitched_shorts(db, project_id)
    candidate_shorts = []
    viewed_short_id: str | None = active_sid
    viewed_short_title: str | None = None
    for item in all_stitched:
        mc_v = int(item["master_cut_version"])
        mc_comps = comps_by_mc.get(mc_v, [])
        rendered_mc_comps = [
            (r, m) for r, m in mc_comps if (m.get("output_path") or m.get("proxy_path"))
        ]
        if not rendered_mc_comps:
            continue
        c_rec, c_meta = rendered_mc_comps[-1]
        # Find newest QA report across ANY composition version belonging to this Short
        mc_comp_vers = {r.version for r, _ in mc_comps}
        short_latest_rep = next(
            (rep for _, rep in parsed_reports if rep.composition_version_reviewed in mc_comp_vers),
            None,
        )
        is_viewed = effective_mc_ver is not None and mc_v == effective_mc_ver
        if is_viewed:
            viewed_short_id = item["short_id"]
            viewed_short_title = item["title"]
        candidate_shorts.append(
            {
                "short_id": item["short_id"],
                "title": item["title"],
                "master_cut_version": mc_v,
                "is_active": is_viewed,
                "composition_version": c_rec.version,
                "rendered_proxy_url": storage.to_media_url(c_meta.get("proxy_path") or c_meta.get("output_path")),
                "final_path": c_meta.get("final_path"),
                "final_mb": c_meta.get("final_mb"),
                "ai_check_path": c_meta.get("ai_check_path"),
                "ai_check_mb": c_meta.get("ai_check_mb"),
                "render_quality": c_meta.get("render_quality"),
                "target_hq_quality": c_meta.get("target_hq_quality"),
                "awaiting_hq_upgrade": bool(c_meta.get("awaiting_hq_upgrade", False)),
                "latest_qa_score": round(float(short_latest_rep.scores.overall), 1) if short_latest_rep else None,
                "latest_qa_issues_count": len(short_latest_rep.issues) if short_latest_rep else None,
            }
        )

    rendered_versions = []
    allowed_comp_versions: set[int] = set()
    target_comp_entries = (
        comps_by_mc.get(int(effective_mc_ver), [])
        if effective_mc_ver is not None
        else [entry for entries in comps_by_mc.values() for entry in entries]
    )
    for row, meta in target_comp_entries:
        allowed_comp_versions.add(row.version)
        if meta.get("output_path") or meta.get("proxy_path"):
            rendered_versions.append(
                {
                    "composition_version": row.version,
                    "rendered_url": storage.to_media_url(meta.get("output_path")),
                    "rendered_proxy_url": storage.to_media_url(meta.get("proxy_path")),
                    "event_count": meta.get("event_count"),
                    "final_path": meta.get("final_path"),
                    "final_mb": meta.get("final_mb"),
                    "ai_check_path": meta.get("ai_check_path"),
                    "ai_check_mb": meta.get("ai_check_mb"),
                    "render_quality": meta.get("render_quality"),
                    "target_hq_quality": meta.get("target_hq_quality"),
                    "awaiting_hq_upgrade": bool(meta.get("awaiting_hq_upgrade", False)),
                }
            )

    reports = []
    for rep_ver, rep_obj in parsed_reports:
        if effective_mc_ver is not None and rep_obj.composition_version_reviewed not in allowed_comp_versions:
            continue
        reports.append({"version": rep_ver, "report": rep_obj})

    return {
        "reports": reports,
        "rendered_versions": rendered_versions,
        "candidate_shorts": candidate_shorts,
        "viewed_short_id": viewed_short_id,
        "viewed_short_title": viewed_short_title,
        "export_folders": export_folders,
    }


@router.post("/export-all-to-folders")
def export_all_rendered_to_working_folders(project_id: str, db: Session = Depends(get_db)):
    """Export ALL rendered videos in this project into `Final_Edited_Videos/` and `<20MB` `AI_Check_Under_20MB/`."""
    project = db.get(Project, project_id)
    if not project:
        raise HTTPException(status_code=404, detail="Project not found")

    storage = StorageManager()
    raw_assets = list(
        db.scalars(select(MediaAsset).where(MediaAsset.project_id == project_id)).all()
    )
    folders = resolve_project_delivery_folders(project, raw_assets, storage)
    subtitles_enabled = bool(getattr(project, "subtitles_enabled", True))
    subtitle_mode = getattr(project, "subtitle_mode", "english_clause") or "english_clause"

    all_stitched = _list_all_stitched_shorts(db, project_id)
    exported_items: list[dict[str, Any]] = []

    if all_stitched:
        for item in all_stitched:
            mc_v = int(item["master_cut_version"])
            loaded_c = storage.load_artifact_for_master_cut(db, project_id, "composition", mc_v)
            if not loaded_c:
                continue
            c_rec, _ = loaded_c
            c_meta = json.loads(c_rec.metadata_json) if c_rec.metadata_json else {}
            out_path = Path(c_meta.get("output_path") or c_meta.get("proxy_path") or "")
            if not out_path.is_file():
                continue
            loaded_st = storage.load_artifact_json(db, project_id, "stitched_transcript", version=mc_v)
            st_doc = TranscriptDocument.model_validate(loaded_st[1]) if loaded_st else None
            delivery = deliver_rendered_video_to_working_folders(
                out_path,
                title=item["title"],
                index=int(item["index"]),
                working_dir=folders["working_dir"],
                stitched_transcript=st_doc,
                subtitles_enabled=subtitles_enabled,
                subtitle_mode=subtitle_mode,
            )
            c_meta.update(delivery)
            c_rec.metadata_json = json.dumps(c_meta)
            exported_items.append(
                {
                    "short_id": item["short_id"],
                    "title": item["title"],
                    "composition_version": c_rec.version,
                    "final_path": delivery["final_path"],
                    "final_mb": delivery["final_mb"],
                    "ai_check_path": delivery["ai_check_path"],
                    "ai_check_mb": delivery["ai_check_mb"],
                }
            )
    else:
        latest = _find_latest_rendered_composition(db, storage, project_id)
        if latest:
            c_rec, c_data = latest
            c_meta = json.loads(c_rec.metadata_json) if c_rec.metadata_json else {}
            out_path = Path(c_meta.get("output_path") or c_meta.get("proxy_path") or "")
            if out_path.is_file():
                mc_v = int(c_data.get("master_cut_version") or 1)
                loaded_st = storage.load_artifact_json(db, project_id, "stitched_transcript", version=mc_v)
                if not loaded_st:
                    loaded_st = storage.load_artifact_json(db, project_id, "stitched_transcript")
                st_doc = TranscriptDocument.model_validate(loaded_st[1]) if loaded_st else None
                delivery = deliver_rendered_video_to_working_folders(
                    out_path,
                    title=project.name or out_path.stem,
                    index=1,
                    working_dir=folders["working_dir"],
                    stitched_transcript=st_doc,
                    subtitles_enabled=subtitles_enabled,
                    subtitle_mode=subtitle_mode,
                )
                c_meta.update(delivery)
                c_rec.metadata_json = json.dumps(c_meta)
                exported_items.append(
                    {
                        "short_id": "main",
                        "title": project.name or out_path.stem,
                        "composition_version": c_rec.version,
                        "final_path": delivery["final_path"],
                        "final_mb": delivery["final_mb"],
                        "ai_check_path": delivery["ai_check_path"],
                        "ai_check_mb": delivery["ai_check_mb"],
                    }
                )

    db.commit()
    if not exported_items:
        raise HTTPException(status_code=400, detail="No rendered videos found in this project to export yet.")

    return {
        "exported_count": len(exported_items),
        "final_edited_folder": str(folders["final_edited_dir"]),
        "ai_check_under_20mb_folder": str(folders["ai_check_dir"]),
        "items": exported_items,
    }


@router.get("/pre-render/latest")
def get_latest_pre_render_visual_qa(project_id: str, db: Session = Depends(get_db)):
    """Return the latest Pre-Render 2-Layer Visual QA report (per-edit feedback + Before/After contact sheets)."""
    project = db.get(Project, project_id)
    if not project:
        raise HTTPException(status_code=404, detail="Project not found")
    storage = StorageManager()
    loaded = storage.load_artifact_json(db, project_id, "pre_render_visual_qa")
    if not loaded:
        return {"project_id": project_id, "version": None, "report": None}
    rec, data = loaded
    if isinstance(data, dict):
        if data.get("before_sheet_path") and not data.get("before_sheet_url"):
            data["before_sheet_url"] = storage.to_media_url(data["before_sheet_path"])
        if data.get("after_sheet_path") and not data.get("after_sheet_url"):
            data["after_sheet_url"] = storage.to_media_url(data["after_sheet_path"])
    return {"project_id": project_id, "version": rec.version, "report": data}
