"""Per-Clip Deep Visual & Speech Intelligence + Reference Image/Video Upload APIs."""

from __future__ import annotations

import shutil
import uuid
from pathlib import Path

from fastapi import APIRouter, Depends, File, HTTPException, UploadFile, status
from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.queue import ProgressCallback, task_queue
from app.core.storage import StorageManager, sanitize_filename
from app.db.database import SessionLocal, get_db
from app.db.models import MediaAsset, Project
from app.schemas.clip_intelligence import ClipIntelligenceDocument, ProjectClipIntelligenceSummary
from app.schemas.media import JobOut
from app.schemas.transcript import TranscriptDocument
from app.services.clip_intelligence import (
    ensure_project_clip_intelligence,
    query_and_enrich_clip_intelligence,
)

router = APIRouter(prefix="/api/projects/{project_id}", tags=["intelligence"])


class AnalyzeClipIntelRequest(BaseModel):
    force_refresh: bool = False


class QueryClipIntelRequest(BaseModel):
    query: str = Field(..., min_length=2, max_length=600)


@router.get("/intelligence", response_model=ProjectClipIntelligenceSummary)
def get_project_clip_intelligence(project_id: str, db: Session = Depends(get_db)):
    project = db.get(Project, project_id)
    if not project:
        raise HTTPException(status_code=404, detail="Project not found")

    storage = StorageManager()
    intel_root = storage.clip_intel_dir(project_id)
    index_json = intel_root / "project_intel_index.json"
    docs: list[ClipIntelligenceDocument] = []
    if index_json.is_file():
        import json

        try:
            raw_list = json.loads(index_json.read_text(encoding="utf-8"))
            docs = [ClipIntelligenceDocument.model_validate(item) for item in raw_list]
        except Exception:  # noqa: BLE001
            docs = []

    return ProjectClipIntelligenceSummary(
        project_id=project_id,
        intel_folder=str(intel_root),
        master_index_txt_path=str(intel_root / "project_intel_index.txt"),
        clips=docs,
    )


@router.post("/intelligence/analyze", response_model=JobOut, status_code=status.HTTP_202_ACCEPTED)
async def start_clip_intelligence_scan(
    project_id: str,
    body: AnalyzeClipIntelRequest | None = None,
    db: Session = Depends(get_db),
):
    project = db.get(Project, project_id)
    if not project:
        raise HTTPException(status_code=404, detail="Project not found")

    storage = StorageManager()
    force = bool(body.force_refresh) if body else False

    def _run_intel(on_progress: ProgressCallback) -> dict:
        with SessionLocal() as inner_db:
            assets = inner_db.scalars(select(MediaAsset).where(MediaAsset.project_id == project_id)).all()
            loaded_tr = storage.load_artifact_json(inner_db, project_id, "transcript")
            tr_doc = TranscriptDocument.model_validate(loaded_tr[1]) if loaded_tr else None

        summary = ensure_project_clip_intelligence(
            project_id=project_id,
            assets=list(assets),
            transcript=tr_doc,
            storage=storage,
            force_refresh=force,
            on_progress=on_progress,
        )
        return {
            "indexed_clips": len(summary.clips),
            "intel_folder": summary.intel_folder,
            "master_index_txt_path": summary.master_index_txt_path,
        }

    job = task_queue.submit(project_id=project_id, job_type="clip_intelligence", runner=_run_intel)
    return JobOut.model_validate(job)


@router.post("/intelligence/query")
def query_clip_intelligence_endpoint(
    project_id: str,
    body: QueryClipIntelRequest,
    db: Session = Depends(get_db),
):
    project = db.get(Project, project_id)
    if not project:
        raise HTTPException(status_code=404, detail="Project not found")

    storage = StorageManager()
    assets = db.scalars(select(MediaAsset).where(MediaAsset.project_id == project_id)).all()
    loaded_tr = storage.load_artifact_json(db, project_id, "transcript")
    tr_doc = TranscriptDocument.model_validate(loaded_tr[1]) if loaded_tr else None

    return query_and_enrich_clip_intelligence(
        project_id=project_id,
        query=body.query,
        assets=list(assets),
        transcript=tr_doc,
        storage=storage,
    )


@router.post("/references/upload")
async def upload_style_or_edit_reference(
    project_id: str,
    file: UploadFile = File(...),
    db: Session = Depends(get_db),
):
    """Upload a reference image or video clip (saved inside `_ai_studio_data/<proj>/references/`) for AI prompts."""
    project = db.get(Project, project_id)
    if not project:
        raise HTTPException(status_code=404, detail="Project not found")

    storage = StorageManager()
    ref_dir = storage.references_dir(project_id)
    safe_name = sanitize_filename(file.filename or "reference.png")
    ref_id = f"ref_{uuid.uuid4().hex[:8]}"
    dest = ref_dir / f"{ref_id}_{safe_name}"

    with dest.open("wb") as out_f:
        shutil.copyfileobj(file.file, out_f, length=1024 * 1024)

    ext = Path(safe_name).suffix.lower()
    mime = "video/mp4" if ext in (".mp4", ".mov", ".webm", ".mkv") else "image/jpeg"
    if ext == ".png":
        mime = "image/png"
    elif ext == ".webp":
        mime = "image/webp"

    return {
        "reference_id": ref_id,
        "filename": safe_name,
        "file_path": str(dest),
        "mime_type": mime,
        "preview_url": storage.to_media_url(dest),
    }


class ScanFoldersRequest(BaseModel):
    force_refresh: bool = False
    export_working_brolls: bool = True


@router.post("/folders/scan", response_model=JobOut, status_code=status.HTTP_202_ACCEPTED)
async def scan_project_folders_vault(
    project_id: str,
    body: ScanFoldersRequest | None = None,
    db: Session = Depends(get_db),
):
    """Incrementally analyze ONLY new videos in Working, Shared B-Roll, & Comedy Memes folders."""
    project = db.get(Project, project_id)
    if not project:
        raise HTTPException(status_code=404, detail="Project not found")

    ws_raw = getattr(project, "workspace_dir", None)
    working_dir = (
        Path(ws_raw).parent.parent
        if ws_raw and Path(ws_raw).parent.name == "_ai_studio_data"
        else (Path(ws_raw).parent if ws_raw else None)
    )
    broll_dir = Path(project.broll_folder_path) if getattr(project, "broll_folder_path", None) else None
    memes_dir = Path(project.comedy_memes_folder_path) if getattr(project, "comedy_memes_folder_path", None) else None
    force = bool(body.force_refresh) if body else False
    do_export = bool(body.export_working_brolls) if body else True

    def _run_scan(on_progress: ProgressCallback) -> dict:
        from app.services.folder_vault import export_working_brolls_to_shared_folder, scan_and_index_folder

        out: dict[str, object] = {"working": None, "broll": None, "comedy_memes": None, "exported_brolls": None}
        work_idx = None
        if working_dir and working_dir.is_dir():
            on_progress(0.08, f"Scanning Working Folder & Stage-1 pre-triage: {working_dir.name}...")
            work_idx = scan_and_index_folder(
                working_dir,
                category="working",
                project_id=project_id,
                force_refresh=force,
                on_progress=lambda p, m: on_progress(round(0.08 + 0.34 * p, 3), m),
            )
            # Auto-link newly scanned Working clips directly into the project's MediaAsset table (zero-copy!)
            auto_linked = 0
            if work_idx.clips:
                from sqlalchemy import func as sa_func

                from app.core.ffmpeg_utils import probe_media

                with SessionLocal() as inner_db:
                    existing_paths = {
                        str(Path(a.original_path).resolve()).lower()
                        for a in inner_db.scalars(select(MediaAsset).where(MediaAsset.project_id == project_id)).all()
                        if a.original_path
                    }
                    next_order = (
                        inner_db.scalar(select(sa_func.count(MediaAsset.id)).where(MediaAsset.project_id == project_id))
                        or 0
                    )
                    for clip in work_idx.clips:
                        fp = Path(clip.file_path)
                        if not fp.is_file():
                            continue
                        norm_fp = str(fp.resolve()).lower()
                        if norm_fp in existing_paths:
                            continue
                        try:
                            pr = probe_media(fp)
                            fps_val = pr.fps
                            sr_val = pr.sample_rate
                            ch_val = pr.channels
                        except Exception:  # noqa: BLE001
                            fps_val, sr_val, ch_val = 30.0, 48000, 2
                        role = "user_b_roll" if clip.triage_bucket == "pure_broll_silent" else "raw_video"
                        inner_db.add(
                            MediaAsset(
                                project_id=project_id,
                                role=role,
                                filename=fp.name,
                                original_path=str(fp.resolve()),
                                proxy_path=None,
                                duration_sec=clip.duration_sec,
                                width=clip.width or 1080,
                                height=clip.height or 1920,
                                fps=fps_val,
                                sample_rate=sr_val,
                                channels=ch_val,
                                has_audio=clip.has_audio,
                                order_index=next_order,
                            )
                        )
                        existing_paths.add(norm_fp)
                        next_order += 1
                        auto_linked += 1
                    if auto_linked > 0:
                        proj_row = inner_db.get(Project, project_id)
                        if proj_row and proj_row.status == "created":
                            proj_row.status = "media_uploaded"
                        inner_db.commit()

            out["working"] = {
                "folder": str(working_dir),
                "total": work_idx.total_clips,
                "new": work_idx.newly_analyzed_count,
                "cached": work_idx.cached_skipped_count,
                "dialogue": work_idx.dialogue_count,
                "pure_broll": work_idx.pure_broll_count,
                "auto_linked_to_project": auto_linked,
            }

        eff_broll_dir = broll_dir
        if do_export and work_idx is not None and (eff_broll_dir is None or not eff_broll_dir.is_dir()):
            if working_dir and working_dir.is_dir():
                eff_broll_dir = (working_dir / "B-Roll_Highlights").resolve()
                eff_broll_dir.mkdir(parents=True, exist_ok=True)
                with SessionLocal() as inner_db:
                    proj_row = inner_db.get(Project, project_id)
                    if proj_row and not proj_row.broll_folder_path:
                        proj_row.broll_folder_path = str(eff_broll_dir)
                        inner_db.commit()

        if eff_broll_dir and eff_broll_dir.is_dir():
            on_progress(0.42, f"Scanning Shared B-Roll Folder: {eff_broll_dir.name}...")
            br_idx = scan_and_index_folder(
                eff_broll_dir,
                category="broll",
                project_id=project_id,
                force_refresh=force,
                on_progress=lambda p, m: on_progress(round(0.42 + 0.14 * p, 3), m),
            )
            if do_export and work_idx is not None:
                on_progress(
                    0.56,
                    "AI Video Segregator watching raw footage & cutting B-roll highlights into Shared B-Roll Folder...",
                )
                out["exported_brolls"] = export_working_brolls_to_shared_folder(
                    work_idx,
                    eff_broll_dir,
                    project_id=project_id,
                    faces_folder=getattr(project, "faces_folder_path", None),
                    extract_from_long_videos=True,
                    force_refresh=force,
                    on_progress=lambda p, m: on_progress(round(0.56 + 0.24 * p, 3), m),
                )
            out["broll"] = {
                "folder": str(eff_broll_dir),
                "total": (
                    out["exported_brolls"]["shared_broll_total"]
                    if isinstance(out.get("exported_brolls"), dict)
                    else br_idx.total_clips
                ),
                "new": br_idx.newly_analyzed_count,
                "cached": br_idx.cached_skipped_count,
            }

        if memes_dir and memes_dir.is_dir():
            on_progress(0.76, f"Scanning Comedy Memes Folder: {memes_dir.name}...")
            mm_idx = scan_and_index_folder(
                memes_dir,
                category="comedy_memes",
                project_id=project_id,
                force_refresh=force,
                on_progress=lambda p, m: on_progress(round(0.76 + 0.22 * p, 3), m),
            )
            out["comedy_memes"] = {
                "folder": str(memes_dir),
                "total": mm_idx.total_clips,
                "new": mm_idx.newly_analyzed_count,
                "cached": mm_idx.cached_skipped_count,
            }

        on_progress(1.0, "Folder Intelligence Vaults synced!")
        return out

    job = task_queue.submit(project_id=project_id, job_type="scan_folders", runner=_run_scan)
    return JobOut.model_validate(job)


@router.get("/folders/catalog")
def get_project_folders_catalog(project_id: str, db: Session = Depends(get_db)):
    """Return indexed Working triage + Shared B-Roll + Comedy Memes catalog with thumbnail & media URLs."""
    from app.services.folder_vault import load_folder_vault_index

    project = db.get(Project, project_id)
    if not project:
        raise HTTPException(status_code=404, detail="Project not found")

    storage = StorageManager()
    ws_raw = getattr(project, "workspace_dir", None)
    working_dir = (
        Path(ws_raw).parent.parent
        if ws_raw and Path(ws_raw).parent.name == "_ai_studio_data"
        else (Path(ws_raw).parent if ws_raw else None)
    )
    broll_dir = Path(project.broll_folder_path) if getattr(project, "broll_folder_path", None) else None
    memes_dir = Path(project.comedy_memes_folder_path) if getattr(project, "comedy_memes_folder_path", None) else None

    def _serialize(idx_obj):
        if not idx_obj:
            return None
        return {
            "folder_path": idx_obj.folder_path,
            "folder_category": idx_obj.folder_category,
            "intel_dir": idx_obj.intel_dir,
            "total_clips": idx_obj.total_clips,
            "dialogue_count": idx_obj.dialogue_count,
            "pure_broll_count": idx_obj.pure_broll_count,
            "comedy_meme_count": idx_obj.comedy_meme_count,
            "clips": [
                {
                    **c.model_dump(mode="json"),
                    "media_url": storage.to_media_url(c.file_path),
                    "thumbnail_url": storage.to_media_url(c.thumbnail_path) if c.thumbnail_path else None,
                }
                for c in idx_obj.clips
            ],
        }

    return {
        "working": _serialize(load_folder_vault_index(working_dir)),
        "broll": _serialize(load_folder_vault_index(broll_dir)),
        "comedy_memes": _serialize(load_folder_vault_index(memes_dir)),
    }


def _resolve_project_working_and_broll_dirs(project: Project) -> tuple[Path | None, Path | None]:
    ws_raw = getattr(project, "workspace_dir", None)
    working_dir = (
        Path(ws_raw).parent.parent
        if ws_raw and Path(ws_raw).parent.name == "_ai_studio_data"
        else (Path(ws_raw).parent if ws_raw else None)
    )
    broll_dir = Path(project.broll_folder_path) if getattr(project, "broll_folder_path", None) else None
    return working_dir, broll_dir


class DeleteBRollLibraryRequest(BaseModel):
    file_paths: list[str] = Field(..., min_length=1)


class IndexExistingBRollRequest(BaseModel):
    force_refresh: bool = False


class UpdateBRollItemRequest(BaseModel):
    file_path: str
    prompt: str = ""
    spoken_transcript: str = ""
    tags: list[str] = Field(default_factory=list)


@router.get("/broll-library")
def get_project_broll_library(project_id: str, db: Session = Depends(get_db)):
    """List ALL AI-generated images, AI-generated videos, and B-roll vault clips with metadata & preview URLs."""
    from app.services.broll_library_manager import list_broll_library_items

    project = db.get(Project, project_id)
    if not project:
        raise HTTPException(status_code=404, detail="Project not found")
    working_dir, broll_dir = _resolve_project_working_and_broll_dirs(project)
    return list_broll_library_items(
        working_folder=working_dir,
        broll_folder=broll_dir,
        storage=StorageManager(),
    )


@router.post("/broll-library/delete")
def delete_project_broll_library_items(
    project_id: str,
    body: DeleteBRollLibraryRequest,
    db: Session = Depends(get_db),
):
    """Delete selected B-roll file(s) PLUS all JSON metadata entries, thumbnails, and derived caches."""
    from app.services.broll_library_manager import delete_broll_library_items

    project = db.get(Project, project_id)
    if not project:
        raise HTTPException(status_code=404, detail="Project not found")
    storage = StorageManager()
    working_dir, broll_dir = _resolve_project_working_and_broll_dirs(project)
    return delete_broll_library_items(
        body.file_paths,
        working_folder=working_dir,
        broll_folder=broll_dir,
        cache_dirs=[storage.broll_cache_dir(project_id)],
    )


@router.post("/broll-library/index-existing", response_model=JobOut, status_code=status.HTTP_202_ACCEPTED)
async def index_project_existing_brolls(
    project_id: str,
    body: IndexExistingBRollRequest | None = None,
    db: Session = Depends(get_db),
):
    """Analyze & create reusable prompt/transcript/tag metadata for existing B-roll images, AI videos, & clips."""
    project = db.get(Project, project_id)
    if not project:
        raise HTTPException(status_code=404, detail="Project not found")
    working_dir, broll_dir = _resolve_project_working_and_broll_dirs(project)
    force = bool(body.force_refresh) if body else False
    co_name = str(getattr(project, "company_name", "") or "")
    biz_vert = str(getattr(project, "business_vertical", "") or "")

    def _run_index(on_progress: ProgressCallback) -> dict:
        from app.services.broll_library_manager import index_existing_broll_library

        return index_existing_broll_library(
            working_folder=working_dir,
            broll_folder=broll_dir,
            project_id=project_id,
            company_name=co_name,
            business_vertical=biz_vert,
            force_refresh=force,
            on_progress=on_progress,
        )

    job = task_queue.submit(project_id=project_id, job_type="broll_library_index", runner=_run_index)
    return JobOut.model_validate(job)


@router.patch("/broll-library/item")
def update_project_broll_library_item(
    project_id: str,
    body: UpdateBRollItemRequest,
    db: Session = Depends(get_db),
):
    """Edit reusable prompt, spoken transcript cues, or tags on a kept B-roll asset."""
    from app.services.broll_library_manager import update_broll_library_item_metadata

    project = db.get(Project, project_id)
    if not project:
        raise HTTPException(status_code=404, detail="Project not found")
    working_dir, broll_dir = _resolve_project_working_and_broll_dirs(project)
    try:
        return update_broll_library_item_metadata(
            file_path=body.file_path,
            prompt=body.prompt,
            spoken_transcript=body.spoken_transcript,
            tags=body.tags,
            working_folder=working_dir,
            broll_folder=broll_dir,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
