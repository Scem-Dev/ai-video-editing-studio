"""Stage 1 Media Upload, Proxy Generation, and External Audio Cross-Correlation Sync."""

from __future__ import annotations

import uuid
from pathlib import Path

from fastapi import APIRouter, Depends, File, Form, HTTPException, Query, Request, UploadFile, status
from fastapi.concurrency import run_in_threadpool
from pydantic import BaseModel
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.config import get_settings
from app.core.ffmpeg_utils import FFmpegError, probe_media
from app.core.queue import ProgressCallback, task_queue
from app.core.storage import (
    StorageManager,
    compute_studio_subfolder_inside_original,
    register_project_workspace_dir,
    sanitize_filename,
)
from app.db.database import SessionLocal, get_db
from app.db.models import MediaAsset, Project
from app.schemas.media import AudioSyncRequest, JobOut, MediaAssetOut, MediaRole
from app.schemas.media_pool import MediaPoolDocument
from app.services.ingestion import generate_video_proxy, sync_external_audio_to_video
from app.services.media_indexer import index_project_media_pool
from app.services.speech_splitter import split_or_reuse_video_by_speech_gaps

router = APIRouter(prefix="/api/projects/{project_id}/media", tags=["media"])

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp"}
VIDEO_EXTS = {".mp4", ".mov", ".mkv", ".webm", ".m4v", ".avi"}
AUDIO_EXTS = {".wav", ".mp3", ".m4a", ".aac", ".flac", ".ogg"}


def _serialize_asset(asset: MediaAsset, storage: StorageManager) -> MediaAssetOut:
    out = MediaAssetOut.model_validate(asset)
    out.original_url = storage.to_media_url(asset.original_path)
    out.proxy_url = storage.to_media_url(asset.proxy_path)
    out.synced_url = storage.to_media_url(asset.synced_path)
    return out


class CompleteChunkUploadRequest(BaseModel):
    upload_id: str
    filename: str
    role: MediaRole
    generate_proxy: bool = False


class ImportLocalPathRequest(BaseModel):
    file_path: str | None = None
    file_paths: list[str] | None = None
    role: MediaRole = "raw_video"
    split_on_speech_gaps: bool = False
    max_chunk_sec: float = 45.0
    generate_proxy: bool = False


def _resolve_auto_broll_target(project: Project, fallback_video_path: Path, db: Session) -> Path:
    """Resolve (or auto-create) the Shared B-Roll Folder where AI-segregated highlights will be saved."""
    existing = getattr(project, "broll_folder_path", None)
    if existing and str(existing).strip():
        target = Path(str(existing).strip()).resolve()
        target.mkdir(parents=True, exist_ok=True)
        return target

    ws_raw = getattr(project, "workspace_dir", None)
    if ws_raw:
        ws_p = Path(ws_raw)
        base_parent = ws_p.parent.parent if ws_p.parent.name == "_ai_studio_data" else ws_p.parent
        target = (base_parent / "B-Roll_Highlights").resolve()
    else:
        target = (fallback_video_path.resolve().parent / "B-Roll_Highlights").resolve()
    target.mkdir(parents=True, exist_ok=True)
    project.broll_folder_path = str(target)
    db.commit()
    return target


async def _finalize_uploaded_file(
    *,
    project: Project,
    dest: Path,
    orig_filename: str,
    role: MediaRole,
    generate_proxy: bool,
    storage: StorageManager,
    db: Session,
) -> MediaAssetOut:
    is_image = dest.suffix.lower() in IMAGE_EXTS
    proxy_path: str | None = None
    width: int | None = None
    height: int | None = None
    duration_sec: float | None = None
    fps: float | None = None
    sample_rate: int | None = None
    channels: int | None = None
    has_audio = False

    if role == "cutaway_library" and is_image:
        from PIL import Image

        try:
            with Image.open(dest) as img:
                width, height = img.size
            duration_sec = 3.0
            proxy_path = str(dest)
        except Exception as exc:  # noqa: BLE001
            dest.unlink(missing_ok=True)
            raise HTTPException(status_code=400, detail=f"Invalid image file: {exc}") from exc
    else:
        try:
            info = await run_in_threadpool(probe_media, dest)
        except (FFmpegError, FileNotFoundError) as exc:
            dest.unlink(missing_ok=True)
            raise HTTPException(status_code=400, detail=f"Invalid media file: {exc}") from exc

        if role in ("raw_video", "user_b_roll") and not info.has_video:
            dest.unlink(missing_ok=True)
            raise HTTPException(status_code=400, detail=f"Uploaded {role} file contains no video stream.")
        if role == "external_audio" and not info.has_audio:
            dest.unlink(missing_ok=True)
            raise HTTPException(status_code=400, detail="Uploaded external_audio file contains no audio stream.")

        width, height, duration_sec, fps = info.width, info.height, info.duration_sec, info.fps
        sample_rate, channels, has_audio = info.sample_rate, info.channels, info.has_audio

        # For short clips (< 60s), build 720p proxy inline; for long 4K clips (> 60s), build in background job
        # so the HTTP request returns immediately and NEVER triggers browser "Failed to fetch"!
        if role in ("raw_video", "user_b_roll", "cutaway_library") and info.has_video and generate_proxy:
            proxy_dest = storage.proxies_dir(project.id) / f"{dest.stem}_proxy.mp4"
            if proxy_dest.is_file() and proxy_dest.stat().st_size > 1024:
                proxy_path = str(proxy_dest)
            elif (duration_sec or 0.0) <= 60.0:
                await run_in_threadpool(generate_video_proxy, dest, proxy_dest)
                proxy_path = str(proxy_dest)

    next_order = db.scalar(select(func.count(MediaAsset.id)).where(MediaAsset.project_id == project.id)) or 0
    asset = MediaAsset(
        project_id=project.id,
        role=role,
        filename=orig_filename,
        original_path=str(dest),
        proxy_path=proxy_path,
        duration_sec=duration_sec,
        width=width,
        height=height,
        fps=fps,
        sample_rate=sample_rate,
        channels=channels,
        has_audio=has_audio,
        order_index=next_order,
    )
    db.add(asset)
    project.status = "media_uploaded"
    db.commit()
    db.refresh(asset)

    if (
        not is_image
        and role in ("raw_video", "user_b_roll", "cutaway_library")
        and generate_proxy
        and proxy_path is None
    ):
        asset_id = asset.id
        project_id_str = project.id
        proxy_out = storage.proxies_dir(project_id_str) / f"{dest.stem}_proxy.mp4"

        def _bg_proxy(on_progress: ProgressCallback) -> dict:
            on_progress(0.15, f"Building 720p preview proxy for {orig_filename}...")
            generate_video_proxy(dest, proxy_out)
            with SessionLocal() as inner_db:
                rec = inner_db.get(MediaAsset, asset_id)
                if rec:
                    rec.proxy_path = str(proxy_out)
                    inner_db.commit()
            on_progress(1.0, f"720p proxy ready for {orig_filename}")
            return {"asset_id": asset_id, "proxy_path": str(proxy_out)}

        task_queue.submit(project_id=project_id_str, job_type="build_proxy", runner=_bg_proxy)

    # Automatically watch newly uploaded raw footage (>=15s) & save clean B-roll highlights into Shared B-Roll Folder
    if (
        not is_image
        and role == "raw_video"
        and (duration_sec or 0.0) >= 15.0
        and get_settings().ai_provider.lower() != "mock"
    ):
        broll_target = _resolve_auto_broll_target(project, dest, db)
        faces_dir = getattr(project, "faces_folder_path", None)
        project_id_str = project.id
        src_dest = dest

        def _bg_segregate(on_progress: ProgressCallback) -> dict:
            from app.services.video_broll_segregator import segregate_and_save_brolls_from_video

            return segregate_and_save_brolls_from_video(
                src_dest,
                broll_target,
                project_id=project_id_str,
                faces_folder=faces_dir,
                on_progress=on_progress,
            )

        task_queue.submit(project_id=project_id_str, job_type="auto_segregate_broll", runner=_bg_segregate)

    return _serialize_asset(asset, storage)


@router.post("/upload-chunk")
async def upload_media_chunk(
    project_id: str,
    request: Request,
    upload_id: str = Query(..., min_length=4, max_length=64),
    chunk_index: int = Query(..., ge=0),
    offset: int = Query(default=-1, ge=-1),
    filename: str = Query(..., min_length=1, max_length=255),
    db: Session = Depends(get_db),
):
    """Stream a raw binary chunk directly to disk at exact byte offset (idempotent & resumable for 4GB+ videos)."""
    project = db.get(Project, project_id)
    if not project:
        raise HTTPException(status_code=404, detail="Project not found")

    storage = StorageManager()
    safe_uid = "".join(c for c in upload_id if c.isalnum() or c in ("_", "-"))[:48]
    safe_name = sanitize_filename(filename)
    part_path = storage.raw_dir(project_id) / f".part_{safe_uid}_{safe_name}"

    written = 0
    if offset >= 0:
        if chunk_index == 0 and not part_path.exists():
            part_path.touch()
        mode = "r+b" if part_path.exists() else "wb"
        with part_path.open(mode) as out_f:
            out_f.seek(offset)
            async for chunk in request.stream():
                if chunk:
                    out_f.write(chunk)
                    written += len(chunk)
    else:
        mode = "wb" if chunk_index == 0 else "ab"
        with part_path.open(mode) as out_f:
            async for chunk in request.stream():
                if chunk:
                    out_f.write(chunk)
                    written += len(chunk)

    return {"upload_id": safe_uid, "chunk_index": chunk_index, "bytes_written": written}


@router.delete("/upload-chunk")
def abort_chunked_upload(
    project_id: str,
    upload_id: str = Query(..., min_length=4, max_length=64),
    filename: str = Query(..., min_length=1, max_length=255),
):
    """Clean up an incomplete partial upload file so disk space is never leaked."""
    storage = StorageManager()
    safe_uid = "".join(c for c in upload_id if c.isalnum() or c in ("_", "-"))[:48]
    safe_name = sanitize_filename(filename)
    part_path = storage.raw_dir(project_id) / f".part_{safe_uid}_{safe_name}"
    part_path.unlink(missing_ok=True)
    return {"cleaned": True}


@router.post("/import-local", response_model=JobOut, status_code=status.HTTP_202_ACCEPTED)
async def import_local_media_path(
    project_id: str,
    body: ImportLocalPathRequest,
    db: Session = Depends(get_db),
):
    """Async zero-copy local file(s)/folder import — creates `_ai_studio_data/` right inside the raw video folder!"""
    import shutil

    project = db.get(Project, project_id)
    if not project:
        raise HTTPException(status_code=404, detail="Project not found")

    allowed_exts = (
        AUDIO_EXTS
        if body.role == "external_audio"
        else (VIDEO_EXTS | IMAGE_EXTS if body.role == "cutaway_library" else VIDEO_EXTS)
    )

    source_files: list[Path] = []
    orig_folder: Path | None = None

    if body.file_paths:
        for raw_p in body.file_paths:
            cp = raw_p.strip().strip('"').strip("'")
            if not cp:
                continue
            tp = Path(cp)
            if not tp.exists():
                raise HTTPException(status_code=404, detail=f"File not found on disk: {cp}")
            if tp.is_file():
                resolved_tp = tp.resolve()
                source_files.append(resolved_tp)
                if orig_folder is None:
                    orig_folder = resolved_tp.parent
            elif tp.is_dir():
                if orig_folder is None:
                    orig_folder = tp.resolve()
                source_files.extend(
                    sorted(
                        p.resolve()
                        for p in tp.iterdir()
                        if p.is_file() and p.suffix.lower() in allowed_exts and not p.name.startswith(".")
                    )
                )
    elif body.file_path and body.file_path.strip():
        cleaned = body.file_path.strip().strip('"').strip("'")
        target = Path(cleaned)
        if not target.exists():
            raise HTTPException(status_code=404, detail=f"File or folder not found on disk: {cleaned}")
        if target.is_file():
            source_files = [target.resolve()]
            orig_folder = target.resolve().parent
        elif target.is_dir():
            orig_folder = target.resolve()
            source_files = sorted(
                p.resolve()
                for p in target.iterdir()
                if p.is_file() and p.suffix.lower() in allowed_exts and not p.name.startswith(".")
            )

    if not source_files or orig_folder is None:
        raise HTTPException(status_code=400, detail="No matching media files selected.")

    storage = StorageManager()
    # Always bind `project.workspace_dir` into `<Raw_Video_Folder>/_ai_studio_data/<project>/` whenever unset
    # or still pointing at internal `storage/projects/<id>`, so proxies & renders NEVER land in app C: storage!
    cur_ws = getattr(project, "workspace_dir", None)
    internal_c_proj = (storage.root / "projects" / project_id).resolve()
    needs_bind = not cur_ws or Path(cur_ws).resolve() == internal_c_proj
    if needs_bind:
        from app.core.drive_resolver import get_volume_identity, write_project_manifest

        auto_ws = compute_studio_subfolder_inside_original(orig_folder, project.name, project.id)
        project.workspace_dir = str(auto_ws)
        vol = get_volume_identity(orig_folder)
        if vol:
            project.workspace_volume_serial = vol.volume_serial
            project.workspace_volume_label = vol.volume_label
        db.commit()
        register_project_workspace_dir(project.id, auto_ws)
        storage.project_dir(project.id)
        write_project_manifest(project, auto_ws)
        if internal_c_proj.is_dir() and internal_c_proj != auto_ws.resolve():
            shutil.rmtree(internal_c_proj, ignore_errors=True)

    role = body.role
    do_split = body.split_on_speech_gaps and role == "raw_video"
    max_chunk = max(15.0, min(120.0, body.max_chunk_sec))
    make_proxy = body.generate_proxy

    def _run_local_import(on_progress: ProgressCallback) -> dict:
        imported_ids: list[str] = []
        reused_splits = 0
        created_splits = 0
        # Keep speech-gap splits inside `_ai_studio_data/<proj>/splits` so the raw folder stays uncluttered!
        studio_splits_dir = storage.project_dir(project_id) / "splits"
        studio_splits_dir.mkdir(parents=True, exist_ok=True)

        # Clean up any leftover/incomplete raw-clip proxy files from timed-out FFmpeg runs when skipping proxies
        if not make_proxy:
            p_dir = storage.proxies_dir(project_id)
            if p_dir.is_dir():
                for stale_p in p_dir.glob("*_proxy.mp4"):
                    if not stale_p.name.startswith(("a_roll_", "final_")):
                        stale_p.unlink(missing_ok=True)

        for f_idx, src_file in enumerate(source_files):
            base_pct = f_idx / float(max(1, len(source_files)))
            span_pct = 1.0 / float(max(1, len(source_files)))

            # Step A: Speech-gap split (or instant reuse if `<stem>_splits/` already exists next to original!)
            clips_to_register: list[Path] = [src_file]
            if do_split and src_file.suffix.lower() in VIDEO_EXTS:
                split_infos = split_or_reuse_video_by_speech_gaps(
                    src_file,
                    min_duration_to_split_sec=65.0,
                    target_max_chunk_sec=max_chunk,
                    fallback_splits_root=studio_splits_dir,
                    prefer_fallback_root=True,
                    on_progress=lambda p, msg, b=base_pct, s=span_pct: on_progress(b + s * p * 0.65, msg),
                )
                clips_to_register = [si.path for si in split_infos]
                if len(split_infos) > 1 or split_infos[0].path != src_file:
                    if split_infos[0].reused:
                        reused_splits += len(split_infos)
                    else:
                        created_splits += len(split_infos)

            # Step B: Instant ffprobe metadata registration (zero copy & zero raw-footage proxy transcode by default!)
            for c_idx, clip_path in enumerate(clips_to_register):
                sub_pct = base_pct + span_pct * (0.65 + 0.33 * (c_idx / float(max(1, len(clips_to_register)))))
                on_progress(
                    min(0.97, sub_pct),
                    f"Linking media metadata ({c_idx + 1}/{len(clips_to_register)}): {clip_path.name}...",
                )
                is_img = clip_path.suffix.lower() in IMAGE_EXTS
                proxy_p: str | None = None
                w = h = sr = ch = None
                dur = fps = None
                has_aud = False

                if role == "cutaway_library" and is_img:
                    from PIL import Image

                    with Image.open(clip_path) as im:
                        w, h = im.size
                    dur = 3.0
                    proxy_p = str(clip_path)
                else:
                    info = probe_media(clip_path)
                    w, h, dur, fps = info.width, info.height, info.duration_sec, info.fps
                    sr, ch, has_aud = info.sample_rate, info.channels, info.has_audio
                    if role in ("raw_video", "user_b_roll", "cutaway_library") and info.has_video and make_proxy:
                        path_hash = uuid.uuid5(uuid.NAMESPACE_URL, str(clip_path)).hex[:8]
                        proxy_dest = storage.proxies_dir(project_id) / f"{path_hash}_{clip_path.stem}_proxy.mp4"
                        if not (proxy_dest.is_file() and proxy_dest.stat().st_size > 1024):
                            generate_video_proxy(clip_path, proxy_dest)
                        proxy_p = str(proxy_dest)

                with SessionLocal() as inner_db:
                    # Skip duplicate registration if exact original_path already linked in this project
                    existing_asset = inner_db.scalar(
                        select(MediaAsset).where(
                            MediaAsset.project_id == project_id,
                            MediaAsset.original_path == str(clip_path),
                        )
                    )
                    if existing_asset:
                        if proxy_p and not existing_asset.proxy_path:
                            existing_asset.proxy_path = proxy_p
                            inner_db.commit()
                        imported_ids.append(existing_asset.id)
                        continue

                    next_order = (
                        inner_db.scalar(select(func.count(MediaAsset.id)).where(MediaAsset.project_id == project_id))
                        or 0
                    )
                    rec = MediaAsset(
                        project_id=project_id,
                        role=role,
                        filename=clip_path.name,
                        original_path=str(clip_path),
                        proxy_path=proxy_p,
                        duration_sec=dur,
                        width=w,
                        height=h,
                        fps=fps,
                        sample_rate=sr,
                        channels=ch,
                        has_audio=has_aud,
                        order_index=next_order,
                    )
                    inner_db.add(rec)
                    proj_row = inner_db.get(Project, project_id)
                    if proj_row:
                        proj_row.status = "media_uploaded"
                    inner_db.commit()
                    inner_db.refresh(rec)
                    imported_ids.append(rec.id)

        if role in ("user_b_roll", "cutaway_library"):
            with SessionLocal() as inner_db:
                pool_assets = inner_db.scalars(
                    select(MediaAsset)
                    .where(MediaAsset.project_id == project_id, MediaAsset.role.in_(["user_b_roll", "cutaway_library"]))
                    .order_by(MediaAsset.order_index)
                ).all()
                pool_doc = index_project_media_pool(project_id, list(pool_assets))
                storage.save_versioned_artifact(inner_db, project_id, "media_pool", pool_doc)

        # Auto-segregate clean B-roll highlights from imported raw footage (>=15s) right into Shared B-Roll Folder!
        auto_seg_cuts: list[str] = []
        if role == "raw_video" and get_settings().ai_provider.lower() != "mock":
            from app.services.video_broll_segregator import segregate_and_save_brolls_from_video

            with SessionLocal() as inner_db:
                proj_row = inner_db.get(Project, project_id)
                broll_target = _resolve_auto_broll_target(proj_row, source_files[0], inner_db) if proj_row else None
                faces_dir = getattr(proj_row, "faces_folder_path", None) if proj_row else None
            if broll_target is not None:
                raw_vids = [sf for sf in source_files if sf.suffix.lower() in VIDEO_EXTS]
                for r_idx, raw_vid in enumerate(raw_vids):
                    on_progress(
                        round(0.82 + 0.16 * (r_idx / float(max(1, len(raw_vids)))), 3),
                        f"AI Video Segregator watching {raw_vid.name} & saving B-roll highlights...",
                    )
                    seg_out = segregate_and_save_brolls_from_video(
                        raw_vid,
                        broll_target,
                        project_id=project_id,
                        faces_folder=faces_dir,
                    )
                    auto_seg_cuts.extend(seg_out.get("extracted_cuts") or [])

        summary = f"Imported {len(imported_ids)} clip(s)"
        if reused_splits:
            summary += f" (reused {reused_splits} existing speech-split clips)"
        elif created_splits:
            summary += f" (split into {created_splits} speech-gap clips next to original)"
        if auto_seg_cuts:
            summary += f" • AI saved {len(auto_seg_cuts)} B-roll highlight(s) into B-Roll folder"
        on_progress(1.0, summary)
        return {
            "imported_count": len(imported_ids),
            "reused_splits": reused_splits,
            "created_splits": created_splits,
            "auto_segregated_brolls": auto_seg_cuts,
            "asset_ids": imported_ids,
        }

    job = task_queue.submit(project_id=project_id, job_type="import_local_media", runner=_run_local_import)
    return JobOut.model_validate(job)


@router.post("/upload-complete", response_model=MediaAssetOut, status_code=status.HTTP_201_CREATED)
async def complete_chunked_upload(
    project_id: str,
    body: CompleteChunkUploadRequest,
    db: Session = Depends(get_db),
):
    """Finalize a chunked upload, probe with ffprobe, build 720p proxy, and register MediaAsset."""
    project = db.get(Project, project_id)
    if not project:
        raise HTTPException(status_code=404, detail="Project not found")

    storage = StorageManager()
    safe_uid = "".join(c for c in body.upload_id if c.isalnum() or c in ("_", "-"))[:48]
    safe_name = sanitize_filename(body.filename)
    part_path = storage.raw_dir(project_id) / f".part_{safe_uid}_{safe_name}"
    if not part_path.is_file():
        raise HTTPException(status_code=404, detail="Uploaded partial file not found; please retry upload.")

    unique_name = f"{uuid.uuid4().hex[:8]}_{safe_name}"
    dest = storage.raw_dir(project_id) / unique_name
    part_path.rename(dest)

    return await _finalize_uploaded_file(
        project=project,
        dest=dest,
        orig_filename=body.filename or safe_name,
        role=body.role,
        generate_proxy=body.generate_proxy,
        storage=storage,
        db=db,
    )


@router.post("/upload", response_model=MediaAssetOut, status_code=status.HTTP_201_CREATED)
async def upload_media(
    project_id: str,
    role: MediaRole = Form(...),
    file: UploadFile = File(...),
    generate_proxy: bool = Form(False),
    db: Session = Depends(get_db),
):
    project = db.get(Project, project_id)
    if not project:
        raise HTTPException(status_code=404, detail="Project not found")

    storage = StorageManager()
    default_name = "audio.wav" if role == "external_audio" else "clip.mp4"
    safe_name = sanitize_filename(file.filename or default_name)
    unique_name = f"{uuid.uuid4().hex[:8]}_{safe_name}"
    dest = storage.raw_dir(project_id) / unique_name

    # Stream large video uploads asynchronously in 1MB chunks
    try:
        with dest.open("wb") as out_f:
            while True:
                chunk = await file.read(1024 * 1024)
                if not chunk:
                    break
                out_f.write(chunk)
    except Exception as exc:  # noqa: BLE001
        dest.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail=f"Upload interrupted while saving file: {exc}") from exc
    finally:
        await file.close()

    return await _finalize_uploaded_file(
        project=project,
        dest=dest,
        orig_filename=file.filename or safe_name,
        role=role,
        generate_proxy=generate_proxy,
        storage=storage,
        db=db,
    )


@router.post("/index-pool")
def build_media_pool_index(project_id: str, db: Session = Depends(get_db)):
    """Index user_b_roll & cutaway_library assets into immutable `media_pool_v{n}.json`."""
    project = db.get(Project, project_id)
    if not project:
        raise HTTPException(status_code=404, detail="Project not found")
    assets = db.scalars(
        select(MediaAsset)
        .where(MediaAsset.project_id == project_id, MediaAsset.role.in_(["user_b_roll", "cutaway_library"]))
        .order_by(MediaAsset.order_index)
    ).all()
    pool = index_project_media_pool(project_id, list(assets))
    storage = StorageManager()
    art = storage.save_versioned_artifact(db, project_id, "media_pool", pool)
    return {"version": art.version, "artifact_id": art.id, "media_pool": pool}


@router.get("/pool")
def get_media_pool_index(project_id: str, version: int | None = None, db: Session = Depends(get_db)):
    storage = StorageManager()
    loaded = storage.load_artifact_json(db, project_id, "media_pool", version=version)
    if not loaded:
        raise HTTPException(status_code=404, detail="No media pool indexed yet")
    rec, data = loaded
    return {"version": rec.version, "artifact_id": rec.id, "media_pool": MediaPoolDocument.model_validate(data)}


@router.delete("/{asset_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_media_asset(project_id: str, asset_id: str, db: Session = Depends(get_db)):
    asset = db.get(MediaAsset, asset_id)
    if not asset or asset.project_id != project_id:
        raise HTTPException(status_code=404, detail="Media asset not found")

    storage = StorageManager()
    proj_base = storage.project_dir(project_id).resolve()
    for p_str in (asset.proxy_path, asset.synced_path):
        if p_str:
            p = Path(p_str)
            if p.is_file():
                p.unlink(missing_ok=True)
    # Only delete `original_path` if it was an uploaded copy or split inside `proj_base` (NEVER delete user originals!)
    if asset.original_path:
        orig_p = Path(asset.original_path).resolve()
        if orig_p.is_file() and proj_base in orig_p.parents:
            orig_p.unlink(missing_ok=True)

    db.delete(asset)
    db.commit()
    return None


@router.post("/sync", response_model=JobOut, status_code=status.HTTP_202_ACCEPTED)
async def trigger_audio_sync(
    project_id: str,
    body: AudioSyncRequest,
    db: Session = Depends(get_db),
):
    project = db.get(Project, project_id)
    if not project:
        raise HTTPException(status_code=404, detail="Project not found")

    video_asset = db.get(MediaAsset, body.video_asset_id)
    audio_asset = db.get(MediaAsset, body.audio_asset_id)
    if not video_asset or video_asset.project_id != project_id or video_asset.role != "raw_video":
        raise HTTPException(status_code=404, detail="Raw video asset not found in project")
    if not audio_asset or audio_asset.project_id != project_id or audio_asset.role != "external_audio":
        raise HTTPException(status_code=404, detail="External audio asset not found in project")

    video_path = Path(video_asset.original_path)
    audio_path = Path(audio_asset.original_path)
    video_asset_id = video_asset.id
    audio_asset_id = audio_asset.id
    storage = StorageManager()

    def _run_sync(on_progress: ProgressCallback) -> dict:
        on_progress(0.15, "Extracting 16kHz PCM audio streams for waveform cross-correlation...")
        synced_out = storage.synced_dir(project_id) / f"{video_path.stem}_synced.mp4"
        estimation = sync_external_audio_to_video(video_path, audio_path, synced_out)

        on_progress(0.88, f"Synced (offset {estimation.offset_ms:+.1f} ms). Saving metadata...")
        with SessionLocal() as inner_db:
            v_rec = inner_db.get(MediaAsset, video_asset_id)
            if v_rec:
                v_rec.synced_path = str(synced_out)
                v_rec.sync_offset_ms = estimation.offset_ms
                v_rec.sync_confidence = estimation.confidence
                v_rec.has_audio = True
                inner_db.commit()

        on_progress(1.0, "External audio aligned via lossless stream mux (zero video re-encode)!")
        return {
            "video_asset_id": video_asset_id,
            "audio_asset_id": audio_asset_id,
            "offset_ms": estimation.offset_ms,
            "confidence": estimation.confidence,
            "synced_path": str(synced_out),
            "synced_url": storage.to_media_url(synced_out),
            "proxy_url": storage.to_media_url(synced_out),
        }

    job = task_queue.submit(project_id=project_id, job_type="audio_sync", runner=_run_sync)
    return JobOut.model_validate(job)
