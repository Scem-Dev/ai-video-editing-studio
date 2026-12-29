"""Project CRUD, native folder picker, and 1-click off-C:-drive storage relocation."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

from fastapi import APIRouter, Depends, HTTPException, status
from fastapi.concurrency import run_in_threadpool
from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.orm import Session, selectinload

from app.core.drive_resolver import (
    discover_external_projects,
    get_volume_identity,
    is_drive_root_available,
    reconcile_all_projects_drives,
    reconcile_project_drives,
    write_project_manifest,
)
from app.core.queue import ProgressCallback, task_queue
from app.core.storage import (
    StorageManager,
    compute_studio_subfolder_inside_original,
    get_drive_free_gb,
    is_on_windows_system_drive,
    register_project_workspace_dir,
)
from app.db.database import SessionLocal, get_db
from app.db.models import ArtifactVersion, MediaAsset, Project
from app.schemas.media import (
    ArtifactVersionOut,
    JobOut,
    MediaAssetOut,
    ProjectCreate,
    ProjectOut,
    ProjectUpdate,
    StudioOptions,
    parse_studio_options,
)

router = APIRouter(prefix="/api/projects", tags=["projects"])


class RelocateStorageRequest(BaseModel):
    target_original_folder: str = Field(..., min_length=2)


class PickFilesRequest(BaseModel):
    role: str = "raw_video"


class PickFolderRequest(BaseModel):
    purpose: str = "working"  # working | broll | comedy_memes


class ReconnectDrivesRequest(BaseModel):
    scan_drives: bool = True
    max_depth: int = Field(default=3, ge=1, le=5)


def _to_asset_out(asset: MediaAsset, storage: StorageManager) -> MediaAssetOut:
    out = MediaAssetOut.model_validate(asset)
    out.original_url = storage.to_media_url(asset.original_path)
    out.proxy_url = storage.to_media_url(asset.proxy_path)
    out.synced_url = storage.to_media_url(asset.synced_path)
    return out


def _parse_selected_shorts(raw: str | None) -> list[str]:
    if not raw:
        return []
    try:
        val = json.loads(raw)
        return [str(x) for x in val] if isinstance(val, list) else []
    except Exception:  # noqa: BLE001
        return []


def _derive_original_footage_folder(ws_dir: Path | None) -> str | None:
    if ws_dir is None:
        return None
    for parent in [ws_dir, *ws_dir.parents]:
        if parent.name == "_ai_studio_data":
            return str(parent.parent)
    return str(ws_dir.parent)


def _to_project_out(project: Project, storage: StorageManager) -> ProjectOut:
    ws_raw = getattr(project, "workspace_dir", None)
    register_project_workspace_dir(project.id, ws_raw)
    active_base = Path(ws_raw).resolve() if ws_raw else (storage.root / "projects" / project.id)
    orig_folder = _derive_original_footage_folder(Path(ws_raw).resolve()) if ws_raw else None
    storage_available = is_drive_root_available(active_base)
    return ProjectOut(
        id=project.id,
        name=project.name,
        audio_mode=project.audio_mode,  # type: ignore[arg-type]
        style_profile=getattr(project, "style_profile", "auto") or "auto",  # type: ignore[arg-type]
        subtitles_enabled=bool(getattr(project, "subtitles_enabled", True)),
        subtitle_mode=getattr(project, "subtitle_mode", "english_clause") or "english_clause",  # type: ignore[arg-type]
        editing_intensity=getattr(project, "editing_intensity", "medium") or "medium",  # type: ignore[arg-type]
        visual_style_mode=getattr(project, "visual_style_mode", "ai_all_combined") or "ai_all_combined",  # type: ignore[arg-type]
        color_palette_id=getattr(project, "color_palette_id", "auto") or "auto",
        workspace_dir=str(active_base),
        workspace_volume_serial=getattr(project, "workspace_volume_serial", None),
        workspace_volume_label=getattr(project, "workspace_volume_label", None),
        storage_available=storage_available,
        original_footage_folder=orig_folder,
        broll_folder_path=getattr(project, "broll_folder_path", None),
        comedy_memes_folder_path=getattr(project, "comedy_memes_folder_path", None),
        faces_folder_path=getattr(project, "faces_folder_path", None),
        brand_profile_id=getattr(project, "brand_profile_id", None),
        company_name=getattr(project, "company_name", None),
        speaker_name=getattr(project, "speaker_name", None),
        business_vertical=getattr(project, "business_vertical", None),
        social_handle=getattr(project, "social_handle", None),
        key_terms=getattr(project, "key_terms", None),
        audio_enhance_preset=getattr(project, "audio_enhance_preset", "stage_mic_hall") or "stage_mic_hall",  # type: ignore[arg-type]
        allow_paid_ai_broll=bool(getattr(project, "allow_paid_ai_broll", False)),
        pause_trim_sec=float(getattr(project, "pause_trim_sec", 0.55) or 0.55),
        storage_free_gb=get_drive_free_gb(active_base),
        on_system_drive=is_on_windows_system_drive(active_base),
        active_master_cut_version=getattr(project, "active_master_cut_version", None),
        active_short_id=getattr(project, "active_short_id", None),
        selected_short_ids=_parse_selected_shorts(getattr(project, "selected_short_ids_json", None)),
        studio_options=parse_studio_options(project),
        current_stage=project.current_stage,
        status=project.status,
        created_at=project.created_at,
        updated_at=project.updated_at,
        assets=[_to_asset_out(a, storage) for a in project.assets],
        artifacts=[ArtifactVersionOut.model_validate(art) for art in project.artifacts],
    )


def _open_native_folder_dialog(purpose: str = "working") -> str:
    try:
        import tkinter as tk
        from tkinter import filedialog

        titles = {
            "working": "Select Current Project Working Footage Folder (USB / External / Local)",
            "broll": "Select Shared B-Roll Library Folder (Intel Saves Inside This Folder)",
            "comedy_memes": "Select Comedy Memes Folder (Separate Meme Clips + Local Intel)",
            "faces": "Select Faces Directory Folder (Person_Name__Business_Vertical.jpg)",
        }
        root = tk.Tk()
        root.withdraw()
        root.attributes("-topmost", True)
        selected = filedialog.askdirectory(title=titles.get(purpose, titles["working"]))
        root.destroy()
        return selected or ""
    except Exception:  # noqa: BLE001
        return ""


def _open_native_files_dialog(role: str = "raw_video") -> list[str]:
    try:
        import tkinter as tk
        from tkinter import filedialog

        root = tk.Tk()
        root.withdraw()
        root.attributes("-topmost", True)
        if role == "external_audio":
            ftypes = [("Audio Files", "*.wav *.mp3 *.m4a *.aac *.flac *.ogg"), ("All Files", "*.*")]
            title = "Select External Audio File(s) (Zero Copy — Stays in Original Folder)"
        elif role == "cutaway_library":
            ftypes = [
                ("Videos & Images", "*.mp4 *.mov *.mkv *.webm *.png *.jpg *.jpeg *.webp"),
                ("All Files", "*.*"),
            ]
            title = "Select Cutaway Clips or Images (Zero Copy — Stays in Original Folder)"
        else:
            ftypes = [("Video Files", "*.mp4 *.mov *.mkv *.webm *.m4v *.avi"), ("All Files", "*.*")]
            title = "Select Raw Video Clip(s) — Proxies & Data Will Save Inside This Folder's _ai_studio_data!"
        chosen = filedialog.askopenfilenames(title=title, filetypes=ftypes)
        root.destroy()
        return [str(Path(p).resolve()) for p in (chosen or []) if p]
    except Exception:  # noqa: BLE001
        return []


@router.post("/pick-folder")
async def pick_local_folder(body: PickFolderRequest | None = None):
    """Open the native Windows Explorer folder dialog for Working, B-Roll, or Comedy Memes folders."""
    purpose = body.purpose if body else "working"
    chosen = await run_in_threadpool(_open_native_folder_dialog, purpose)
    return {"folder_path": chosen.replace("/", "\\") if chosen else "", "purpose": purpose}


@router.post("/pick-files")
async def pick_local_media_files(body: PickFilesRequest | None = None):
    """Open native Windows Explorer multi-file picker (zero browser upload & auto-detects raw footage folder!)."""
    role = body.role if body else "raw_video"
    paths = await run_in_threadpool(_open_native_files_dialog, role)
    folder = str(Path(paths[0]).parent) if paths else ""
    return {"file_paths": paths, "folder_path": folder}


@router.post("/cleanup-orphans")
def cleanup_orphaned_c_drive_storage(db: Session = Depends(get_db)):
    """Delete any leftover `storage/projects/*` folders from previously deleted projects to free C: drive space."""
    storage = StorageManager()
    res = storage.purge_orphaned_project_dirs(db)
    return {**res, "c_drive_free_gb": get_drive_free_gb(storage.root)}


@router.post("/reconnect-drives")
def reconnect_external_drives(
    body: ReconnectDrivesRequest | None = None,
    db: Session = Depends(get_db),
):
    """Detect remounted external drives whose drive letter changed & discover existing `_ai_studio_data` projects."""
    req = body or ReconnectDrivesRequest()
    reconcile_res = reconcile_all_projects_drives(db)
    discover_res = (
        discover_external_projects(db, max_depth=req.max_depth, auto_register=True)
        if req.scan_drives
        else {"scanned_drives": [], "reconnected_projects": [], "discovered_projects": []}
    )
    # Re-evaluate offline count after discovery may have reconnected moved projects
    remaining_offline = [
        {
            "project_id": p.id,
            "name": p.name,
            "workspace_dir": p.workspace_dir,
        }
        for p in db.scalars(select(Project)).all()
        if p.workspace_dir and not is_drive_root_available(p.workspace_dir)
    ]
    return {
        "checked_projects": reconcile_res["checked_projects"],
        "remapped_projects": reconcile_res["remapped_projects"],
        "reconnected_projects": discover_res["reconnected_projects"],
        "discovered_projects": discover_res["discovered_projects"],
        "offline_projects": remaining_offline,
        "brands_remapped": reconcile_res["brands_remapped"],
        "scanned_drives": discover_res["scanned_drives"],
    }


@router.get("", response_model=list[ProjectOut])
def list_projects(db: Session = Depends(get_db)):
    storage = StorageManager()
    # Automatically detect if any external hard disk was remounted under a different drive letter
    reconcile_all_projects_drives(db)
    stmt = (
        select(Project)
        .options(selectinload(Project.assets), selectinload(Project.artifacts))
        .order_by(Project.created_at.desc())
    )
    projects = db.scalars(stmt).all()
    return [_to_project_out(p, storage) for p in projects]


@router.post("", response_model=ProjectOut, status_code=status.HTTP_201_CREATED)
def create_project(body: ProjectCreate, db: Session = Depends(get_db)):
    storage = StorageManager()
    project = Project(
        name=body.name.strip(),
        audio_mode=body.audio_mode,
        style_profile=body.style_profile,
        subtitles_enabled=body.subtitles_enabled,
        subtitle_mode=body.subtitle_mode,
        editing_intensity=body.editing_intensity,
        visual_style_mode=body.visual_style_mode,
        color_palette_id=(body.color_palette_id or "auto").strip() or "auto",
        broll_folder_path=body.broll_folder_path.strip().strip('"').strip("'") if body.broll_folder_path else None,
        comedy_memes_folder_path=(
            body.comedy_memes_folder_path.strip().strip('"').strip("'") if body.comedy_memes_folder_path else None
        ),
        faces_folder_path=body.faces_folder_path.strip().strip('"').strip("'") if body.faces_folder_path else None,
        brand_profile_id=body.brand_profile_id,
        company_name=body.company_name.strip() if body.company_name else None,
        speaker_name=body.speaker_name.strip() if body.speaker_name else None,
        business_vertical=body.business_vertical.strip() if body.business_vertical else None,
        social_handle=body.social_handle.strip() if body.social_handle else None,
        key_terms=body.key_terms.strip() if body.key_terms else None,
        audio_enhance_preset=body.audio_enhance_preset,
        allow_paid_ai_broll=body.allow_paid_ai_broll,
        pause_trim_sec=body.pause_trim_sec,
        current_stage=1,
        status="created",
    )
    db.add(project)
    db.flush()

    if body.original_footage_folder and body.original_footage_folder.strip():
        orig_p = Path(body.original_footage_folder.strip().strip('"').strip("'"))
        if orig_p.is_file():
            orig_p = orig_p.parent
        if not orig_p.exists():
            raise HTTPException(status_code=400, detail=f"Folder not found: {orig_p}")
        ws = compute_studio_subfolder_inside_original(orig_p, project.name, project.id)
        project.workspace_dir = str(ws)
        vol = get_volume_identity(orig_p)
        if vol:
            project.workspace_volume_serial = vol.volume_serial
            project.workspace_volume_label = vol.volume_label
        register_project_workspace_dir(project.id, ws)

    db.commit()
    db.refresh(project)
    # Only pre-create subdirectories once `workspace_dir` is chosen so we NEVER create empty folders on C: drive!
    if project.workspace_dir:
        storage.project_dir(project.id)
        write_project_manifest(project, project.workspace_dir)
    return _to_project_out(project, storage)


@router.get("/{project_id}", response_model=ProjectOut)
def get_project(project_id: str, db: Session = Depends(get_db)):
    storage = StorageManager()
    stmt = (
        select(Project)
        .where(Project.id == project_id)
        .options(selectinload(Project.assets), selectinload(Project.artifacts))
    )
    project = db.scalars(stmt).first()
    if not project:
        raise HTTPException(status_code=404, detail="Project not found")
    reconcile_project_drives(db, project)
    db.refresh(project)
    return _to_project_out(project, storage)


@router.patch("/{project_id}", response_model=ProjectOut)
def update_project(project_id: str, body: ProjectUpdate, db: Session = Depends(get_db)):
    storage = StorageManager()
    stmt = (
        select(Project)
        .where(Project.id == project_id)
        .options(selectinload(Project.assets), selectinload(Project.artifacts))
    )
    project = db.scalars(stmt).first()
    if not project:
        raise HTTPException(status_code=404, detail="Project not found")
    if body.name is not None:
        project.name = body.name.strip()
    if body.audio_mode is not None:
        project.audio_mode = body.audio_mode
    if body.style_profile is not None:
        project.style_profile = body.style_profile
    if body.subtitles_enabled is not None:
        project.subtitles_enabled = body.subtitles_enabled
    if body.subtitle_mode is not None:
        project.subtitle_mode = body.subtitle_mode
    if body.editing_intensity is not None:
        project.editing_intensity = body.editing_intensity
    if body.visual_style_mode is not None:
        project.visual_style_mode = body.visual_style_mode
    if body.color_palette_id is not None:
        project.color_palette_id = body.color_palette_id.strip() or "auto"
    if body.broll_folder_path is not None:
        project.broll_folder_path = body.broll_folder_path.strip().strip('"').strip("'") or None
    if body.comedy_memes_folder_path is not None:
        project.comedy_memes_folder_path = body.comedy_memes_folder_path.strip().strip('"').strip("'") or None
    if body.faces_folder_path is not None:
        project.faces_folder_path = body.faces_folder_path.strip().strip('"').strip("'") or None
    if body.brand_profile_id is not None:
        project.brand_profile_id = body.brand_profile_id.strip() or None
    if body.company_name is not None:
        project.company_name = body.company_name.strip() or None
    if body.speaker_name is not None:
        project.speaker_name = body.speaker_name.strip() or None
    if body.business_vertical is not None:
        project.business_vertical = body.business_vertical.strip() or None
    if body.social_handle is not None:
        project.social_handle = body.social_handle.strip() or None
    if body.key_terms is not None:
        project.key_terms = body.key_terms.strip() or None
    if body.audio_enhance_preset is not None:
        project.audio_enhance_preset = body.audio_enhance_preset
    if body.allow_paid_ai_broll is not None:
        project.allow_paid_ai_broll = body.allow_paid_ai_broll
    if body.pause_trim_sec is not None:
        project.pause_trim_sec = float(body.pause_trim_sec)
    if body.selected_short_ids is not None:
        project.selected_short_ids_json = json.dumps(body.selected_short_ids)
    if body.studio_options is not None:
        curr_opts = parse_studio_options(project).model_dump()
        merged = {**curr_opts, **body.studio_options}
        validated = StudioOptions.model_validate(merged)
        project.studio_options_json = json.dumps(validated.model_dump())
    db.commit()
    db.refresh(project)
    if project.workspace_dir:
        write_project_manifest(project, project.workspace_dir)
    return _to_project_out(project, storage)


def _rewrite_prefix_in_text(raw_text: str, old_base: Path, new_base: Path) -> str:
    old_win = str(old_base)
    new_win = str(new_base)
    old_esc = old_win.replace("\\", "\\\\")
    new_esc = new_win.replace("\\", "\\\\")
    old_posix = old_base.as_posix()
    new_posix = new_base.as_posix()
    out = raw_text.replace(old_esc, new_esc).replace(old_win, new_win).replace(old_posix, new_posix)
    return out


@router.post("/{project_id}/relocate-storage", response_model=JobOut, status_code=status.HTTP_202_ACCEPTED)
async def relocate_project_storage_to_original_folder(
    project_id: str,
    body: RelocateStorageRequest,
    db: Session = Depends(get_db),
):
    """Move proxies, renders & artifacts into `<Original_Folder>/_ai_studio_data/<proj>/`."""
    project = db.get(Project, project_id)
    if not project:
        raise HTTPException(status_code=404, detail="Project not found")

    cleaned_target = body.target_original_folder.strip().strip('"').strip("'")
    orig_dir = Path(cleaned_target)
    if orig_dir.is_file():
        orig_dir = orig_dir.parent
    if not orig_dir.is_dir():
        raise HTTPException(status_code=404, detail=f"Target folder does not exist: {cleaned_target}")

    storage = StorageManager()
    old_base = storage.project_dir(project_id).resolve()
    new_base = compute_studio_subfolder_inside_original(orig_dir, project.name, project_id).resolve()
    if old_base == new_base:
        raise HTTPException(status_code=400, detail="Project is already stored inside that folder.")

    def _run_relocate(on_progress: ProgressCallback) -> dict:
        on_progress(0.05, f"Creating studio folder {new_base}...")
        for sub in (
            "raw",
            "proxies",
            "synced",
            "artifacts",
            "renders",
            "transcripts",
            "broll_cache",
            "clip_intel",
            "references",
            "_temp",
        ):
            (new_base / sub).mkdir(parents=True, exist_ok=True)

        # Index existing raw files in `orig_dir` by filename so duplicate C: raw copies can be deleted!
        existing_in_orig: dict[str, Path] = {}
        for item in orig_dir.iterdir():
            if item.is_file():
                existing_in_orig[item.name.lower()] = item.resolve()

        freed_bytes = 0
        deduped_raw = 0

        with SessionLocal() as inner_db:
            assets = inner_db.scalars(select(MediaAsset).where(MediaAsset.project_id == project_id)).all()
            total_a = max(1, len(assets))
            for idx, asset in enumerate(assets):
                on_progress(
                    0.08 + 0.45 * (idx / float(total_a)),
                    f"Relocating media ({idx + 1}/{total_a}): {asset.filename}...",
                )
                cur_orig = Path(asset.original_path)
                if cur_orig.exists() and old_base in cur_orig.resolve().parents:
                    match_ext = existing_in_orig.get(asset.filename.lower())
                    if match_ext and match_ext.is_file() and match_ext.resolve() != cur_orig.resolve():
                        sz = cur_orig.stat().st_size
                        asset.original_path = str(match_ext)
                        cur_orig.unlink(missing_ok=True)
                        freed_bytes += sz
                        deduped_raw += 1
                    else:
                        dest_raw = new_base / "raw" / cur_orig.name
                        sz = cur_orig.stat().st_size
                        if not dest_raw.exists():
                            shutil.move(str(cur_orig), str(dest_raw))
                        else:
                            cur_orig.unlink(missing_ok=True)
                        freed_bytes += sz
                        asset.original_path = str(dest_raw)

                for attr, sub_name in (("proxy_path", "proxies"), ("synced_path", "synced")):
                    val = getattr(asset, attr, None)
                    if val:
                        p_val = Path(val)
                        if p_val.exists() and old_base in p_val.resolve().parents:
                            dest_p = new_base / sub_name / p_val.name
                            dest_p.parent.mkdir(parents=True, exist_ok=True)
                            sz = p_val.stat().st_size
                            if not dest_p.exists():
                                shutil.move(str(p_val), str(dest_p))
                            else:
                                p_val.unlink(missing_ok=True)
                            freed_bytes += sz
                            setattr(asset, attr, str(dest_p))
            inner_db.commit()

        # Move remaining renders, storyboard keyframes/previews, transcripts, and artifacts
        subdirs_to_move = (
            "renders",
            "proxies",
            "transcripts",
            "synced",
            "broll_cache",
            "clip_intel",
            "references",
            "artifacts",
        )
        for s_idx, sub_name in enumerate(subdirs_to_move):
            src_sub = old_base / sub_name
            dst_sub = new_base / sub_name
            if not src_sub.is_dir():
                continue
            on_progress(0.55 + 0.30 * (s_idx / len(subdirs_to_move)), f"Moving {sub_name}/ off C: drive...")
            for item in list(src_sub.rglob("*")):
                if not item.is_file():
                    continue
                rel = item.relative_to(src_sub)
                dest_item = dst_sub / rel
                dest_item.parent.mkdir(parents=True, exist_ok=True)
                sz = item.stat().st_size
                if not dest_item.exists():
                    shutil.move(str(item), str(dest_item))
                else:
                    item.unlink(missing_ok=True)
                freed_bytes += sz

        # Rewrite internal paths inside JSON artifacts & ArtifactVersion SQLite rows
        on_progress(0.88, "Updating versioned artifact paths & activating new folder...")
        for json_file in (new_base / "artifacts").glob("*.json"):
            try:
                txt = json_file.read_text(encoding="utf-8")
                updated = _rewrite_prefix_in_text(txt, old_base, new_base)
                if updated != txt:
                    json_file.write_text(updated, encoding="utf-8")
            except Exception:  # noqa: BLE001
                continue

        with SessionLocal() as inner_db:
            art_rows = inner_db.scalars(select(ArtifactVersion).where(ArtifactVersion.project_id == project_id)).all()
            for row in art_rows:
                row.file_path = _rewrite_prefix_in_text(row.file_path, old_base, new_base)
                if row.metadata_json:
                    row.metadata_json = _rewrite_prefix_in_text(row.metadata_json, old_base, new_base)
            proj_row = inner_db.get(Project, project_id)
            if proj_row:
                proj_row.workspace_dir = str(new_base)
                vol = get_volume_identity(new_base)
                if vol:
                    proj_row.workspace_volume_serial = vol.volume_serial
                    proj_row.workspace_volume_label = vol.volume_label
            inner_db.commit()
            if proj_row:
                write_project_manifest(proj_row, new_base)

        register_project_workspace_dir(project_id, new_base)
        shutil.rmtree(old_base, ignore_errors=True)
        freed_gb = round(freed_bytes / (1024**3), 2)
        on_progress(1.0, f"Moved project to {new_base} (freed {freed_gb} GB from previous drive)!")
        return {
            "workspace_dir": str(new_base),
            "freed_gb": freed_gb,
            "deduplicated_raw_files": deduped_raw,
        }

    job = task_queue.submit(project_id=project_id, job_type="relocate_storage", runner=_run_relocate)
    return JobOut.model_validate(job)


@router.post("/{project_id}/scan-brand-references")
async def scan_project_brand_references(project_id: str, db: Session = Depends(get_db)):
    """Create `<working_folder>/_ai_brand_references/` if needed and analyze vehicle + logo photos via Vision."""
    project = db.get(Project, project_id)
    if not project:
        raise HTTPException(status_code=404, detail="Project not found")
    ws_raw = getattr(project, "workspace_dir", None)
    orig_folder = _derive_original_footage_folder(Path(ws_raw).resolve()) if ws_raw else None
    working_dir = Path(orig_folder) if (orig_folder and Path(orig_folder).is_dir()) else None
    broll_raw = getattr(project, "broll_folder_path", None)
    broll_dir = Path(broll_raw) if (broll_raw and Path(broll_raw).is_dir()) else None

    from app.services.brand_reference_engine import scan_and_index_local_brand_references

    return await run_in_threadpool(
        scan_and_index_local_brand_references,
        working_folder=working_dir,
        broll_folder=broll_dir,
        company_name=getattr(project, "company_name", "") or "",
        business_vertical=getattr(project, "business_vertical", "") or "",
        allow_vision=True,
    )


@router.delete("/{project_id}")
def delete_project(project_id: str, db: Session = Depends(get_db)):
    project = db.get(Project, project_id)
    if not project:
        raise HTTPException(status_code=404, detail="Project not found")

    storage = StorageManager()
    ws_dir = getattr(project, "workspace_dir", None)
    db.delete(project)
    db.commit()

    freed_bytes = storage.delete_project_storage_files(project_id, workspace_dir=ws_dir)
    orphan_sweep = storage.purge_orphaned_project_dirs(db)
    total_freed_mb = round(freed_bytes / (1024**2) + float(orphan_sweep["freed_mb"]), 2)
    return {"deleted": project_id, "freed_mb": total_freed_mb}
