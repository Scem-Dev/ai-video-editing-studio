"""Face Detection, Renaming (`Person_Name__Business_Vertical.jpg`), and B-Roll Speaker Linking API."""

from __future__ import annotations

from pathlib import Path

from fastapi import APIRouter, Depends, HTTPException, status
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.queue import ProgressCallback, task_queue
from app.core.storage import StorageManager
from app.db.database import SessionLocal, get_db
from app.db.models import MediaAsset, Project
from app.schemas.media import JobOut
from app.services.face_library import (
    delete_face_identity,
    rename_face_identity,
    resolve_faces_folder,
    scan_and_catalog_faces,
    sync_faces_folder_from_disk,
)

router = APIRouter(prefix="/api/projects/{project_id}/faces", tags=["faces"])


class RenameFaceRequest(BaseModel):
    person_name: str = Field(min_length=1, max_length=100)
    business_vertical: str = Field(default="", max_length=100)


def _project_folders(project: Project, storage: StorageManager) -> tuple[Path | None, Path | None, Path]:
    ws_raw = getattr(project, "workspace_dir", None)
    working_dir = (
        Path(ws_raw).parent.parent
        if ws_raw and Path(ws_raw).parent.name == "_ai_studio_data"
        else (Path(ws_raw).parent if ws_raw else None)
    )
    broll_dir = Path(project.broll_folder_path) if getattr(project, "broll_folder_path", None) else None
    faces_dir = resolve_faces_folder(
        explicit_faces_folder=getattr(project, "faces_folder_path", None),
        working_folder=working_dir,
        fallback_dir=storage.project_dir(project.id),
    )
    return working_dir, broll_dir, faces_dir


@router.get("")
def list_project_faces(project_id: str, db: Session = Depends(get_db)):
    from app.core.drive_resolver import reconcile_project_drives

    project = db.get(Project, project_id)
    if not project:
        raise HTTPException(status_code=404, detail="Project not found")
    reconcile_project_drives(db, project)
    storage = StorageManager()
    _, _, faces_dir = _project_folders(project, storage)
    if project.faces_folder_path != str(faces_dir):
        project.faces_folder_path = str(faces_dir)
        db.commit()

    idx = sync_faces_folder_from_disk(faces_dir)
    return {
        "faces_folder": str(faces_dir),
        "total_faces": len(idx.faces),
        "named_faces": sum(1 for f in idx.faces if f.is_named),
        "faces": [
            {
                "face_id": f.face_id,
                "filename": f.filename,
                "file_path": f.file_path,
                "person_name": f.person_name,
                "business_vertical": f.business_vertical,
                "is_named": f.is_named,
                "display_label": f.display_label,
                "sample_source_clip": f.sample_source_clip,
                "matched_clips_count": len(f.matched_clip_paths),
                "image_url": f"/api/projects/{project_id}/faces/{f.face_id}/image?v={abs(hash(f.filename)) % 100000}",
            }
            for f in idx.faces
        ],
    }


@router.post("/scan", response_model=JobOut, status_code=status.HTTP_202_ACCEPTED)
async def scan_project_faces(project_id: str, db: Session = Depends(get_db)):
    """Detect distinct faces across Working & B-Roll clips, save portraits into Faces Folder, and tag clips ($0)."""
    project = db.get(Project, project_id)
    if not project:
        raise HTTPException(status_code=404, detail="Project not found")
    storage = StorageManager()
    working_dir, broll_dir, faces_dir = _project_folders(project, storage)
    if not project.faces_folder_path:
        project.faces_folder_path = str(faces_dir)
        db.commit()

    def _run(on_progress: ProgressCallback) -> dict:
        with SessionLocal() as inner_db:
            assets = inner_db.scalars(select(MediaAsset).where(MediaAsset.project_id == project_id)).all()
            extra_vids = [
                Path(a.original_path)
                for a in assets
                if a.original_path and Path(a.original_path).is_file() and a.role in ("raw_video", "user_b_roll")
            ]
        return scan_and_catalog_faces(
            faces_folder=faces_dir,
            working_folder=working_dir,
            broll_folder=broll_dir,
            extra_video_paths=extra_vids,
            on_progress=on_progress,
        )

    job = task_queue.submit(project_id=project_id, job_type="face_scan", runner=_run)
    return JobOut.model_validate(job)


@router.patch("/{face_id}")
def rename_project_face(
    project_id: str,
    face_id: str,
    body: RenameFaceRequest,
    db: Session = Depends(get_db),
):
    """Rename a detected face file on disk to `<Person_Name>__<Business_Vertical>.jpg` and refresh B-roll face tags."""
    project = db.get(Project, project_id)
    if not project:
        raise HTTPException(status_code=404, detail="Project not found")
    storage = StorageManager()
    working_dir, broll_dir, faces_dir = _project_folders(project, storage)
    try:
        updated = rename_face_identity(
            faces_dir,
            face_id,
            person_name=body.person_name,
            business_vertical=body.business_vertical,
            working_folder=working_dir,
            broll_folder=broll_dir,
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    ver_hash = abs(hash(updated.filename)) % 100000
    return {
        "face_id": updated.face_id,
        "filename": updated.filename,
        "file_path": updated.file_path,
        "person_name": updated.person_name,
        "business_vertical": updated.business_vertical,
        "display_label": updated.display_label,
        "image_url": f"/api/projects/{project_id}/faces/{updated.face_id}/image?v={ver_hash}",
    }


@router.delete("/{face_id}")
def delete_project_face(project_id: str, face_id: str, db: Session = Depends(get_db)):
    project = db.get(Project, project_id)
    if not project:
        raise HTTPException(status_code=404, detail="Project not found")
    storage = StorageManager()
    _, _, faces_dir = _project_folders(project, storage)
    removed = delete_face_identity(faces_dir, face_id)
    if not removed:
        raise HTTPException(status_code=404, detail="Face not found")
    return {"deleted": True, "face_id": face_id}


@router.get("/{face_id}/image")
def get_project_face_image(project_id: str, face_id: str, db: Session = Depends(get_db)):
    project = db.get(Project, project_id)
    if not project:
        raise HTTPException(status_code=404, detail="Project not found")
    storage = StorageManager()
    _, _, faces_dir = _project_folders(project, storage)
    idx = sync_faces_folder_from_disk(faces_dir)
    entry = next((f for f in idx.faces if f.face_id == face_id), None)
    if not entry or not Path(entry.file_path).is_file():
        raise HTTPException(status_code=404, detail="Face image not found")
    return FileResponse(path=entry.file_path, media_type="image/jpeg")
