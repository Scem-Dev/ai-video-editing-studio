"""Immutable versioned artifact and project media filesystem manager."""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import re
import shutil
from pathlib import Path
from typing import Any
from urllib.parse import quote

from pydantic import BaseModel
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.config import get_settings
from app.db.models import ArtifactVersion, Project

_PROJECT_WORKSPACE_CACHE: dict[str, Path | None] = {}
_MEDIA_SIGN_SECRET = hashlib.sha256(f"ai_studio_media_{Path(__file__).resolve()}".encode()).digest()


def sign_external_media_path(file_path: Path) -> str:
    norm = str(file_path.resolve()).lower().encode("utf-8")
    return hmac.new(_MEDIA_SIGN_SECRET, norm, hashlib.sha256).hexdigest()[:24]


def verify_external_media_path(file_path: Path, sig: str) -> bool:
    if not sig:
        return False
    expected = sign_external_media_path(file_path)
    return hmac.compare_digest(expected, sig)


def compute_studio_subfolder_inside_original(original_folder: Path, project_name: str, project_id: str) -> Path:
    """Create `<Original_Footage_Folder>/_ai_studio_data/<project_slug>/` to keep data separate & off C: drive."""
    resolved = original_folder.resolve()
    # Avoid nesting `_ai_studio_data/_ai_studio_data` if user picked an inner studio folder directly
    for parent in [resolved, *resolved.parents]:
        if parent.name == "_ai_studio_data":
            resolved = parent.parent
            break
    if resolved.name.endswith("_splits"):
        resolved = resolved.parent
    slug = re.sub(r"[^a-zA-Z0-9_-]+", "_", project_name.strip()).strip("_")[:28] or "project"
    short_id = project_id.replace("proj_", "")[:8]
    return resolved / "_ai_studio_data" / f"{slug}_{short_id}"


def register_project_workspace_dir(project_id: str, workspace_dir: str | Path | None) -> None:
    if workspace_dir:
        _PROJECT_WORKSPACE_CACHE[project_id] = Path(workspace_dir).resolve()
    else:
        _PROJECT_WORKSPACE_CACHE.pop(project_id, None)


def get_drive_free_gb(target_path: Path) -> float | None:
    from app.core.drive_resolver import is_drive_root_available, safe_exists

    if not is_drive_root_available(target_path):
        return None
    probe = target_path
    while not safe_exists(probe) and probe.parent != probe:
        probe = probe.parent
    if not safe_exists(probe):
        return None
    try:
        return round(shutil.disk_usage(probe).free / (1024**3), 2)
    except OSError:
        return None


def is_on_windows_system_drive(target_path: Path) -> bool:
    sys_drive = os.environ.get("SystemDrive", "C:").upper().rstrip("\\/")
    drive = target_path.resolve().drive.upper().rstrip("\\/")
    return bool(drive and drive == sys_drive)


def ensure_sufficient_disk_space(
    target_dir: Path, *, min_free_mb: int = 350, context_label: str = "video render"
) -> None:
    """Fail fast with a helpful actionable message before FFmpeg runs out of disk space mid-encode."""
    probe = target_dir
    while not probe.exists() and probe.parent != probe:
        probe = probe.parent
    try:
        free_mb = shutil.disk_usage(probe).free / (1024**2)
    except OSError:
        return
    if free_mb < min_free_mb:
        drive_lbl = probe.resolve().drive or str(probe)
        raise RuntimeError(
            f"Low disk space on {drive_lbl} ({free_mb:.0f} MB free; "
            f"need at least {min_free_mb} MB for {context_label}). "
            "Use 'Move Project Data to Original Footage Folder' at the top of the Studio to save "
            "all renders, proxies, and temp files inside your raw footage drive instead of C: drive."
        )


def sanitize_filename(name: str) -> str:
    stem = Path(name).stem
    suffix = Path(name).suffix.lower()
    safe_stem = re.sub(r"[^a-zA-Z0-9._-]+", "_", stem).strip("._") or "file"
    safe_suffix = re.sub(r"[^a-zA-Z0-9.]", "", suffix)[:16]
    return f"{safe_stem}{safe_suffix}"


class StorageManager:
    def __init__(self, root: Path | None = None) -> None:
        self.root = (root or get_settings().storage_path).resolve()
        for sub in ("projects", "local_stock", "stock_cache", "sfx_music", "3d_assets", "transcript_cache"):
            (self.root / sub).mkdir(parents=True, exist_ok=True)

    def _resolve_project_base(self, project_id: str) -> Path:
        from app.core.drive_resolver import reconcile_project_drives, safe_is_dir

        custom = _PROJECT_WORKSPACE_CACHE.get(project_id)
        if custom is not None and safe_is_dir(custom):
            return custom

        try:
            from app.db.database import SessionLocal

            with SessionLocal() as db:
                proj = db.get(Project, project_id)
                ws = getattr(proj, "workspace_dir", None) if proj else None
                if ws:
                    ws_p = Path(ws)
                    if not safe_is_dir(ws_p) and proj is not None:
                        reconcile_project_drives(db, proj)
                        ws = getattr(proj, "workspace_dir", None)
                    if ws:
                        custom = Path(ws).resolve()
                        _PROJECT_WORKSPACE_CACHE[project_id] = custom
        except Exception:  # noqa: BLE001
            pass
        return custom if custom is not None else (self.root / "projects" / project_id)

    @staticmethod
    def _dir_size_bytes(target: Path) -> int:
        if not target.exists():
            return 0
        total = 0
        for f in target.rglob("*"):
            try:
                if f.is_file():
                    total += f.stat().st_size
            except OSError:
                continue
        return total

    def delete_project_storage_files(
        self,
        project_id: str,
        workspace_dir: str | Path | None = None,
    ) -> int:
        """Delete ALL proxy, render, temp, and artifact files for `project_id` on C: AND inside `_ai_studio_data`."""
        freed = 0
        _PROJECT_WORKSPACE_CACHE.pop(project_id, None)

        c_dir = (self.root / "projects" / project_id).resolve()
        if c_dir.is_dir():
            freed += self._dir_size_bytes(c_dir)
            shutil.rmtree(c_dir, ignore_errors=True)

        if workspace_dir:
            ws_path = Path(workspace_dir).resolve()
            if ws_path.is_dir() and ws_path != self.root:
                is_safe_studio_dir = (
                    ws_path.parent.name == "_ai_studio_data"
                    or (self.root / "projects") in ws_path.parents
                    or (ws_path / "proxies").is_dir()
                    or (ws_path / "artifacts").is_dir()
                )
                if is_safe_studio_dir:
                    freed += self._dir_size_bytes(ws_path)
                    parent_holder = ws_path.parent
                    shutil.rmtree(ws_path, ignore_errors=True)
                    # Remove `_ai_studio_data` wrapper too if no other projects remain inside it
                    if parent_holder.name == "_ai_studio_data" and parent_holder.is_dir():
                        try:
                            if not any(parent_holder.iterdir()):
                                parent_holder.rmdir()
                        except OSError:
                            pass
        return freed

    def purge_orphaned_project_dirs(self, db: Session) -> dict[str, Any]:
        """Delete leftover `storage/projects/*` folders on C: drive whose project was already deleted."""
        active_ids = set(db.scalars(select(Project.id)).all())
        projects_root = self.root / "projects"
        removed: list[str] = []
        freed_bytes = 0
        if projects_root.is_dir():
            for entry in list(projects_root.iterdir()):
                if not entry.is_dir():
                    continue
                if entry.name not in active_ids:
                    freed_bytes += self._dir_size_bytes(entry)
                    shutil.rmtree(entry, ignore_errors=True)
                    removed.append(entry.name)
        return {
            "removed_project_dirs": removed,
            "freed_mb": round(freed_bytes / (1024**2), 2),
            "freed_gb": round(freed_bytes / (1024**3), 3),
        }

    def project_dir(self, project_id: str) -> Path:
        from app.core.drive_resolver import is_drive_root_available

        base = self._resolve_project_base(project_id)
        if not is_drive_root_available(base):
            raise RuntimeError(
                f"External drive for project storage is currently disconnected: {base}. "
                "Plug in the external hard disk and refresh or click 'Scan External Drives'."
            )
        for sub in ("raw", "proxies", "synced", "artifacts", "renders", "transcripts", "broll_cache", "_temp"):
            (base / sub).mkdir(parents=True, exist_ok=True)
        return base

    def temp_dir(self, project_id: str) -> Path:
        d = self.project_dir(project_id) / "_temp"
        d.mkdir(parents=True, exist_ok=True)
        return d

    def broll_cache_dir(self, project_id: str) -> Path:
        d = self.project_dir(project_id) / "broll_cache"
        d.mkdir(parents=True, exist_ok=True)
        return d

    def transcripts_dir(self, project_id: str) -> Path:
        return self.project_dir(project_id) / "transcripts"

    def transcript_cache_dir(self) -> Path:
        d = self.root / "transcript_cache"
        d.mkdir(parents=True, exist_ok=True)
        return d

    def raw_dir(self, project_id: str) -> Path:
        return self.project_dir(project_id) / "raw"

    def proxies_dir(self, project_id: str) -> Path:
        return self.project_dir(project_id) / "proxies"

    def synced_dir(self, project_id: str) -> Path:
        return self.project_dir(project_id) / "synced"

    def artifacts_dir(self, project_id: str) -> Path:
        return self.project_dir(project_id) / "artifacts"

    def renders_dir(self, project_id: str) -> Path:
        return self.project_dir(project_id) / "renders"

    def clip_intel_dir(self, project_id: str) -> Path:
        p = self.project_dir(project_id) / "clip_intel"
        p.mkdir(parents=True, exist_ok=True)
        return p

    def references_dir(self, project_id: str) -> Path:
        p = self.project_dir(project_id) / "references"
        p.mkdir(parents=True, exist_ok=True)
        return p

    def ensure_short_ai_proxy(
        self, project_id: str, proxy_candidate: str | Path | None, master_mp4: Path, tag: str
    ) -> Path:
        """Guarantee Stages 4 & 5 ONLY upload lightweight <=720p proxies (~3-6 MB) to Gemini, never full-res masters!"""
        if proxy_candidate:
            p_cand = Path(proxy_candidate)
            if p_cand.is_file() and p_cand.stat().st_size > 1024:
                return p_cand
        if not master_mp4.is_file():
            return master_mp4
        try:
            from app.core.ffmpeg_utils import probe_media
            from app.services.ingestion import generate_video_proxy

            info = probe_media(master_mp4)
            if min(info.width or 0, info.height or 0) <= 720 and master_mp4.stat().st_size <= 18 * 1024 * 1024:
                return master_mp4
            out_proxy = self.proxies_dir(project_id) / f"{tag}_proxy.mp4"
            if not (out_proxy.is_file() and out_proxy.stat().st_size > 1024):
                generate_video_proxy(master_mp4, out_proxy, max_height=720)
            return out_proxy if out_proxy.is_file() else master_mp4
        except Exception:  # noqa: BLE001
            return master_mp4

    def to_media_url(self, file_path: str | Path | None) -> str | None:
        if not file_path:
            return None
        path = Path(file_path).resolve()
        try:
            rel = path.relative_to(self.root).as_posix()
            return f"/media/{rel}"
        except ValueError:
            sig = sign_external_media_path(path)
            return f"/api/media-ext?p={quote(str(path), safe='')}&sig={sig}"

    def save_versioned_artifact(
        self,
        db: Session,
        project_id: str,
        artifact_type: str,
        payload: BaseModel | dict[str, Any],
        parent_version: int | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> ArtifactVersion:
        """Persist an immutable `<artifact_type>_v{n}.json` file and record it in SQLite."""
        stmt = select(func.max(ArtifactVersion.version)).where(
            ArtifactVersion.project_id == project_id,
            ArtifactVersion.artifact_type == artifact_type,
        )
        max_ver = db.scalar(stmt) or 0
        next_ver = max_ver + 1

        target = self.artifacts_dir(project_id) / f"{artifact_type}_v{next_ver}.json"
        if target.exists():
            raise FileExistsError(f"Immutable artifact already exists: {target}")

        data = payload.model_dump(mode="json") if isinstance(payload, BaseModel) else payload
        target.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")

        record = ArtifactVersion(
            project_id=project_id,
            artifact_type=artifact_type,
            version=next_ver,
            file_path=str(target),
            parent_version=parent_version,
            metadata_json=json.dumps(metadata) if metadata else None,
        )
        db.add(record)
        db.commit()
        db.refresh(record)
        return record

    def load_artifact_json(
        self,
        db: Session,
        project_id: str,
        artifact_type: str,
        version: int | None = None,
    ) -> tuple[ArtifactVersion, dict[str, Any]] | None:
        stmt = select(ArtifactVersion).where(
            ArtifactVersion.project_id == project_id,
            ArtifactVersion.artifact_type == artifact_type,
        )
        if version is not None:
            stmt = stmt.where(ArtifactVersion.version == version)
        else:
            stmt = stmt.order_by(ArtifactVersion.version.desc())
        record = db.scalars(stmt).first()
        if not record:
            return None
        from app.core.drive_resolver import reconcile_project_drives, resolve_path_across_drives, safe_is_file

        file_p = Path(record.file_path)
        if not safe_is_file(file_p):
            proj = db.get(Project, project_id)
            if proj is not None:
                reconcile_project_drives(db, proj)
                db.refresh(record)
                file_p = Path(record.file_path)
            if not safe_is_file(file_p):
                resolved, remapped, _ = resolve_path_across_drives(record.file_path, expect_dir=False)
                if remapped and resolved is not None:
                    file_p = resolved
        raw = file_p.read_text(encoding="utf-8")
        return record, json.loads(raw)

    def load_active_master_cut(
        self,
        db: Session,
        project_id: str,
        version: int | None = None,
    ) -> tuple[ArtifactVersion, dict[str, Any]] | None:
        """Load explicit `version`, else `project.active_master_cut_version`, else latest `master_cut`."""
        if version is not None:
            return self.load_artifact_json(db, project_id, "master_cut", version=version)
        proj = db.get(Project, project_id)
        active_ver = getattr(proj, "active_master_cut_version", None) if proj else None
        if active_ver is not None:
            loaded = self.load_artifact_json(db, project_id, "master_cut", version=int(active_ver))
            if loaded is not None:
                return loaded
        return self.load_artifact_json(db, project_id, "master_cut")

    def list_artifacts_for_master_cut(
        self,
        db: Session,
        project_id: str,
        artifact_type: str,
        master_cut_version: int,
        *,
        field_name: str = "master_cut_version",
    ) -> list[tuple[ArtifactVersion, dict[str, Any]]]:
        """Return all `(ArtifactVersion, parsed_dict)` rows (newest first) linked to `master_cut_version`."""
        stmt = (
            select(ArtifactVersion)
            .where(
                ArtifactVersion.project_id == project_id,
                ArtifactVersion.artifact_type == artifact_type,
            )
            .order_by(ArtifactVersion.version.desc())
        )
        matches: list[tuple[ArtifactVersion, dict[str, Any]]] = []
        for rec in db.scalars(stmt).all():
            p = Path(rec.file_path)
            if not p.is_file():
                continue
            try:
                data = json.loads(p.read_text(encoding="utf-8"))
            except Exception:  # noqa: BLE001
                continue
            if isinstance(data, dict) and int(data.get(field_name) or 0) == int(master_cut_version):
                matches.append((rec, data))
        return matches

    def load_artifact_for_master_cut(
        self,
        db: Session,
        project_id: str,
        artifact_type: str,
        master_cut_version: int,
        *,
        field_name: str = "master_cut_version",
    ) -> tuple[ArtifactVersion, dict[str, Any]] | None:
        """Load the newest artifact of `artifact_type` belonging to `master_cut_version`."""
        matches = self.list_artifacts_for_master_cut(
            db,
            project_id,
            artifact_type,
            master_cut_version,
            field_name=field_name,
        )
        return matches[0] if matches else None

    def resolve_selected_stitched_shorts(
        self,
        db: Session,
        project_id: str,
        *,
        selected_short_ids: list[str] | None = None,
    ) -> list[dict[str, Any]]:
        """Return ordered metadata for ONLY the selected stitched Shorts (never silently falls back to unselected!)."""
        proj = db.get(Project, project_id)
        if not proj:
            return []

        has_explicit_selection = False
        selected_ids: list[str] = []
        if selected_short_ids is not None:
            has_explicit_selection = True
            selected_ids = [str(x) for x in selected_short_ids if x]
        else:
            raw_sel = getattr(proj, "selected_short_ids_json", None)
            if raw_sel is not None:
                try:
                    parsed = json.loads(raw_sel)
                    if isinstance(parsed, list):
                        has_explicit_selection = True
                        selected_ids = [str(x) for x in parsed if x]
                except Exception:  # noqa: BLE001
                    selected_ids = []

        mc_rows = db.scalars(
            select(ArtifactVersion)
            .where(ArtifactVersion.project_id == project_id, ArtifactVersion.artifact_type == "master_cut")
            .order_by(ArtifactVersion.version.desc())
        ).all()

        latest_by_sid: dict[str, tuple[ArtifactVersion, dict[str, Any], dict[str, Any]]] = {}
        ordered_sids: list[str] = []
        for row in mc_rows:
            if not row.metadata_json:
                continue
            try:
                meta = json.loads(row.metadata_json)
                edl_data = json.loads(Path(row.file_path).read_text(encoding="utf-8"))
            except Exception:  # noqa: BLE001
                continue
            sid = meta.get("short_id")
            if sid and str(sid) not in latest_by_sid:
                latest_by_sid[str(sid)] = (row, edl_data, meta)
                ordered_sids.append(str(sid))

        ordered_sids.reverse()
        if has_explicit_selection:
            target_sids = [s for s in selected_ids if s in latest_by_sid]
        else:
            target_sids = ordered_sids

        out: list[dict[str, Any]] = []
        for sid in target_sids:
            rec, edl_data, meta = latest_by_sid[sid]
            out.append(
                {
                    "short_id": sid,
                    "title": str(meta.get("short_title") or sid),
                    "master_cut_version": rec.version,
                    "edl_rec": rec,
                    "edl_data": edl_data,
                    "edl_meta": meta,
                }
            )
        return out
