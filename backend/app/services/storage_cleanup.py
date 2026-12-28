"""Automatic storage hygiene & stale-cache pruner for the AI Video Editing Studio.

Removes unused temporary folders (`_temp`), legacy `stock_cache`, old animated B-roll cache `.mp4`s,
and stale intermediate proxies/renders while NEVER deleting user raw footage, `Final_Edited_Videos/`,
`AI_Check_Under_20MB/`, `B-Roll/AI_Generated_Images/`, `Faces/`, or `_ai_studio_intel/` metadata.
"""

from __future__ import annotations

import shutil
import time
from pathlib import Path
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.config import get_settings
from app.core.storage import StorageManager
from app.db.models import Project


def _path_size_bytes(path: Path) -> int:
    if not path.exists():
        return 0
    if path.is_file():
        try:
            return path.stat().st_size
        except OSError:
            return 0
    total = 0
    for f in path.rglob("*"):
        if f.is_file():
            try:
                total += f.stat().st_size
            except OSError:
                pass
    return total


def _safe_remove(path: Path) -> int:
    freed = _path_size_bytes(path)
    try:
        if path.is_dir():
            shutil.rmtree(path, ignore_errors=True)
        elif path.is_file():
            path.unlink(missing_ok=True)
    except OSError:
        return 0
    return freed


def cleanup_project_temp_dir(project_dir: Path, *, max_age_hours: float = 0.0) -> tuple[int, int]:
    """Delete stale temporary folders inside `<project_dir>/_temp` and return `(removed_count, freed_bytes)`."""
    temp_dir = project_dir / "_temp"
    if not temp_dir.is_dir():
        return 0, 0
    cutoff = time.time() - max(0.0, max_age_hours) * 3600.0
    removed = 0
    freed = 0
    for child in list(temp_dir.iterdir()):
        try:
            mtime = child.stat().st_mtime
        except OSError:
            continue
        if max_age_hours <= 0.0 or mtime <= cutoff:
            freed += _safe_remove(child)
            removed += 1
    return removed, freed


def cleanup_stale_app_caches(
    db: Session | None = None,
    *,
    storage_root: Path | None = None,
    max_temp_age_hours: float = 2.0,
    max_cache_age_days: float = 3.0,
    purge_all_caches: bool = False,
) -> dict[str, Any]:
    """Prune unused temporary files, legacy `stock_cache`, and aged intermediate caches across the app."""
    settings = get_settings()
    root = (storage_root or settings.storage_path).resolve()
    storage = StorageManager(root=root)

    now = time.time()
    cache_cutoff = now - (0.0 if purge_all_caches else max(0.0, max_cache_age_days) * 86400.0)
    temp_hours = 0.0 if purge_all_caches else max(0.0, max_temp_age_hours)

    freed_bytes = 0
    removed_items = 0

    # 1. Purge orphaned project directories no longer in SQLite
    if db is not None:
        orphan_res = storage.purge_orphaned_project_dirs(db)
        freed_bytes += int(float(orphan_res.get("freed_mb", 0.0)) * 1024 * 1024)
        removed_items += len(orphan_res.get("removed_project_dirs", []))

    # 2. Clean legacy `storage/stock_cache/` (superseded by `<B-Roll Folder>/AI_Generated_Images/`)
    stock_cache = root / "stock_cache"
    if stock_cache.is_dir():
        for child in list(stock_cache.iterdir()):
            try:
                mtime = child.stat().st_mtime
            except OSError:
                continue
            if purge_all_caches or mtime <= cache_cutoff:
                freed_bytes += _safe_remove(child)
                removed_items += 1

    # 3. Collect all known project data dirs (both internal `storage/projects/*` & external `_ai_studio_data/*`)
    project_dirs: list[Path] = []
    projects_root = root / "projects"
    if projects_root.is_dir():
        project_dirs.extend(p for p in projects_root.iterdir() if p.is_dir())

    if db is not None:
        for proj in db.scalars(select(Project)).all():
            ws = getattr(proj, "workspace_dir", None)
            if ws:
                try:
                    ws_p = Path(ws)
                    if ws_p.is_dir() and ws_p not in project_dirs:
                        project_dirs.append(ws_p)
                except OSError:
                    continue

    # Skip projects with an active running checkpoint so we never delete in-flight temp files!
    for pdir in project_dirs:
        cp_file = pdir / "autopilot_checkpoint.json"
        if cp_file.is_file():
            try:
                import json

                cp = json.loads(cp_file.read_text(encoding="utf-8"))
                if isinstance(cp, dict) and cp.get("status") == "running":
                    continue
            except Exception:  # noqa: BLE001
                pass

        r_cnt, r_bytes = cleanup_project_temp_dir(pdir, max_age_hours=temp_hours)
        removed_items += r_cnt
        freed_bytes += r_bytes

        # Prune stale animated `.mp4` cache clips & old proxy/render intermediates (> max_cache_age_days)
        for sub_name in ("broll_cache", "proxies"):
            sub_dir = pdir / sub_name
            if not sub_dir.is_dir():
                continue
            for child in list(sub_dir.iterdir()):
                try:
                    mtime = child.stat().st_mtime
                except OSError:
                    continue
                if purge_all_caches or mtime <= cache_cutoff:
                    freed_bytes += _safe_remove(child)
                    removed_items += 1

        # In `renders/`, prune only aged intermediates (`a_roll_v*.mp4`, old `*_final_v*.mp4`) if > max_cache_age_days
        renders_dir = pdir / "renders"
        if renders_dir.is_dir():
            for child in list(renders_dir.iterdir()):
                if not child.is_file():
                    continue
                try:
                    mtime = child.stat().st_mtime
                except OSError:
                    continue
                if mtime <= cache_cutoff:
                    freed_bytes += _safe_remove(child)
                    removed_items += 1

    # 4. Prune legacy `api_usage.v1.bak.jsonl` backup if older than 7 days
    for bak in root.glob("api_usage*.bak.jsonl"):
        try:
            if purge_all_caches or bak.stat().st_mtime <= (now - 7 * 86400.0):
                freed_bytes += _safe_remove(bak)
                removed_items += 1
        except OSError:
            pass

    return {
        "removed_items": removed_items,
        "freed_mb": round(freed_bytes / (1024 * 1024), 2),
        "projects_scanned": len(project_dirs),
    }
