"""Shared delivery helper: export rendered videos to Final_Edited_Videos/ and AI_Check_Under_20MB/ (<20MB)."""

from __future__ import annotations

import logging
import os
import shutil
import uuid
from pathlib import Path
from typing import Any

from app.core.storage import StorageManager
from app.db.models import MediaAsset, Project
from app.schemas.transcript import TranscriptDocument
from app.services.autopilot import (
    _resolve_working_dir,
    _safe_video_filename,
    compress_video_under_mb,
)
from app.services.fcpxml_exporter import build_srt_subtitles

logger = logging.getLogger(__name__)


def resolve_project_delivery_folders(
    project: Project,
    raw_assets: list[MediaAsset],
    storage: StorageManager,
) -> dict[str, Path]:
    """Return canonical working-folder output paths used by BOTH Autopilot and Normal Step-by-Step mode."""
    working_dir = _resolve_working_dir(project, raw_assets, storage)
    return {
        "working_dir": working_dir,
        "final_edited_dir": working_dir / "Final_Edited_Videos",
        "ai_check_dir": working_dir / "AI_Check_Under_20MB",
        "davinci_exports_dir": working_dir / "DaVinci_Resolve_Exports",
    }


def _safe_copy_file(src: Path, dest: Path) -> Path:
    """Copy `src` to `dest` via a staging temp file; fall back to `_v2` suffix if Windows holds a lock on `dest`."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    staging = dest.parent / f".staging_{uuid.uuid4().hex[:8]}_{dest.name}"
    shutil.copy2(src, staging)
    try:
        os.replace(staging, dest)
        return dest
    except OSError:
        alt = dest.with_name(f"{dest.stem}_new_{uuid.uuid4().hex[:4]}{dest.suffix}")
        try:
            os.replace(staging, alt)
            return alt
        except OSError:
            staging.unlink(missing_ok=True)
            raise


def deliver_rendered_video_to_working_folders(
    rendered_mp4: Path,
    *,
    title: str,
    index: int,
    working_dir: Path,
    stitched_transcript: TranscriptDocument | None = None,
    subtitles_enabled: bool = True,
    subtitle_mode: str = "english_clause",
    max_ai_check_mb: float = 18.0,
) -> dict[str, Any]:
    """Export full master MP4 -> `Final_Edited_Videos/` AND guaranteed <20MB copy -> `AI_Check_Under_20MB/`."""
    final_dir = working_dir / "Final_Edited_Videos"
    ai_dir = working_dir / "AI_Check_Under_20MB"
    final_dir.mkdir(parents=True, exist_ok=True)
    ai_dir.mkdir(parents=True, exist_ok=True)

    clean_name = _safe_video_filename(max(1, int(index)), title or rendered_mp4.stem)
    final_dest = _safe_copy_file(rendered_mp4, final_dir / clean_name)

    ai_target = ai_dir / final_dest.name
    comp_info = compress_video_under_mb(rendered_mp4, ai_target, max_mb=max_ai_check_mb)
    ai_dest = Path(str(comp_info["path"]))

    if subtitles_enabled and stitched_transcript is not None:
        try:
            srt_text = build_srt_subtitles(stitched_transcript, subtitle_mode=subtitle_mode)
            if srt_text.strip():
                final_dest.with_suffix(".srt").write_text(srt_text, encoding="utf-8")
                ai_dest.with_suffix(".srt").write_text(srt_text, encoding="utf-8")
        except Exception as exc:  # noqa: BLE001
            logger.debug("SRT sidecar write skipped: %s", exc)

    final_mb = round(final_dest.stat().st_size / (1024 * 1024), 2) if final_dest.is_file() else 0.0
    ai_mb = round(ai_dest.stat().st_size / (1024 * 1024), 2) if ai_dest.is_file() else 0.0
    return {
        "final_path": str(final_dest),
        "final_mb": final_mb,
        "ai_check_path": str(ai_dest),
        "ai_check_mb": ai_mb,
        "compressed": bool(comp_info.get("compressed")),
        "final_edited_folder": str(final_dir),
        "ai_check_under_20mb_folder": str(ai_dir),
    }
