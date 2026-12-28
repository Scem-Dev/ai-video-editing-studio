"""Media Pool Indexer: summarizes user_b_roll & cutaway_library assets into immutable `media_pool_v{n}.json`."""

from __future__ import annotations

import json
import re
from pathlib import Path

from app.ai import AIProvider, get_ai_provider
from app.config import get_settings
from app.core.cost_tracker import api_cost_context
from app.db.models import MediaAsset
from app.schemas.media_pool import IndexedMediaItem, MediaPoolDocument


def _classify_orient(w: int | None, h: int | None) -> str:
    if not w or not h:
        return "portrait"
    if w > h * 1.05:
        return "landscape"
    if h > w * 1.05:
        return "portrait"
    return "square"


def _stem_tags(filename: str) -> list[str]:
    stem = Path(filename).stem.lower()
    raw = [t for t in re.split(r"[^a-z0-9]+", stem) if len(t) >= 2]
    return list(dict.fromkeys(raw))[:10]


def index_project_media_pool(
    project_id: str,
    assets: list[MediaAsset],
    *,
    provider: AIProvider | None = None,
) -> MediaPoolDocument:
    """Summarize user_b_roll & cutaway_library assets using AIProvider (with fast deterministic fallback)."""
    settings = get_settings()
    ai = provider or get_ai_provider()
    pool_assets = [a for a in assets if a.role in ("user_b_roll", "cutaway_library")]
    if not pool_assets:
        return MediaPoolDocument(project_id=project_id, items=[])

    items: list[IndexedMediaItem] = []
    for asset in pool_assets:
        src = Path(asset.proxy_path or asset.original_path)
        is_image = src.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp"}
        orient = _classify_orient(asset.width, asset.height)
        dur = float(asset.duration_sec or (3.0 if is_image else 2.5))
        tags = _stem_tags(asset.filename)
        kind_label = "Cutaway visual" if asset.role == "cutaway_library" else "User B-roll clip"
        desc = f"{kind_label}: {Path(asset.filename).stem.replace('_', ' ')}"
        mood = "energetic" if asset.role == "cutaway_library" else "cinematic"
        best_start = 0.0
        best_end = round(min(dur, 4.0), 2)

        is_small_enough = src.is_file() and src.stat().st_size <= 60 * 1024 * 1024
        if not is_image and is_small_enough and settings.ai_provider.lower() != "mock":
            try:
                sys_prompt = (
                    "You are a B-roll footage librarian. Watch this short clip and describe its visual contents, "
                    "mood, searchable tags, and best 2-4s highlight window. Return ONLY valid IndexedMediaItem JSON."
                )
                meta = {
                    "asset_id": asset.id,
                    "role": asset.role,
                    "filename": asset.filename,
                    "file_path": asset.original_path,
                    "media_type": "video",
                    "orientation": orient,
                    "duration_sec": dur,
                }
                user_prompt = f"Analyze this clip and return IndexedMediaItem JSON:\n```json\n{json.dumps(meta)}\n```"
                with api_cost_context(project_id, "media_indexer"):
                    analyzed = ai.analyze_video_structured(
                        video_path=src,
                        system_prompt=sys_prompt,
                        user_prompt=user_prompt,
                        response_model=IndexedMediaItem,
                        model=settings.gemini_model_transcribe,
                    )
                items.append(
                    analyzed.model_copy(
                        update={
                            "asset_id": asset.id,
                            "role": asset.role,  # type: ignore[arg-type]
                            "filename": asset.filename,
                            "file_path": asset.original_path,
                            "media_type": "video",
                            "orientation": orient,  # type: ignore[arg-type]
                            "duration_sec": dur,
                        }
                    )
                )
                continue
            except Exception:  # noqa: BLE001
                pass

        items.append(
            IndexedMediaItem(
                asset_id=asset.id,
                role=asset.role,  # type: ignore[arg-type]
                filename=asset.filename,
                file_path=asset.original_path,
                media_type="image" if is_image else "video",
                orientation=orient,  # type: ignore[arg-type]
                duration_sec=dur,
                description=desc,
                mood=mood,
                tags=tags or ["broll", "visual"],
                best_start_sec=best_start,
                best_end_sec=best_end,
            )
        )

    return MediaPoolDocument(project_id=project_id, items=items)
