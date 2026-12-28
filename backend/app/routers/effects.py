"""Effects Registry catalog discovery & B-roll search API endpoints."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException, Query
from fastapi.responses import FileResponse

from app.services.brand_profiles import get_graphic_rotation_status
from app.services.broll_engine import resolve_broll_clip, search_local_stock
from app.services.effect_registry import get_effect_registry
from app.services.plugin_previews import ensure_plugin_preview_gif, generate_all_plugin_preview_gifs

router = APIRouter(prefix="/api/effects", tags=["effects"])


@router.get("")
def list_effects_catalog():
    registry = get_effect_registry()
    effects = registry.list_effects()
    categories = sorted({e.category for e in effects})
    return {
        "count": len(effects),
        "categories": categories,
        "tier1_index": [item.model_dump(mode="json") for item in registry.get_tier1_index()],
        "effects": [e.model_dump(mode="json") for e in effects],
    }


@router.get("/gallery")
def list_effects_gif_gallery(
    brand_id: str | None = Query(default=None),
    category: str | None = Query(default=None),
):
    """Return every motion graphic plugin with its looping sample preview GIF URL + 15-video rotation status."""
    registry = get_effect_registry()
    rot = get_graphic_rotation_status(brand_id=brand_id)
    blacklisted = set(rot["blacklisted"])
    cooling = set(rot["cooling_down"])
    usage_counts = rot["usage_counts"]

    items = []
    categories_set: set[str] = set()
    for m in registry.list_effects():
        categories_set.add(m.category)
        if category and m.category != category:
            continue
        items.append(
            {
                "id": m.id,
                "name": m.name,
                "category": m.category,
                "track": m.default_track,
                "description": m.ai_summary,
                "preview_gif_url": f"/api/effects/{m.id}/preview.gif",
                "is_blacklisted": m.id in blacklisted,
                "is_cooling_down": m.id in cooling,
                "usage_in_last_15": int(usage_counts.get(m.id, 0)),
                "is_learned_skill": m.id.startswith("learned_"),
                "default_parameters": {
                    k: v.get("default")
                    for k, v in ((m.parameters_schema or {}).get("properties", {})).items()
                    if isinstance(v, dict) and v.get("default") is not None
                },
            }
        )
    return {
        "count": len(items),
        "categories": sorted(categories_set),
        "rotation_status": rot,
        "items": items,
    }


@router.post("/previews/generate-all")
def generate_all_previews(force_refresh: bool = False):
    """Pre-generate looping sample preview GIFs for every plugin in `effects_registry/` ($0 local)."""
    return generate_all_plugin_preview_gifs(force_refresh=force_refresh)


@router.get("/{effect_id}/preview.gif")
def get_effect_preview_gif(effect_id: str, refresh: bool = False):
    """Serve looping sample animation GIF for `effect_id` (auto-generated on demand at $0)."""
    gif = ensure_plugin_preview_gif(effect_id, force_refresh=refresh)
    if gif is None or not gif.is_file():
        raise HTTPException(status_code=404, detail=f"Preview GIF unavailable for '{effect_id}'")
    return FileResponse(path=str(gif), media_type="image/gif", headers={"Cache-Control": "public, max-age=86400"})


@router.get("/color-palettes")
def list_color_palettes():
    """Return the curated Top-40 ColorHunt.co 6-color studio palettes + recent rotation history."""
    from app.core.color_palettes import list_all_palettes, load_recent_palette_history

    palettes = list_all_palettes()
    categories = sorted({str(p["category"]) for p in palettes})
    return {
        "count": len(palettes),
        "max_per_round_auto": 2,
        "categories": categories,
        "palettes": palettes,
        "recent_history": load_recent_palette_history(limit=12),
    }


@router.get("/{effect_id}")
def get_effect_manifest(effect_id: str):
    registry = get_effect_registry()
    reg = registry.get(effect_id)
    if not reg:
        raise HTTPException(status_code=404, detail=f"Effect '{effect_id}' not found in registry")
    return {
        "manifest": reg.manifest.model_dump(mode="json"),
        "has_python_renderer": reg.python_renderer_path is not None,
        "has_remotion_component": reg.remotion_component_path is not None,
    }


@router.get("/stock/search")
def search_stock(query: str, orientation: str = "landscape", min_duration_sec: float = 1.5):
    local = search_local_stock(query, orientation=orientation, min_duration_sec=min_duration_sec)
    resolved = resolve_broll_clip(
        query,
        min_duration_sec=min_duration_sec,
        width=1920 if orientation != "portrait" else 1080,
        height=1080 if orientation != "portrait" else 1920,
        allow_procedural_fallback=False,
    )
    return {
        "query": query,
        "local_matches": [
            {"source": a.source, "title": a.title, "path": str(a.path), "duration_sec": a.duration_sec} for a in local
        ],
        "resolved": (
            {"source": resolved.source, "title": resolved.title, "path": str(resolved.path)} if resolved else None
        ),
    }
