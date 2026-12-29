"""Client/Brand Profiles (`brand_profiles.json`) and 15-Video Motion Graphic Rotation & Blacklist Engine."""

from __future__ import annotations

import json
import uuid
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from app.config import get_settings


class BrandProfile(BaseModel):
    brand_id: str
    name: str
    default_broll_folder: str | None = None
    default_comedy_memes_folder: str | None = None
    primary_hex: str = "#6366f1"
    accent_hex: str = "#10b981"
    font_style: str = "modern_sans"
    default_audio_preset: str = "stage_mic_hall"
    logo_path: str | None = None
    phone: str = ""
    email: str = ""
    website: str = ""
    tagline: str = "Let's Create Something Amazing"
    rotation_window_videos: int = Field(default=15, ge=3, le=60)
    created_at: str = Field(default_factory=lambda: datetime.now(UTC).isoformat())


class GraphicRotationRecord(BaseModel):
    video_id: str
    timestamp: str = Field(default_factory=lambda: datetime.now(UTC).isoformat())
    effects: list[str] = Field(default_factory=list)


class GraphicRotationState(BaseModel):
    # Keyed by `brand_id` (or `"global"`)
    history_by_brand: dict[str, list[GraphicRotationRecord]] = Field(default_factory=dict)
    blacklisted_global: list[str] = Field(default_factory=list)
    blacklisted_by_brand: dict[str, list[str]] = Field(default_factory=dict)


def _skills_dir(storage_root: Path | None = None) -> Path:
    base = (storage_root or get_settings().storage_path) / "learned_skills"
    base.mkdir(parents=True, exist_ok=True)
    return base


def _brands_file(storage_root: Path | None = None) -> Path:
    return _skills_dir(storage_root) / "brand_profiles.json"


def _rotation_file(storage_root: Path | None = None) -> Path:
    return _skills_dir(storage_root) / "graphic_rotation.json"


def reconcile_brand_profile_drives(
    storage_root: Path | None = None,
    *,
    mounts: Any = None,
) -> int:
    """Remap stale external drive letters in `brand_profiles.json` (`default_broll_folder`, memes, logo)."""
    from app.core.drive_resolver import resolve_path_across_drives

    p = _brands_file(storage_root)
    if not p.is_file():
        return 0
    try:
        raw = json.loads(p.read_text(encoding="utf-8"))
        items = [BrandProfile.model_validate(item) for item in raw]
    except Exception:  # noqa: BLE001
        return 0

    changed_brands = 0
    for b in items:
        b_changed = False
        for attr, expect_dir in (
            ("default_broll_folder", True),
            ("default_comedy_memes_folder", True),
            ("logo_path", False),
        ):
            val = getattr(b, attr, None)
            if not val:
                continue
            resolved, remapped, _ = resolve_path_across_drives(val, expect_dir=expect_dir, mounts=mounts)
            if remapped and resolved is not None and str(resolved) != val:
                setattr(b, attr, str(resolved))
                b_changed = True
        if b_changed:
            changed_brands += 1

    if changed_brands:
        _save_brand_profiles(items, storage_root)
    return changed_brands


def list_brand_profiles(storage_root: Path | None = None) -> list[BrandProfile]:
    p = _brands_file(storage_root)
    if not p.is_file():
        return []
    reconcile_brand_profile_drives(storage_root=storage_root)
    try:
        raw = json.loads(p.read_text(encoding="utf-8"))
        return [BrandProfile.model_validate(item) for item in raw]
    except Exception:  # noqa: BLE001
        return []


def _save_brand_profiles(items: list[BrandProfile], storage_root: Path | None = None) -> None:
    p = _brands_file(storage_root)
    p.write_text(json.dumps([b.model_dump(mode="json") for b in items], indent=2), encoding="utf-8")


def get_brand_profile(brand_id: str | None, storage_root: Path | None = None) -> BrandProfile | None:
    if not brand_id:
        return None
    for b in list_brand_profiles(storage_root):
        if b.brand_id == brand_id:
            return b
    return None


def upsert_brand_profile(data: dict[str, Any], storage_root: Path | None = None) -> BrandProfile:
    items = list_brand_profiles(storage_root)
    bid = str(data.get("brand_id") or "").strip() or f"brand_{uuid.uuid4().hex[:8]}"
    existing = next((b for b in items if b.brand_id == bid), None)
    merged = {**(existing.model_dump() if existing else {}), **data, "brand_id": bid}
    profile = BrandProfile.model_validate(merged)
    items = [b for b in items if b.brand_id != bid]
    items.append(profile)
    _save_brand_profiles(items, storage_root)
    return profile


def delete_brand_profile(brand_id: str, storage_root: Path | None = None) -> bool:
    items = list_brand_profiles(storage_root)
    kept = [b for b in items if b.brand_id != brand_id]
    if len(kept) == len(items):
        return False
    _save_brand_profiles(kept, storage_root)
    return True


def _load_rotation_state(storage_root: Path | None = None) -> GraphicRotationState:
    p = _rotation_file(storage_root)
    if not p.is_file():
        return GraphicRotationState()
    try:
        return GraphicRotationState.model_validate_json(p.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return GraphicRotationState()


def _save_rotation_state(state: GraphicRotationState, storage_root: Path | None = None) -> None:
    p = _rotation_file(storage_root)
    p.write_text(state.model_dump_json(indent=2), encoding="utf-8")


def record_rendered_video_effects(
    *,
    video_id: str,
    effect_ids: list[str],
    brand_id: str | None = None,
    storage_root: Path | None = None,
) -> None:
    """Log the motion graphic plugins used in a video so 15-video rotation stays fresh."""
    key = brand_id or "global"
    state = _load_rotation_state(storage_root)
    unique_fx = sorted({e for e in effect_ids if e not in ("dynamic_captions", "b_roll_overlay")})
    if not unique_fx:
        return
    hist = list(state.history_by_brand.get(key, []))
    hist = [rec for rec in hist if rec.video_id != video_id]
    hist.append(GraphicRotationRecord(video_id=video_id, effects=unique_fx))
    state.history_by_brand[key] = hist[-45:]
    _save_rotation_state(state, storage_root)


def set_effect_blacklist(
    effect_id: str,
    *,
    blacklisted: bool = True,
    brand_id: str | None = None,
    storage_root: Path | None = None,
) -> list[str]:
    """Permanently blacklist (or restore) a motion graphic plugin the user dislikes."""
    state = _load_rotation_state(storage_root)
    if brand_id:
        cur = set(state.blacklisted_by_brand.get(brand_id, []))
        if blacklisted:
            cur.add(effect_id)
        else:
            cur.discard(effect_id)
        state.blacklisted_by_brand[brand_id] = sorted(cur)
        _save_rotation_state(state, storage_root)
        return state.blacklisted_by_brand[brand_id]

    cur_g = set(state.blacklisted_global)
    if blacklisted:
        cur_g.add(effect_id)
    else:
        cur_g.discard(effect_id)
    state.blacklisted_global = sorted(cur_g)
    _save_rotation_state(state, storage_root)
    return state.blacklisted_global


def get_graphic_rotation_status(
    *,
    brand_id: str | None = None,
    rotation_window: int | None = None,
    storage_root: Path | None = None,
) -> dict[str, Any]:
    """Compute blacklisted plugins, 15-video usage counts, and cooling-down plugins for automatic rotation."""
    state = _load_rotation_state(storage_root)
    key = brand_id or "global"
    brand = get_brand_profile(brand_id, storage_root=storage_root)
    window = rotation_window or (brand.rotation_window_videos if brand else 15)

    recent = state.history_by_brand.get(key, [])[-window:]
    counts: Counter[str] = Counter()
    for rec in recent:
        for fx in rec.effects:
            counts[fx] += 1

    blacklisted = sorted(set(state.blacklisted_global) | set(state.blacklisted_by_brand.get(key, [])))
    # After a 15-video batch (or once a plugin appears in >= 45% of recent videos, min 5), put it on cooldown!
    cooldown_threshold = max(4, int(round(window * 0.4)))
    cooling_down = sorted(fx for fx, cnt in counts.items() if cnt >= cooldown_threshold and fx not in blacklisted)

    return {
        "brand_key": key,
        "rotation_window_videos": window,
        "videos_in_window": len(recent),
        "blacklisted": blacklisted,
        "cooling_down": cooling_down,
        "usage_counts": dict(counts),
    }


def rotate_candidate_effects(
    candidate_ids: list[str],
    all_registry_ids: list[str],
    *,
    brand_id: str | None = None,
    storage_root: Path | None = None,
) -> list[str]:
    """Remove blacklisted plugins and rotate cooling-down plugins out for fresh ones after a 15-video cycle."""
    status = get_graphic_rotation_status(brand_id=brand_id, storage_root=storage_root)
    blocked = set(status["blacklisted"])
    cooling = set(status["cooling_down"])
    always_keep = {"dynamic_captions", "b_roll_overlay"}

    kept: list[str] = []
    rotated_out = 0
    for cid in candidate_ids:
        if cid in always_keep:
            kept.append(cid)
            continue
        if cid in blocked:
            rotated_out += 1
            continue
        if cid in cooling:
            rotated_out += 1
            continue
        kept.append(cid)

    # Backfill rotated-out slots with fresh unused plugins from the full 98+ registry!
    if rotated_out > 0:
        counts = status["usage_counts"]
        fresh_pool = [
            eid
            for eid in all_registry_ids
            if eid not in kept and eid not in blocked and eid not in cooling and eid not in always_keep
        ]
        fresh_pool.sort(key=lambda eid: counts.get(eid, 0))
        kept.extend(fresh_pool[: max(rotated_out, 4)])

    return list(dict.fromkeys(kept))
