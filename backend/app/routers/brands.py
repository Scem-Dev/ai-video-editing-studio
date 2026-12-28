"""Brand Profiles & 15-Video Motion Graphic Rotation / Blacklist Router."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel, Field

from app.services.brand_profiles import (
    BrandProfile,
    delete_brand_profile,
    get_graphic_rotation_status,
    list_brand_profiles,
    set_effect_blacklist,
    upsert_brand_profile,
)

router = APIRouter(prefix="/api/brands", tags=["brands"])


class BrandProfileUpsert(BaseModel):
    brand_id: str | None = None
    name: str = Field(..., min_length=1, max_length=120)
    default_broll_folder: str | None = None
    default_comedy_memes_folder: str | None = None
    primary_hex: str = "#6366f1"
    accent_hex: str = "#10b981"
    font_style: str = "modern_sans"
    default_audio_preset: str = "stage_mic_hall"
    logo_path: str | None = None
    rotation_window_videos: int = Field(default=15, ge=3, le=60)


class BlacklistEffectRequest(BaseModel):
    effect_id: str = Field(..., min_length=1)
    blacklisted: bool = True
    brand_id: str | None = None


@router.get("", response_model=list[BrandProfile])
def get_all_brands() -> list[BrandProfile]:
    return list_brand_profiles()


@router.post("", response_model=BrandProfile)
def create_or_update_brand(body: BrandProfileUpsert) -> BrandProfile:
    return upsert_brand_profile(body.model_dump())


@router.delete("/{brand_id}")
def remove_brand(brand_id: str) -> dict:
    ok = delete_brand_profile(brand_id)
    if not ok:
        raise HTTPException(status_code=404, detail="Brand profile not found")
    return {"deleted": True, "brand_id": brand_id}


@router.get("/rotation")
def read_rotation_status(brand_id: str | None = Query(default=None)) -> dict:
    return get_graphic_rotation_status(brand_id=brand_id)


@router.post("/blacklist")
def toggle_effect_blacklist(body: BlacklistEffectRequest) -> dict:
    updated = set_effect_blacklist(body.effect_id, blacklisted=body.blacklisted, brand_id=body.brand_id)
    return {"effect_id": body.effect_id, "blacklisted": body.blacklisted, "all_blacklisted": updated}
