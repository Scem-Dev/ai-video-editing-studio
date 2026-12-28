"""System health endpoint verifying FFmpeg, storage, and configuration."""

from __future__ import annotations

from fastapi import APIRouter

from app.config import get_settings
from app.core.ffmpeg_utils import check_ffmpeg_health

router = APIRouter(prefix="/api/health", tags=["health"])


@router.get("")
def get_health():
    settings = get_settings()
    ff = check_ffmpeg_health()
    return {
        "status": "ok" if (ff["ffmpeg_ok"] and ff["ffprobe_ok"]) else "degraded",
        "ffmpeg": ff,
        "ai_provider": settings.ai_provider,
        "gemini_configured": bool(settings.gemini_api_key and settings.gemini_api_key != "your_gemini_api_key_here"),
        "storage_root": str(settings.storage_path),
        "effects_registry_dir": str(settings.effects_registry_path),
    }
