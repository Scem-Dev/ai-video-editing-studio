"""System health & hardware auto-setup endpoints verifying FFmpeg, GPU/VRAM capabilities, Ollama, and storage."""

from __future__ import annotations

from fastapi import APIRouter
from pydantic import BaseModel

from app.ai.gemini_provider import get_free_tier_cooldown_snapshot
from app.config import get_settings
from app.core.api_key_manager import (
    api_health_tracker,
    save_and_verify_api_keys,
    test_saved_api_keys,
)
from app.core.ffmpeg_utils import check_ffmpeg_health
from app.core.hardware_profile import get_hardware_profile, run_hardware_auto_setup
from app.core.local_llm_installer import compute_local_llm_install_plan, local_llm_installer
from app.core.vram_scheduler import vram_scheduler

router = APIRouter(prefix="/api/health", tags=["health"])


class AutoSetupRequest(BaseModel):
    start_ollama: bool = True
    auto_install_local_llm: bool = False


class LocalLlmInstallRequest(BaseModel):
    allow_binary_install: bool = True


class SaveApiKeysRequest(BaseModel):
    gemini_api_key: str | None = None
    gemini_paid_api_key: str | None = None
    pexels_api_key: str | None = None
    pixabay_api_key: str | None = None
    ai_provider: str | None = None
    clear_gemini_paid_api_key: bool = False
    clear_pexels_api_key: bool = False
    clear_pixabay_api_key: bool = False
    verify: bool = True
    save_if_unverified: bool = False


@router.get("")
def get_health():
    settings = get_settings()
    ff = check_ffmpeg_health()
    hw = get_hardware_profile()
    free_k, paid_k = settings.resolved_gemini_keys
    if free_k and paid_k:
        key_mode = "free_plus_paid"
    elif free_k or paid_k:
        key_mode = "single_key"
    else:
        key_mode = "unconfigured"
    return {
        "status": "ok" if (ff["ffmpeg_ok"] and ff["ffprobe_ok"]) else "degraded",
        "ffmpeg": ff,
        "hardware": hw.to_dict(),
        "vram_scheduler": vram_scheduler.snapshot(),
        "local_llm_install": local_llm_installer.snapshot(),
        "ai_provider": settings.ai_provider,
        "hybrid_creative_mode": settings.hybrid_creative_mode,
        "local_llm_enabled": settings.local_llm_enabled,
        "gemini_configured": bool(free_k or paid_k),
        "gemini_key_mode": key_mode,
        "api_key_alert": api_health_tracker.snapshot().get("active_alert"),
        "free_tier_cooldowns": get_free_tier_cooldown_snapshot(),
        "storage_root": str(settings.storage_path),
        "effects_registry_dir": str(settings.effects_registry_path),
    }


@router.post("/auto-setup")
def post_hardware_auto_setup(body: AutoSetupRequest | None = None):
    """Probe current hardware, wake local Ollama if installed, optionally install/pull optimal local LLM."""
    start_ol = body.start_ollama if body is not None else True
    auto_install = body.auto_install_local_llm if body is not None else False
    report = run_hardware_auto_setup(start_ollama=start_ol)
    plan = compute_local_llm_install_plan()
    if auto_install and plan.eligible and (plan.needs_ollama_install or plan.needs_model_pull or plan.needs_daemon_start):
        report["local_llm_install"] = local_llm_installer.start_background_install(allow_binary_install=True)
    else:
        report["local_llm_install"] = local_llm_installer.snapshot()
    report["vram_scheduler"] = vram_scheduler.snapshot()
    return report


@router.get("/local-llm/status")
def get_local_llm_install_status():
    """Return live spec-aware Local LLM installation plan & download progress."""
    return local_llm_installer.snapshot()


@router.post("/local-llm/install")
def post_local_llm_install(body: LocalLlmInstallRequest | None = None):
    """Automatically install Ollama (if missing) and pull the optimal quantized model for this PC's VRAM & disk."""
    allow_bin = body.allow_binary_install if body is not None else True
    return local_llm_installer.start_background_install(allow_binary_install=allow_bin)


@router.get("/api-keys")
def get_api_keys_status():
    """Return masked API key status, `.env` state, and any active API failure notification."""
    return api_health_tracker.snapshot()


@router.post("/api-keys")
def post_save_api_keys(body: SaveApiKeysRequest):
    """Verify and atomically persist API keys into `.env` (effective immediately without restarting)."""
    return save_and_verify_api_keys(
        gemini_api_key=body.gemini_api_key,
        gemini_paid_api_key=body.gemini_paid_api_key,
        pexels_api_key=body.pexels_api_key,
        pixabay_api_key=body.pixabay_api_key,
        ai_provider=body.ai_provider,
        clear_gemini_paid_api_key=body.clear_gemini_paid_api_key,
        clear_pexels_api_key=body.clear_pexels_api_key,
        clear_pixabay_api_key=body.clear_pixabay_api_key,
        verify=body.verify,
        save_if_unverified=body.save_if_unverified,
    )


@router.post("/api-keys/test")
def post_test_api_keys():
    """Run a zero-token live verification against the saved `.env` Gemini key(s)."""
    return test_saved_api_keys()


@router.post("/api-keys/dismiss-alert")
def post_dismiss_api_key_alert():
    """Dismiss the current API key notification banner until a new API error occurs."""
    api_health_tracker.dismiss_alert()
    return api_health_tracker.snapshot()
