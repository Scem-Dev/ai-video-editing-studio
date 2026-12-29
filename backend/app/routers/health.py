"""System health & hardware auto-setup endpoints verifying FFmpeg, GPU/VRAM capabilities, Ollama, and storage."""

from __future__ import annotations

from fastapi import APIRouter
from pydantic import BaseModel

from app.ai.gemini_provider import get_free_tier_cooldown_snapshot
from app.config import get_settings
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
