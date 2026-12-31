"""Centralized application settings loaded from `.env`."""

from __future__ import annotations

import os
import re
from functools import lru_cache
from pathlib import Path

from pydantic import field_validator
from pydantic_settings import BaseSettings, PydanticBaseSettingsSource, SettingsConfigDict

REPO_ROOT = Path(__file__).resolve().parent.parent.parent

_GEMINI_NUMERIC_VER_RE = re.compile(r"gemini-(\d+)(?:\.(\d+))?", re.IGNORECASE)


def enforce_min_gemini_38_non_lite(model_name: str, *, fallback: str = "gemini-3.8-flash") -> str:
    """Enforce studio policy: never use `-lite` models or Gemini versions below 3.8."""
    cleaned = (model_name or "").strip()
    if not cleaned:
        return fallback
    low = cleaned.lower()
    if "lite" in low:
        return fallback
    m = _GEMINI_NUMERIC_VER_RE.search(low)
    if m:
        major = int(m.group(1))
        minor = int(m.group(2) or 0)
        if (major, minor) < (3, 8):
            return fallback
    return cleaned


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=str(REPO_ROOT / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: type[BaseSettings],
        init_settings: PydanticBaseSettingsSource,
        env_settings: PydanticBaseSettingsSource,
        dotenv_settings: PydanticBaseSettingsSource,
        file_secret_settings: PydanticBaseSettingsSource,
    ) -> tuple[PydanticBaseSettingsSource, ...]:
        """Prefer project `.env` over ambient shell env vars (except under pytest monkeypatch)."""
        if os.getenv("PYTEST_CURRENT_TEST"):
            return (init_settings, env_settings, dotenv_settings, file_secret_settings)
        return (init_settings, dotenv_settings, env_settings, file_secret_settings)

    # AI Provider & Hybrid Local GPU LLM (Ollama)
    ai_provider: str = "mock"
    gemini_api_key: str = ""
    gemini_free_api_key: str = ""
    gemini_paid_api_key: str = ""
    local_llm_enabled: bool = True
    ollama_base_url: str = "http://127.0.0.1:11434"
    local_llm_model: str = "auto"
    hybrid_creative_mode: bool = True
    gemini_service_tier: str = "flex"
    gemini_thinking_level: str = "low"
    gemini_model_transcribe: str = "gemini-3.8-flash"
    gemini_model_clip_intel: str = "gemini-3.8-flash"
    gemini_model_fast: str = "gemini-3.8-flash"
    gemini_model_image: str = "gemini-nano-banana-2.1"
    gemini_model_veo: str = "gemini-omni-1.2-flash"
    gemini_model_tts: str = "gemini-3.8-flash-tts"
    gemini_model_script_director: str = "gemini-4-hydrogen"
    gemini_model_storyboard: str = "gemini-3.8-flash"
    gemini_model_creative_director: str = "gemini-3.8-flash"
    gemini_model_qa_critic: str = "gemini-3.8-flash"

    @field_validator(
        "gemini_model_transcribe",
        "gemini_model_clip_intel",
        "gemini_model_fast",
        "gemini_model_tts",
        "gemini_model_script_director",
        "gemini_model_storyboard",
        "gemini_model_creative_director",
        "gemini_model_qa_critic",
        mode="after",
    )
    @classmethod
    def _enforce_non_lite_min_38(cls, value: str) -> str:
        return enforce_min_gemini_38_non_lite(value, fallback="gemini-3.8-flash")

    # Billing, Cost Safeguards & Currency Display (Google Cloud / AI Studio India billing)
    usd_to_inr_rate: float = 87.0
    billing_tax_pct: float = 18.0
    allow_paid_ai_broll: bool = True
    project_spend_cap_inr: float = 0.0
    monthly_spend_cap_inr: float = 0.0

    # Stock APIs
    pexels_api_key: str = ""
    pixabay_api_key: str = ""

    # Transcription
    whisper_model_size: str = "small"
    whisper_device: str = "auto"
    whisper_compute_type: str = "int8"

    # Server & Storage
    backend_host: str = "127.0.0.1"
    backend_port: int = 8000
    database_url: str = ""
    storage_root: str = str(REPO_ROOT / "storage")
    effects_registry_dir: str = str(REPO_ROOT / "effects_registry")

    # Pipeline Defaults
    default_fps: int = 30
    default_width: int = 1920
    default_height: int = 1080
    default_target_lufs: float = -14.0
    default_audio_crossfade_ms: int = 35
    max_auto_refine_iterations: int = 2
    render_overlay_backend: str = "auto"
    video_encoder_mode: str = "auto"  # auto | nvenc | cpu

    # CORS
    cors_origins: list[str] = ["http://127.0.0.1:3000", "http://localhost:3000"]

    @property
    def resolved_gemini_keys(self) -> tuple[str | None, str | None]:
        """Resolve `(free_api_key, paid_api_key)` for automatic Free-Tier-first -> Paid-Tier failover.

        Supports both layouts seamlessly:
        - `GEMINI_FREE_API_KEY` (Free) + `GEMINI_API_KEY` or `GEMINI_PAID_API_KEY` (Paid)
        - `GEMINI_API_KEY` (Free) + `GEMINI_PAID_API_KEY` (Paid)
        - Single key in `GEMINI_API_KEY` -> `(None, primary_key)`
        """
        placeholders = {"", "your_gemini_api_key_here", "your_paid_gemini_api_key_here", "your_free_gemini_api_key_here"}

        def _clean(val: str) -> str | None:
            s = (val or "").strip()
            return None if s.lower() in placeholders else s

        k_primary = _clean(self.gemini_api_key)
        k_free = _clean(self.gemini_free_api_key)
        k_paid = _clean(self.gemini_paid_api_key)

        if k_free:
            paid = k_paid or (k_primary if k_primary != k_free else None)
            return k_free, paid
        if k_paid and k_primary and k_paid != k_primary:
            # User kept their Free key in GEMINI_API_KEY and added a Paid fallback in GEMINI_PAID_API_KEY
            return k_primary, k_paid
        return None, (k_paid or k_primary)

    def active_gemini_api_key(self, *, prefer_paid: bool = False) -> str:
        """Return the best configured Gemini API key (prefer Paid for paid-only image/Veo models)."""
        free_k, paid_k = self.resolved_gemini_keys
        if prefer_paid:
            return paid_k or free_k or ""
        return free_k or paid_k or ""

    @property
    def storage_path(self) -> Path:
        p = Path(self.storage_root)
        if not p.is_absolute():
            p = (REPO_ROOT / p).resolve()
        p.mkdir(parents=True, exist_ok=True)
        return p

    @property
    def effects_registry_path(self) -> Path:
        p = Path(self.effects_registry_dir)
        if not p.is_absolute():
            p = (REPO_ROOT / p).resolve()
        p.mkdir(parents=True, exist_ok=True)
        return p

    @property
    def resolved_database_url(self) -> str:
        if self.database_url:
            if self.database_url.startswith("sqlite:///./"):
                rel = self.database_url.removeprefix("sqlite:///./")
                db_path = (REPO_ROOT / rel).resolve()
                db_path.parent.mkdir(parents=True, exist_ok=True)
                return f"sqlite:///{db_path.as_posix()}"
            return self.database_url
        db_path = (self.storage_path / "studio.db").resolve()
        db_path.parent.mkdir(parents=True, exist_ok=True)
        return f"sqlite:///{db_path.as_posix()}"


@lru_cache
def get_settings() -> Settings:
    return Settings()
