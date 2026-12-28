"""Centralized application settings loaded from `.env`."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

REPO_ROOT = Path(__file__).resolve().parent.parent.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=str(REPO_ROOT / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # AI Provider
    ai_provider: str = "mock"
    gemini_api_key: str = ""
    gemini_service_tier: str = "flex"
    gemini_thinking_level: str = "low"
    gemini_model_transcribe: str = "gemini-3.8-flash"
    gemini_model_clip_intel: str = "gemini-3.8-flash"
    gemini_model_image: str = "gemini-nano-banana-2.1"
    gemini_model_veo: str = "gemini-omni-1.2-flash"
    gemini_model_script_director: str = "gemini-4-hydrogen"
    gemini_model_storyboard: str = "gemini-3.8-flash"
    gemini_model_creative_director: str = "gemini-3.8-flash"
    gemini_model_qa_critic: str = "gemini-3.8-flash"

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

    # CORS
    cors_origins: list[str] = ["http://127.0.0.1:3000", "http://localhost:3000"]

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
