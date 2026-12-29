"""Schemas for projects, media assets, audio sync, artifacts, and jobs."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

StyleProfile = Literal["auto", "bento_explainer", "viral_retention", "commercial_matting", "lifestyle_vlog"]
SubtitleMode = Literal["english_clause", "spoken_phonetic"]
EditingIntensity = Literal["low", "medium", "high"]
VisualStyleMode = Literal[
    "ai_all_combined",
    "simple_clean",
    "fancy_colorful",
    "eclipse_poster",
    "agency_pro",
    "lightbox_editorial",
    "vlog_cinematic",
    "amethyst_glass",
    "gym_hype",
]
AudioEnhancePreset = Literal["off", "studio_light", "stage_mic_hall", "expo_crowd_isolate", "agency_broadcast"]
MediaRole = Literal["raw_video", "external_audio", "user_b_roll", "cutaway_library"]
MasterQuality = Literal["720p", "1080p", "4k"]
SubtitleStyleOverride = Literal[
    "auto", "cinematic_dual_font", "cinematic_two_line", "cinematic_word_highlight"
]


class StudioOptions(BaseModel):
    """Unified Tab 1 production settings shared by BOTH Full Autopilot and Step-by-Step (Tabs 1->4)."""

    master_quality: MasterQuality = "1080p"
    auto_render_high_quality: bool = False
    force_vertical_9_16: bool = True
    pacing_speed: float = Field(default=1.06, ge=0.95, le=1.25)
    max_shorts_limit: str = "auto"
    enable_veo_broll: bool = False
    enable_split_screen_hook: bool = False
    enable_story_breather_pauses: bool = False
    enable_follow_cta: bool = True
    follow_handle: str = ""
    enable_visual_qa: bool = True
    export_davinci_package: bool = False
    subtitle_style_override: SubtitleStyleOverride = "auto"
    single_stitched_aroll: bool = False
    transcribe_mode: Literal["auto", "gemini", "whisper"] = "auto"


def parse_studio_options(project: Any) -> StudioOptions:
    """Safely deserialize `project.studio_options_json` into a validated `StudioOptions` object."""
    import json

    raw = getattr(project, "studio_options_json", None) if project is not None else None
    data: dict[str, Any] = {}
    if isinstance(raw, str) and raw.strip():
        try:
            parsed = json.loads(raw)
            if isinstance(parsed, dict):
                data = parsed
        except Exception:  # noqa: BLE001
            data = {}
    if not data.get("follow_handle") and project is not None:
        handle = (getattr(project, "social_handle", None) or "").strip()
        if handle:
            data["follow_handle"] = handle
    try:
        return StudioOptions.model_validate(data)
    except Exception:  # noqa: BLE001
        return StudioOptions()


class ProjectCreate(BaseModel):
    name: str = Field(min_length=1, max_length=200)
    audio_mode: Literal["embedded", "external"] = "embedded"
    style_profile: StyleProfile = "auto"
    subtitles_enabled: bool = True
    subtitle_mode: SubtitleMode = "english_clause"
    editing_intensity: EditingIntensity = "medium"
    visual_style_mode: VisualStyleMode = "ai_all_combined"
    color_palette_id: str = Field(default="auto", max_length=48)
    original_footage_folder: str | None = None
    broll_folder_path: str | None = None
    comedy_memes_folder_path: str | None = None
    faces_folder_path: str | None = None
    brand_profile_id: str | None = None
    company_name: str | None = Field(default=None, max_length=160)
    speaker_name: str | None = Field(default=None, max_length=160)
    business_vertical: str | None = Field(default=None, max_length=200)
    social_handle: str | None = Field(default=None, max_length=120)
    key_terms: str | None = None
    audio_enhance_preset: AudioEnhancePreset = "stage_mic_hall"
    allow_paid_ai_broll: bool = False
    pause_trim_sec: float = Field(default=0.55, ge=0.15, le=3.0)


class ProjectUpdate(BaseModel):
    name: str | None = Field(default=None, min_length=1, max_length=200)
    audio_mode: Literal["embedded", "external"] | None = None
    style_profile: StyleProfile | None = None
    subtitles_enabled: bool | None = None
    subtitle_mode: SubtitleMode | None = None
    editing_intensity: EditingIntensity | None = None
    visual_style_mode: VisualStyleMode | None = None
    color_palette_id: str | None = Field(default=None, max_length=48)
    broll_folder_path: str | None = None
    comedy_memes_folder_path: str | None = None
    faces_folder_path: str | None = None
    brand_profile_id: str | None = None
    company_name: str | None = Field(default=None, max_length=160)
    speaker_name: str | None = Field(default=None, max_length=160)
    business_vertical: str | None = Field(default=None, max_length=200)
    social_handle: str | None = Field(default=None, max_length=120)
    key_terms: str | None = None
    audio_enhance_preset: AudioEnhancePreset | None = None
    allow_paid_ai_broll: bool | None = None
    pause_trim_sec: float | None = Field(default=None, ge=0.15, le=3.0)
    selected_short_ids: list[str] | None = None
    studio_options: dict[str, Any] | None = None


class MediaAssetOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    project_id: str
    role: MediaRole
    filename: str
    original_path: str
    original_url: str | None = None
    proxy_path: str | None = None
    synced_path: str | None = None
    proxy_url: str | None = None
    synced_url: str | None = None
    duration_sec: float | None = None
    width: int | None = None
    height: int | None = None
    fps: float | None = None
    sample_rate: int | None = None
    channels: int | None = None
    has_audio: bool = False
    sync_offset_ms: float | None = None
    sync_confidence: float | None = None
    order_index: int = 0
    created_at: datetime


class ArtifactVersionOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    project_id: str
    artifact_type: str
    version: int
    file_path: str
    parent_version: int | None = None
    created_at: datetime


class JobEtaOut(BaseModel):
    estimated_remaining_sec: float | None = None
    estimated_total_sec: float | None = None
    elapsed_sec: float = 0.0
    confidence: Literal["learning", "medium", "high"] = "learning"
    source: Literal["history", "blended", "hardware_prior", "live"] = "hardware_prior"
    sample_count: int = 0
    current_stage_key: str | None = None
    hardware_tier: str = "medium"


class JobOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    project_id: str
    job_type: str
    status: Literal["queued", "running", "completed", "failed", "cancelled", "interrupted"]
    progress: float = Field(ge=0.0, le=1.0)
    message: str
    result: dict[str, Any] | None = None
    error: str | None = None
    eta: JobEtaOut | None = None
    created_at: datetime
    updated_at: datetime


class ProjectOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    name: str
    audio_mode: Literal["embedded", "external"]
    style_profile: StyleProfile = "auto"
    subtitles_enabled: bool = True
    subtitle_mode: SubtitleMode = "english_clause"
    editing_intensity: EditingIntensity = "medium"
    visual_style_mode: VisualStyleMode = "ai_all_combined"
    color_palette_id: str = Field(default="auto", max_length=48)
    workspace_dir: str | None = None
    workspace_volume_serial: str | None = None
    workspace_volume_label: str | None = None
    storage_available: bool = True
    original_footage_folder: str | None = None
    broll_folder_path: str | None = None
    comedy_memes_folder_path: str | None = None
    faces_folder_path: str | None = None
    brand_profile_id: str | None = None
    company_name: str | None = None
    speaker_name: str | None = None
    business_vertical: str | None = None
    social_handle: str | None = None
    key_terms: str | None = None
    audio_enhance_preset: AudioEnhancePreset = "stage_mic_hall"
    allow_paid_ai_broll: bool = False
    pause_trim_sec: float = 0.55
    storage_free_gb: float | None = None
    on_system_drive: bool = False
    active_master_cut_version: int | None = None
    active_short_id: str | None = None
    selected_short_ids: list[str] = Field(default_factory=list)
    studio_options: StudioOptions = Field(default_factory=StudioOptions)
    current_stage: int
    status: str
    created_at: datetime
    updated_at: datetime
    assets: list[MediaAssetOut] = Field(default_factory=list)
    artifacts: list[ArtifactVersionOut] = Field(default_factory=list)


class AudioSyncRequest(BaseModel):
    video_asset_id: str
    audio_asset_id: str


class AudioSyncResult(BaseModel):
    video_asset_id: str
    audio_asset_id: str
    offset_ms: float
    confidence: float = Field(ge=0.0, le=1.0)
    synced_path: str
    proxy_path: str | None = None
