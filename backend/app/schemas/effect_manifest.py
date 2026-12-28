"""Zero-touch effect plugin manifest schemas (/effects_registry/<id>/manifest.json)."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

EffectCategory = Literal[
    "typography",
    "camera",
    "ui_graphic",
    "3d_object",
    "matting_depth",
    "stylistic",
    "b_roll",
    "transition",
    "audio",
]
EffectEngine = Literal["ffmpeg_cv", "remotion_2d", "remotion_3d", "audio_fx"]
TimelineTrack = Literal[
    "video_fx",
    "b_roll",
    "behind_subject",
    "motion_graphics",
    "3d_objects",
    "captions",
    "transition",
    "audio_sfx",
]


class EffectVisualRequirements(BaseModel):
    requires_face_track: bool = False
    requires_subject_mask: bool = False
    prefers_negative_space: bool = False
    supports_3d: bool = False


class EffectConstraints(BaseModel):
    min_duration_sec: float = Field(default=0.3, gt=0.0)
    max_duration_sec: float = Field(default=15.0, gt=0.0)
    mutually_exclusive_categories: list[str] = Field(default_factory=list)


class EffectPreviewMetadata(BaseModel):
    accent_color: str = "#6366f1"
    icon: str = "sparkles"


class EffectManifest(BaseModel):
    id: str = Field(pattern=r"^[a-z0-9][a-z0-9_]*$")
    version: str = "1.0.0"
    name: str
    category: EffectCategory
    engine: EffectEngine
    default_track: TimelineTrack
    ai_summary: str
    ai_usage_guidelines: str
    tags: list[str] = Field(default_factory=list)
    visual_requirements: EffectVisualRequirements = Field(default_factory=EffectVisualRequirements)
    recommended_sfx: list[str] = Field(default_factory=list)
    constraints: EffectConstraints = Field(default_factory=EffectConstraints)
    parameters_schema: dict[str, Any] = Field(default_factory=lambda: {"type": "object", "properties": {}})
    preview_metadata: EffectPreviewMetadata = Field(default_factory=EffectPreviewMetadata)


class EffectCatalogIndexItem(BaseModel):
    """Compact Tier-1 catalog representation injected into Storyboarding AI."""

    id: str
    name: str
    category: EffectCategory
    engine: EffectEngine
    default_track: TimelineTrack
    ai_summary: str
    tags: list[str]
    visual_requirements: EffectVisualRequirements
    recommended_sfx: list[str]
