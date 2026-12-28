"""Stage 4B & Stage 5 timeline composition schemas (composition_v{n}.json)."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field, model_validator

from app.schemas.edl import Resolution
from app.schemas.effect_manifest import TimelineTrack


class EventPosition(BaseModel):
    anchor: Literal[
        "center",
        "top_left",
        "top_right",
        "bottom_left",
        "bottom_right",
        "left_third",
        "right_third",
        "lower_third",
        "top_band",
        "behind_subject",
        "track_subject",
        "full_frame",
    ] = "center"
    x_norm: float = Field(default=0.5, ge=0.0, le=1.0)
    y_norm: float = Field(default=0.5, ge=0.0, le=1.0)
    scale: float = Field(default=1.0, gt=0.0, le=4.0)
    rotation_deg: float = Field(default=0.0, ge=-360.0, le=360.0)


class SFXEvent(BaseModel):
    sfx_id: str
    timestamp_sec: float = Field(ge=0.0)
    gain_db: float = Field(default=-6.0, ge=-36.0, le=6.0)
    linked_event_id: str | None = None


class AudioMixConfig(BaseModel):
    music_track_id: str | None = None
    music_base_db: float = Field(default=-22.0, ge=-48.0, le=0.0)
    duck_under_speech_db: float = Field(default=-10.0, ge=-24.0, le=0.0)
    duck_attack_ms: int = Field(default=180, ge=10, le=2000)
    duck_release_ms: int = Field(default=450, ge=50, le=3000)
    target_lufs: float = Field(default=-14.0, ge=-24.0, le=-6.0)
    sfx_events: list[SFXEvent] = Field(default_factory=list)


class CompositionEvent(BaseModel):
    event_id: str
    effect_id: str
    track: TimelineTrack
    start_sec: float = Field(ge=0.0)
    end_sec: float = Field(gt=0.0)
    position: EventPosition = Field(default_factory=EventPosition)
    parameters: dict[str, Any] = Field(default_factory=dict)
    justification: str = ""

    @model_validator(mode="after")
    def _validate_bounds(self) -> CompositionEvent:
        if self.end_sec <= self.start_sec:
            raise ValueError("event end_sec must be > start_sec")
        return self


class CompositionDocument(BaseModel):
    schema_version: str = "1.0"
    project_id: str
    composition_version: int = Field(ge=1)
    parent_version: int | None = None
    master_cut_version: int = Field(ge=1)
    storyboard_version: int | None = None
    fps: int = Field(default=30, gt=0, le=120)
    resolution: Resolution = Field(default_factory=Resolution)
    adaptive_style: dict[str, Any] = Field(default_factory=dict)
    audio_mix: AudioMixConfig = Field(default_factory=AudioMixConfig)
    events: list[CompositionEvent] = Field(default_factory=list)
