"""Stage 4A AI Storyboarding beat sheet schemas (storyboard_v{n}.json)."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, model_validator


class PlannedEffectSpec(BaseModel):
    effect_id: str
    trigger_word: str | None = None
    anticipation_ms: int = Field(default=0, ge=-500, le=1000)
    placement: Literal[
        "auto_safe_zone",
        "behind_subject",
        "track_subject",
        "left_third",
        "right_third",
        "top_band",
        "lower_third",
        "full_frame",
    ] = "auto_safe_zone"
    on_screen_text: str = ""
    animation_description: str = ""
    ai_image_prompt: str = ""
    intent_note: str = ""


class StoryboardBeat(BaseModel):
    beat_id: str
    start_sec: float = Field(ge=0.0)
    end_sec: float = Field(gt=0.0)
    spoken_text: str
    english_summary: str = ""
    caption_keywords: str = ""
    upcoming_cue: str = ""
    framing: str = "medium_closeup"
    best_safe_zone: str = "right_third"
    energy_level: Literal["low", "medium", "high"] = "medium"
    creative_intent: str
    planned_effects: list[PlannedEffectSpec] = Field(default_factory=list)
    planned_sfx: list[str] = Field(default_factory=list)
    music_mood: str = "minimal_pulse"
    keyframe_path: str | None = None
    preview_image_path: str | None = None
    motion_preview_paths: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _validate_bounds(self) -> StoryboardBeat:
        if self.end_sec <= self.start_sec:
            raise ValueError("beat end_sec must be > start_sec")
        return self


class StoryboardDocument(BaseModel):
    schema_version: str = "1.0"
    project_id: str
    master_cut_version: int = Field(ge=1)
    visual_analysis_version: int | None = None
    beats: list[StoryboardBeat] = Field(default_factory=list)
