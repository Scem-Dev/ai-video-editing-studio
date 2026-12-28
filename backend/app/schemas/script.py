"""Stage 2 Script Director proposal and human-approved script schemas."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, model_validator


class TakeOption(BaseModel):
    take_id: str
    asset_id: str
    start_sec: float = Field(ge=0.0)
    end_sec: float = Field(gt=0.0)
    rank: int = Field(ge=1)
    quality_score: float = Field(ge=0.0, le=1.0)
    flags: list[str] = Field(default_factory=list)
    reason: str = ""

    @model_validator(mode="after")
    def _validate_bounds(self) -> TakeOption:
        if self.end_sec <= self.start_sec:
            raise ValueError("take end_sec must be > start_sec")
        return self


class ScriptSegment(BaseModel):
    segment_id: str
    order: int = Field(ge=0)
    take_group_id: str
    selected_take_id: str
    point_label: str = ""
    text: str
    english_translation: str = ""
    takes: list[TakeOption] = Field(min_length=1)
    included: bool = True

    @model_validator(mode="after")
    def _validate_selected_take(self) -> ScriptSegment:
        take_ids = {t.take_id for t in self.takes}
        if self.selected_take_id not in take_ids:
            raise ValueError(f"selected_take_id '{self.selected_take_id}' not found in takes")
        return self


class ScriptProposalDocument(BaseModel):
    schema_version: str = "1.0"
    project_id: str
    transcript_version: int = Field(ge=1)
    detected_languages: list[str] = Field(default_factory=list)
    # Placed BEFORE `segments` so the AI inventories all promised/enumerated points (1, 2, 3...) first!
    key_points_covered: list[str] = Field(default_factory=list)
    cut_padding_preset: Literal["tight", "natural", "custom"] = "tight"
    cut_padding_ms: int = Field(default=50, ge=0, le=1000)
    segments: list[ScriptSegment] = Field(default_factory=list)


class ApprovedScriptDocument(ScriptProposalDocument):
    approved_by_user: bool = True
    denoise_enabled: bool = True
    crossfade_ms: int = Field(default=35, ge=0, le=100)
    target_lufs: float = Field(default=-14.0, ge=-24.0, le=-6.0)
    remove_pauses_over_sec: float | None = Field(default=0.40, ge=0.15, le=3.0)
    remove_filler_words: bool = True
    pacing_speed: float = Field(default=1.0, ge=0.85, le=1.35)
    excluded_word_ids: list[str] = Field(default_factory=list)
