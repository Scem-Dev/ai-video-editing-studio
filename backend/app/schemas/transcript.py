"""Stage 2 word-level transcript, bilingual English translation, and silence detection schemas."""

from __future__ import annotations

from pydantic import BaseModel, Field, model_validator


class WordTimestamp(BaseModel):
    id: str
    text: str
    start_sec: float = Field(ge=0.0)
    end_sec: float = Field(ge=0.0)
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)
    speaker: str | None = None

    @model_validator(mode="after")
    def _validate_range(self) -> WordTimestamp:
        if self.end_sec < self.start_sec:
            raise ValueError("end_sec must be >= start_sec")
        return self


class SilenceSpan(BaseModel):
    start_sec: float = Field(ge=0.0)
    end_sec: float = Field(ge=0.0)
    duration_sec: float = Field(ge=0.0)

    @model_validator(mode="after")
    def _validate_range(self) -> SilenceSpan:
        if self.end_sec < self.start_sec:
            raise ValueError("silence end_sec must be >= start_sec")
        return self


class TranslatedSegmentSpan(BaseModel):
    start_sec: float = Field(ge=0.0)
    end_sec: float = Field(ge=0.0)
    text: str
    english_text: str = ""


class ClipTranscript(BaseModel):
    asset_id: str
    duration_sec: float = Field(ge=0.0)
    language: str = "en"
    english_translation: str = ""
    translated_segments: list[TranslatedSegmentSpan] = Field(default_factory=list)
    words: list[WordTimestamp] = Field(default_factory=list)
    silences: list[SilenceSpan] = Field(default_factory=list)


class TranscriptDocument(BaseModel):
    schema_version: str = "1.0"
    project_id: str
    clips: list[ClipTranscript] = Field(default_factory=list)
