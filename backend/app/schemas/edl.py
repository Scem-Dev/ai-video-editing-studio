"""Stage 3 deterministic Edit Decision List (master_cut_v{n}.json) schemas."""

from __future__ import annotations

from pydantic import BaseModel, Field, model_validator


class Resolution(BaseModel):
    width: int = Field(default=1920, gt=0)
    height: int = Field(default=1080, gt=0)


class AudioMasteringSettings(BaseModel):
    crossfade_ms: int = Field(default=35, ge=0, le=100)
    target_lufs: float = Field(default=-14.0, ge=-24.0, le=-6.0)
    true_peak_db: float = Field(default=-1.5, ge=-6.0, le=0.0)
    denoise_enabled: bool = True


class EDLClip(BaseModel):
    cut_id: str
    segment_id: str
    source_asset_id: str
    source_in_sec: float = Field(ge=0.0)
    source_out_sec: float = Field(gt=0.0)
    timeline_in_sec: float = Field(ge=0.0)
    timeline_out_sec: float = Field(gt=0.0)

    @model_validator(mode="after")
    def _validate_bounds(self) -> EDLClip:
        if self.source_out_sec <= self.source_in_sec:
            raise ValueError("source_out_sec must be > source_in_sec")
        if self.timeline_out_sec <= self.timeline_in_sec:
            raise ValueError("timeline_out_sec must be > timeline_in_sec")
        return self


class MasterCutEDL(BaseModel):
    schema_version: str = "1.0"
    project_id: str
    approved_script_version: int = Field(ge=1)
    fps: int = Field(default=30, gt=0, le=120)
    resolution: Resolution = Field(default_factory=Resolution)
    audio_settings: AudioMasteringSettings = Field(default_factory=AudioMasteringSettings)
    pacing_speed: float = Field(default=1.0, ge=0.85, le=1.35)
    clips: list[EDLClip] = Field(min_length=1)
    total_duration_sec: float = Field(gt=0.0)
