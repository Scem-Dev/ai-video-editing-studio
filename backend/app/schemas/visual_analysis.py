"""Stage 3.5 computer vision subject tracking, face/eye boxes, matting, and safe-zone schemas."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class SafeZoneScore(BaseModel):
    zone: Literal["left_third", "right_third", "top_band", "lower_third", "top_left", "top_right"]
    score: float = Field(ge=0.0, le=1.0)
    anchor_x_norm: float = Field(ge=0.0, le=1.0)
    anchor_y_norm: float = Field(ge=0.0, le=1.0)


class FrameVisualTelemetry(BaseModel):
    timestamp_sec: float = Field(ge=0.0)
    face_box_norm: list[float] | None = Field(default=None, min_length=4, max_length=4)
    eye_line_y_norm: float | None = Field(default=None, ge=0.0, le=1.0)
    subject_box_norm: list[float] | None = Field(default=None, min_length=4, max_length=4)
    subject_center_norm: list[float] = Field(default_factory=lambda: [0.5, 0.5], min_length=2, max_length=2)
    framing: Literal["closeup", "medium_closeup", "medium", "wide", "unknown"] = "medium_closeup"
    motion_energy: float = Field(default=0.0, ge=0.0, le=1.0)
    dominant_colors: list[str] = Field(default_factory=list)
    safe_zones: list[SafeZoneScore] = Field(default_factory=list)


class VisualAnalysisDocument(BaseModel):
    schema_version: str = "1.0"
    project_id: str
    a_roll_version: int = Field(ge=1)
    sample_fps: float = Field(gt=0.0)
    width: int = Field(gt=0)
    height: int = Field(gt=0)
    duration_sec: float = Field(gt=0.0)
    has_subject_mask: bool = False
    subject_mask_path: str | None = None
    frames: list[FrameVisualTelemetry] = Field(default_factory=list)
