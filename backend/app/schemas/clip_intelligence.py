"""Schemas for persistent per-clip visual, lighting, color, eye/subject tracking, and self-updating intelligence."""

from __future__ import annotations

from pydantic import BaseModel, Field


class FrameIntelSample(BaseModel):
    timestamp_sec: float = Field(ge=0.0)
    speaker_box: list[float] | None = None  # [x, y, w, h] normalized 0..1
    face_box: list[float] | None = None
    eye_center_norm: list[float] | None = None  # [x, y] normalized 0..1
    face_count: int = 0
    brightness_luma: float = 0.5
    contrast_score: float = 0.5
    lighting_condition: str = "balanced_studio"
    color_warmth: str = "neutral"
    dominant_hex: str = "#334155"
    accent_hex: str = "#f59e0b"
    saturation: float = 0.4
    motion_energy: float = 0.0
    best_safe_zone: str = "lower_third"


class ClipSceneSegment(BaseModel):
    scene_id: str
    start_sec: float = Field(ge=0.0)
    end_sec: float = Field(gt=0.0)
    shot_type: str = "talking_head"
    speaker_location: str = "center"
    eye_focus_norm: list[float] = Field(default_factory=lambda: [0.5, 0.34])
    lighting_summary: str = "balanced_studio (neutral)"
    color_palette_hex: list[str] = Field(default_factory=list)
    subjects_in_frame: list[str] = Field(default_factory=list)
    emotions: str = "engaged, conversational"
    visual_summary: str = ""
    spoken_text: str = ""
    english_meaning: str = ""
    keyframe_path: str | None = None


class LearnedClipFact(BaseModel):
    fact_id: str
    start_sec: float = Field(ge=0.0)
    end_sec: float = Field(gt=0.0)
    source_query: str
    finding: str
    subjects_mentioned: list[str] = Field(default_factory=list)
    emotions_or_actions: str = ""
    usable_as_cutaway: bool = False
    created_at: str = ""


class ClipIntelligenceDocument(BaseModel):
    schema_version: str = "1.0"
    project_id: str
    asset_id: str
    filename: str
    duration_sec: float = Field(ge=0.0)
    sample_fps: float = 4.0
    total_frames_sampled: int = 0
    overall_lighting: str = "balanced_studio"
    overall_colors_hex: list[str] = Field(default_factory=list)
    primary_speaker_location: str = "center"
    average_eye_norm: list[float] = Field(default_factory=lambda: [0.5, 0.34])
    overall_visual_summary: str = ""
    scenes: list[ClipSceneSegment] = Field(default_factory=list)
    learned_facts: list[LearnedClipFact] = Field(default_factory=list)
    report_txt_path: str = ""
    telemetry_jsonl_path: str = ""


class ProjectClipIntelligenceSummary(BaseModel):
    project_id: str
    intel_folder: str
    master_index_txt_path: str
    clips: list[ClipIntelligenceDocument] = Field(default_factory=list)
