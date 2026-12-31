"""Multi-Short Planner schemas: extract maximum 1-min, 2-min, and 3-min complete-story videos together."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

from app.schemas.script import ScriptSegment

DurationTier = Literal["1_min", "1_5_min", "2_min", "3_min"]

ContextStrategy = Literal[
    "native_clear",
    "anchor_clip_prepend",
    "context_banner_only",
    "anchor_plus_banner",
    "voiceover_bridge_plus_banner",
]

VoiceoverBridgeSource = Literal["none", "gemini_cloned_tts", "gemini_prebuilt_tts", "browser_mic"]


class PlannedShortVideo(BaseModel):
    short_id: str
    title: str
    duration_tier: DurationTier = "1_min"
    tier_max_sec: int = Field(default=60, ge=15, le=240)
    hook_line: str
    opening_setup: str = ""
    middle_story: str = ""
    closing_payoff: str = ""
    story_arc_summary: str = ""
    topic_summary: str = ""
    # Placed BEFORE `segments` so the AI audits all promised points (Point 1, Point 2, Point 3...) before cutting!
    key_points_covered: list[str] = Field(default_factory=list)
    estimated_duration_sec: float = Field(gt=0.0)
    retention_score: float = Field(default=8.5, ge=0.0, le=10.0)
    completeness_score: float = Field(default=9.0, ge=0.0, le=10.0)
    has_complete_arc: bool = True
    # --- Blind First-Time Viewer Clarity & Autonomous Context-Bridging Strategy ---
    cold_viewer_clarity_score: float = Field(default=8.5, ge=0.0, le=10.0)
    missing_context_facts: list[str] = Field(default_factory=list)
    context_strategy: ContextStrategy = "native_clear"
    context_strategy_rationale: str = ""
    opening_context_location: str = ""
    opening_context_headline: str = ""
    opening_context_question: str = ""
    anchor_clip_prepended: bool = False
    voiceover_bridge_script_spoken: str = ""
    voiceover_bridge_script_en: str = ""
    voiceover_bridge_audio_path: str | None = None
    voiceover_bridge_source: VoiceoverBridgeSource = "none"
    series_label: str = ""
    segments: list[ScriptSegment] = Field(min_length=1)


class ShortsPlanDocument(BaseModel):
    schema_version: str = "1.0"
    project_id: str
    transcript_version: int = Field(ge=1)
    target_short_count: int = Field(default=0, ge=0, le=60)  # 0 = Auto (Maximum 1m + 2m + 3m stories)
    multi_tier_auto: bool = True  # True = extract max 1m (60s), 2m (120s), and 3m (180s) stories together
    max_duration_sec: int = Field(default=180, ge=15, le=240)
    total_raw_speech_sec: float = Field(default=0.0, ge=0.0)
    planning_notes: str = ""
    shorts: list[PlannedShortVideo] = Field(default_factory=list)


class StitchedShortStatus(BaseModel):
    short_id: str
    title: str
    is_active: bool = False
    master_cut_version: int | None = None
    stitched_duration_sec: float | None = None
    measured_lufs: float | None = None
    a_roll_url: str | None = None
    a_roll_proxy_url: str | None = None
    a_roll_download_url: str | None = None
    stage_progress: Literal["planned", "stitched", "storyboarded", "composed", "rendered"] = "planned"
    storyboard_version: int | None = None
    composition_version: int | None = None
    final_rendered_url: str | None = None
    final_download_url: str | None = None
