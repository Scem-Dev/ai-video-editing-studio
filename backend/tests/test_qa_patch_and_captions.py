"""Tests for QA JSONPatch paths, English/Thanglish subtitle curation, SFX spacing, & Storyboard previews."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from app.core.caption_curator import (
    get_curated_caption_words_at,
    sanitize_onscreen_text,
    transliterate_word_to_latin,
)
from app.schemas.composition import AudioMixConfig, CompositionDocument, CompositionEvent
from app.schemas.edl import Resolution
from app.schemas.qa_report import QACritiqueReport
from app.schemas.storyboard import PlannedEffectSpec, StoryboardBeat, StoryboardDocument
from app.schemas.transcript import ClipTranscript, TranscriptDocument, WordTimestamp
from app.services.audio_mixer import ensure_starter_sfx_library
from app.services.effect_registry import get_effect_registry
from app.services.placement_solver import solve_composition_placement
from app.services.storyboard_agent import render_storyboard_previews


def test_qa_critique_report_normalizes_missing_leading_slash_paths() -> None:
    # Exact reproduction of the 13 validation errors encountered on unprefixed `events/...` paths!
    raw_report = {
        "project_id": "proj_qa_fix",
        "composition_version_reviewed": 1,
        "iteration": 1,
        "scores": {
            "visual_obstruction": 8.1,
            "timing_sync": 8.6,
            "pacing_fatigue": 8.4,
            "audio_balance": 8.8,
            "overall": 8.48,
        },
        "approved_as_is": False,
        "summary": "Nudge overlays away from center.",
        "issues": [
            {
                "issue_id": "iss_1",
                "timestamp_sec": 2.4,
                "category": "visual_obstruction",
                "severity": "major",
                "description": "Overlay close to face",
            }
        ],
        "patches": [
            {
                "patch_id": "p_1",
                "issue_id": "iss_1",
                "reason": "Adjust position and parameters",
                "operations": [
                    {"op": "replace", "path": "events/4/position/anchor", "value": "top_band"},
                    {"op": "replace", "path": "events[19].position.y_norm", "value": 0.16},
                    {"op": "replace", "path": "$.composition/events/20/parameters/scale_to", "value": 1.08},
                ],
            }
        ],
    }

    parsed = QACritiqueReport.model_validate(raw_report)
    ops = parsed.patches[0].operations
    assert ops[0].path == "/events/4/position/anchor"
    assert ops[1].path == "/events/19/position/y_norm"
    assert ops[2].path == "/events/20/parameters/scale_to"


def test_thanglish_and_english_subtitle_curator_strips_crutch_and_filler_words() -> None:
    assert transliterate_word_to_latin("பேட்டரி") == "Battery"
    assert sanitize_onscreen_text("இப்ப இந்த பாத்தீங்கன்னா லெட் ஆசிட் பேட்டரி வந்து உங்களுக்கு") == "Lead Acid Battery"

    tr = TranscriptDocument(
        project_id="proj_cap",
        clips=[
            ClipTranscript(
                asset_id="a_roll",
                duration_sec=5.0,
                language="ta",
                words=[
                    WordTimestamp(id="w1", text="um", start_sec=0.1, end_sec=0.3),
                    WordTimestamp(id="w2", text="pathingana", start_sec=0.3, end_sec=0.6),
                    WordTimestamp(id="w3", text="ungaluku", start_sec=0.6, end_sec=0.8),
                    WordTimestamp(id="w4", text="vandhu", start_sec=0.8, end_sec=1.0),
                    WordTimestamp(id="w5", text="500", start_sec=1.0, end_sec=1.3),
                    WordTimestamp(id="w6", text="சைக்கிள்", start_sec=1.3, end_sec=1.7),
                    WordTimestamp(id="w7", text="பேட்டரி", start_sec=1.7, end_sec=2.1),
                ],
            )
        ],
    )
    shown = get_curated_caption_words_at(tr, 1.4, window_sec=2.0, max_words=4)
    tokens = [w["text"] for w in shown]
    assert tokens == ["500", "Cycles", "Battery"]


def test_sfx_v2_acoustic_library_and_cooldown_spacing(tmp_path: Path) -> None:
    cat = ensure_starter_sfx_library(tmp_path / "sfx_test")
    assert (tmp_path / "sfx_test" / "sfx_v2" / "whoosh_soft.wav").is_file()
    assert "minimal_pulse_bed" in cat

    reg = get_effect_registry()
    comp = CompositionDocument(
        project_id="proj_sfx",
        composition_version=1,
        master_cut_version=1,
        resolution=Resolution(width=1080, height=1920),
        audio_mix=AudioMixConfig(),
        events=[
            CompositionEvent(
                event_id="e1",
                effect_id="kinetic_keyword_callout",
                track="motion_graphics",
                start_sec=0.5,
                end_sec=2.5,
                parameters={"headline": "POINT 1"},
            ),
            # 0.8s later (< 3.0s cooldown) -> should NOT double-trigger SFX!
            CompositionEvent(
                event_id="e2",
                effect_id="glass_checklist_card",
                track="motion_graphics",
                start_sec=1.3,
                end_sec=3.5,
                parameters={"title": "STEPS", "items": ["One", "Two"]},
            ),
            # Captions -> should NEVER auto-attach SFX!
            CompositionEvent(
                event_id="e3",
                effect_id="dynamic_captions",
                track="captions",
                start_sec=0.0,
                end_sec=5.0,
            ),
        ],
    )
    solved = solve_composition_placement(comp, reg, None)
    assert len(solved.audio_mix.sfx_events) == 1
    assert solved.audio_mix.sfx_events[0].gain_db <= -15.0


def test_storyboard_renders_3_progressive_motion_frames(tmp_path: Path) -> None:
    kf = tmp_path / "beat_01.jpg"
    img = np.full((640, 360, 3), (30, 40, 55), dtype=np.uint8)
    cv2.imwrite(str(kf), img)

    sb = StoryboardDocument(
        project_id="proj_sb",
        master_cut_version=1,
        beats=[
            StoryboardBeat(
                beat_id="beat_01",
                start_sec=0.0,
                end_sec=3.0,
                spoken_text="பாத்தீங்கன்னா 500 சைக்கிள் பேட்டரி",
                english_summary="500 cycle battery lifespan",
                caption_keywords="500 CYCLES BATTERY",
                best_safe_zone="top_band",
                creative_intent="Highlight 500 cycles",
                planned_effects=[
                    PlannedEffectSpec(
                        effect_id="kpi_stat_card",
                        placement="top_band",
                        on_screen_text="500+ | Battery Cycles",
                        animation_description="KPI card springs down into top band",
                    )
                ],
                keyframe_path=str(kf),
            )
        ],
    )

    out_sb = render_storyboard_previews(sb, registry=get_effect_registry(), previews_dir=tmp_path / "prev")
    motion_files = out_sb.beats[0].motion_preview_paths
    assert len(motion_files) == 3
    assert all(Path(p).is_file() for p in motion_files)
