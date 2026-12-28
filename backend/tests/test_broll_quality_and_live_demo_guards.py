"""Regression tests for live-demo protection, HUD cut-trim, AI B-roll Visual QA, hero framing, & subtitle contrast."""

from __future__ import annotations

from pathlib import Path

from PIL import Image

from app.core.editorial_caption_renderer import _ensure_vibrant_subtitle_accent
from app.schemas.composition import CompositionDocument, CompositionEvent, EventPosition
from app.schemas.edl import Resolution
from app.schemas.visual_analysis import FrameVisualTelemetry, VisualAnalysisDocument
from app.services.creative_director import (
    detect_live_product_demo_windows,
    protect_live_product_demo_windows,
)
from app.services.effect_registry import EffectRegistry
from app.services.visual_qa_gate import _load_broll_peak_frame_bgr, _select_events_to_inspect


def _make_vinfast_va() -> VisualAnalysisDocument:
    """Simulate VinFast reel: speaker (0-12s), live car screen demo (12-27s w/ cut at 21s), speaker (27-45s)."""
    frames: list[FrameVisualTelemetry] = []
    for t in range(0, 46):
        tf = float(t)
        if 12 <= t <= 27:
            # No speaker face during live car touchscreen demo; cut back to App Library at t=21s
            is_app_lib_cut = t == 21
            frames.append(
                FrameVisualTelemetry(
                    timestamp_sec=tf,
                    face_box_norm=None,
                    motion_energy=0.52 if is_app_lib_cut else 0.08,
                    dominant_colors=["#101218", "#20242d"] if t >= 21 else ["#0b48c8", "#072c80"],
                )
            )
        else:
            frames.append(
                FrameVisualTelemetry(
                    timestamp_sec=tf,
                    face_box_norm=[0.35, 0.22, 0.28, 0.26],
                    motion_energy=0.10,
                    dominant_colors=["#2c2e33", "#c8c5bc"],
                )
            )
    return VisualAnalysisDocument(
        project_id="proj_vf",
        a_roll_version=1,
        sample_fps=1.0,
        width=720,
        height=1280,
        duration_sec=45.6,
        frames=frames,
    )


def test_protect_live_demo_blocks_fake_window_broll_and_trims_lingering_hud() -> None:
    """Live car demo (12-27s) blocks fake B-roll & opaque cards, trims HUD at cut, & keeps talking-head B-roll."""
    va = _make_vinfast_va()
    windows = detect_live_product_demo_windows(va)
    assert len(windows) == 1
    assert windows[0][0] <= 12.1 and windows[0][1] >= 27.0

    registry = EffectRegistry()
    events = [
        # Talking-head feature B-roll at 7.5s -> MUST BE KEPT!
        CompositionEvent(
            event_id="evt_voice_dash_broll",
            effect_id="b_roll_overlay",
            track="b_roll",
            start_sec=7.2,
            end_sec=9.6,
            position=EventPosition(anchor="full_frame", x_norm=0.5, y_norm=0.5),
            parameters={"search_keywords": "vinfast voice dashboard", "broll_source": "ai_generated"},
        ),
        # Opaque full-screen card during live demo at 12.2s -> MUST BECOME NON-BLOCKING TOP PILL!
        CompositionEvent(
            event_id="evt_opaque_ac",
            effect_id="ae_kinetic_title_slate",
            track="motion_graphics",
            start_sec=12.2,
            end_sec=14.4,
            position=EventPosition(anchor="full_frame", x_norm=0.5, y_norm=0.5),
            parameters={"kicker": "KEY POINT", "headline": "HEY VINFAST: AC"},
        ),
        # Live HUD flow from 16.5s to 23.0s -> MUST TRIM BEFORE APP LIBRARY CUT AT 21.0s!
        CompositionEvent(
            event_id="evt_ac_hud",
            effect_id="ae_signal_flow_diagram",
            track="motion_graphics",
            start_sec=16.5,
            end_sec=23.0,
            position=EventPosition(anchor="top_band", x_norm=0.5, y_norm=0.14),
            parameters={"headline": "AI VOICE PROCESSING", "layout": "hud_overlay", "nodes": ["MIC", "AI", "AC"]},
        ),
        # Fake AI door window B-roll during live demo at 23.6s -> MUST BECOME NON-BLOCKING TOP PILL!
        CompositionEvent(
            event_id="evt_bad_window_broll",
            effect_id="b_roll_overlay",
            track="b_roll",
            start_sec=23.6,
            end_sec=25.8,
            position=EventPosition(anchor="full_frame", x_norm=0.5, y_norm=0.5),
            parameters={"search_keywords": "all windows", "broll_source": "ai_generated"},
        ),
    ]

    cleaned = protect_live_product_demo_windows(events, va, registry)
    by_id = {e.event_id: e for e in cleaned}

    assert by_id["evt_voice_dash_broll"].track == "b_roll"
    assert by_id["evt_opaque_ac"].effect_id != "ae_kinetic_title_slate"
    assert by_id["evt_opaque_ac"].position.anchor == "top_band"
    assert by_id["evt_bad_window_broll"].track == "motion_graphics"
    assert by_id["evt_bad_window_broll"].position.anchor == "top_band"
    assert by_id["evt_ac_hud"].end_sec <= 21.0


def test_visual_qa_selects_and_loads_ai_broll_tiles_but_skips_raw_vault_broll(tmp_path: Path) -> None:
    """Pre-Render Visual QA must inspect AI-generated B-roll images/videos while skipping raw vault clips."""
    ai_png = tmp_path / "ai_car.png"
    Image.new("RGB", (540, 960), (20, 80, 180)).save(ai_png)

    comp = CompositionDocument(
        project_id="proj_qa",
        composition_version=1,
        master_cut_version=1,
        storyboard_version=1,
        fps=30,
        resolution=Resolution(width=720, height=1280),
        events=[
            CompositionEvent(
                event_id="evt_ai_broll",
                effect_id="b_roll_overlay",
                track="b_roll",
                start_sec=5.0,
                end_sec=8.0,
                position=EventPosition(anchor="full_frame", x_norm=0.5, y_norm=0.5),
                parameters={"broll_source": "ai_generated", "resolved_path": str(ai_png), "ai_prompt": "VinFast VF 7"},
            ),
            CompositionEvent(
                event_id="evt_vault_broll",
                effect_id="b_roll_overlay",
                track="b_roll",
                start_sec=10.0,
                end_sec=12.5,
                position=EventPosition(anchor="full_frame", x_norm=0.5, y_norm=0.5),
                parameters={"broll_source": "vault_broll", "resolved_path": str(ai_png)},
            ),
        ],
    )

    picked = _select_events_to_inspect(comp)
    assert [e.event_id for e in picked] == ["evt_ai_broll"]

    bgr = _load_broll_peak_frame_bgr(picked[0], 720, 1280)
    assert bgr is not None
    assert bgr.shape == (1280, 720, 3)


def test_subtitle_accent_lifts_dark_orange_for_dark_interior_legibility() -> None:
    """Dark burnt-orange palette accents lift to Rec.709 luminance >= 0.63 so script text pops on dark cars."""
    lifted = _ensure_vibrant_subtitle_accent("#C85510")
    r = int(lifted[1:3], 16) / 255.0
    g = int(lifted[3:5], 16) / 255.0
    b = int(lifted[5:7], 16) / 255.0
    luma = 0.2126 * r + 0.7152 * g + 0.0722 * b
    assert luma >= 0.63
    assert lifted.upper() != "#FFFFFF"
