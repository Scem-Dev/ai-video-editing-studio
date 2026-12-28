"""Regression tests for camera zoom face-vs-subtitle guard, Visual QA post-zoom checks, and polish fixes."""

from __future__ import annotations

import numpy as np

from app.core.editorial_caption_renderer import _resolve_face_safe_subtitle_y
from app.core.render_primitives import EffectRenderContext
from app.schemas.composition import CompositionDocument, CompositionEvent, EventPosition
from app.schemas.edl import Resolution
from app.schemas.visual_analysis import FrameVisualTelemetry, VisualAnalysisDocument
from app.services.creative_director import sanitize_camera_zoom_events, strip_leaked_skill_names
from app.services.effect_registry import EffectRegistry
from app.services.visual_qa_gate import (
    _OPAQUE_SELF_CONTAINED_CARDS,
    TileMetricReport,
    _apply_patch_to_event,
    _render_snapshot_and_metrics,
)


def _make_va(face_box: list[float], duration: float = 30.0) -> VisualAnalysisDocument:
    frames = [
        FrameVisualTelemetry(
            timestamp_sec=float(t),
            face_box_norm=face_box,
            subject_box_norm=[0.2, 0.35, 0.6, 0.65],
        )
        for t in range(0, int(duration) + 1)
    ]
    return VisualAnalysisDocument(
        project_id="proj_test",
        a_roll_version=1,
        sample_fps=1.0,
        width=720,
        height=1280,
        duration_sec=duration,
        frames=frames,
    )


def test_portrait_zoom_dropped_when_speaker_chin_near_subtitle_band() -> None:
    """Reproduces the exact 01_Wherever_you_look speaker (face center y=0.535, chin y~0.65) -> BOTH zooms dropped!"""
    va = _make_va([0.34, 0.42, 0.32, 0.23])  # chin_y = 0.42 + 1.04*0.23 = 0.659 >= 0.615
    events = [
        CompositionEvent(
            event_id="evt_cam_01",
            effect_id="digital_zoom",
            track="video_fx",
            start_sec=15.7,
            end_sec=16.92,
            position=EventPosition(anchor="center", x_norm=0.5, y_norm=0.5),
            parameters={"max_scale": 1.15, "focal_y": 0.40},
        ),
        CompositionEvent(
            event_id="evt_sb_fill_07",
            effect_id="smooth_punch_in_zoom",
            track="video_fx",
            start_sec=15.8,
            end_sec=16.9,
            position=EventPosition(anchor="center", x_norm=0.5, y_norm=0.5),
            parameters={"scale_to": 1.12, "focal_y": 0.38},
        ),
    ]
    cleaned = sanitize_camera_zoom_events(
        events,
        visual_analysis=va,
        width=720,
        height=1280,
        subtitles_enabled=True,
    )
    assert cleaned == []


def test_stacked_zooms_deduplicated_and_reanchored_for_high_seated_speaker() -> None:
    """When speaker sits high in frame (chin y=0.48), only ONE gentle zoom survives and focal_y is anchored safely."""
    va = _make_va([0.35, 0.28, 0.30, 0.19])  # chin_y ~ 0.478 (plenty of clearance above subtitles)
    events = [
        CompositionEvent(
            event_id="evt_cam_01",
            effect_id="digital_zoom",
            track="video_fx",
            start_sec=10.0,
            end_sec=12.0,
            position=EventPosition(anchor="center", x_norm=0.5, y_norm=0.5),
            parameters={"max_scale": 1.18, "focal_y": 0.38},
        ),
        CompositionEvent(
            event_id="evt_sb_fill_02",
            effect_id="smooth_punch_in_zoom",
            track="video_fx",
            start_sec=10.2,
            end_sec=12.2,
            position=EventPosition(anchor="center", x_norm=0.5, y_norm=0.5),
            parameters={"scale_to": 1.14, "focal_y": 0.38},
        ),
    ]
    cleaned = sanitize_camera_zoom_events(
        events,
        visual_analysis=va,
        width=720,
        height=1280,
        subtitles_enabled=True,
    )
    assert len(cleaned) == 1
    z = cleaned[0]
    assert z.event_id == "evt_cam_01"
    assert z.parameters["max_scale"] <= 1.07
    # Focal point must sit at/below chin (>= 0.58), never 0.38 which pushes chin down
    assert z.parameters["focal_y"] >= 0.58


def test_zoom_dropped_when_overlapping_motion_graphic() -> None:
    """A zoom overlapping an active motion graphic card must be dropped so framing & text never clash."""
    va = _make_va([0.35, 0.26, 0.30, 0.18])
    events = [
        CompositionEvent(
            event_id="evt_mg_01",
            effect_id="ge_swiss_grid",
            track="motion_graphics",
            start_sec=8.0,
            end_sec=11.0,
            position=EventPosition(anchor="top_band", x_norm=0.5, y_norm=0.18),
            parameters={"headline": "CLEAR PLAN"},
        ),
        CompositionEvent(
            event_id="evt_cam_01",
            effect_id="digital_zoom",
            track="video_fx",
            start_sec=9.0,
            end_sec=10.5,
            position=EventPosition(anchor="center", x_norm=0.5, y_norm=0.5),
            parameters={"max_scale": 1.06, "focal_y": 0.60},
        ),
    ]
    cleaned = sanitize_camera_zoom_events(
        events,
        visual_analysis=va,
        width=720,
        height=1280,
        subtitles_enabled=True,
    )
    assert [e.event_id for e in cleaned] == ["evt_mg_01"]


def test_visual_qa_flags_and_drops_zoom_pushing_face_into_subtitles(monkeypatch) -> None:
    """Layer 1 Visual QA must detect post-zoom face overlap with subtitles and auto-drop the zoom."""
    registry = EffectRegistry()
    comp = CompositionDocument(
        project_id="proj_qa_zoom",
        master_cut_version=1,
        storyboard_version=1,
        composition_version=1,
        resolution=Resolution(width=360, height=640),
        fps=30,
        duration_sec=10.0,
        events=[
            CompositionEvent(
                event_id="evt_zoom_bad",
                effect_id="digital_zoom",
                track="video_fx",
                start_sec=1.0,
                end_sec=4.0,
                position=EventPosition(anchor="center", x_norm=0.5, y_norm=0.5),
                parameters={"max_scale": 1.18, "focal_y": 0.35},
            ),
        ],
    )
    raw = np.full((640, 360, 3), 120, dtype=np.uint8)
    ctx = EffectRenderContext(width=360, height=640, fps=30, duration_sec=10.0)

    # First YuNet call (raw_bgr): face safely above subtitle band; second call (post-zoom): chin drops to y=0.71!
    calls = {"n": 0}

    def _fake_yunet(_img: np.ndarray) -> list[dict]:
        calls["n"] += 1
        if calls["n"] == 1:
            return [{"box": [108, 230, 144, 150]}]  # chin y = 380 / 640 = 0.594
        return [{"box": [100, 275, 160, 180]}]  # post-zoom chin y = 455 / 640 = 0.711 (inside 0.68 subtitle band!)

    monkeypatch.setattr("app.services.visual_qa_gate.detect_faces_and_eyes_yunet", _fake_yunet)
    _snap, metric = _render_snapshot_and_metrics(
        tile_index=1,
        target_ev=comp.events[0],
        raw_bgr=raw,
        t_peak=2.5,
        frame_idx=75,
        composition=comp,
        registry=registry,
        context=ctx,
        visual_analysis=None,
        subtitles_enabled=True,
    )
    assert "zoom_face_subtitle_overlap" in metric.code_flags

    patched, notes = _apply_patch_to_event(
        comp.events[0],
        metric,
        None,
        is_portrait=True,
        frame_bgr=raw,
        ctx=ctx,
        registry=registry,
    )
    assert patched is None
    assert any("zoom" in n.lower() for n in notes)


def test_opaque_cards_exempt_from_forced_dark_scrim() -> None:
    """Self-contained opaque cards (e.g. ge_swiss_grid, product_launch_cta) must not get double dark scrims."""
    assert "ge_swiss_grid" in _OPAQUE_SELF_CONTAINED_CARDS
    assert "product_launch_cta" in _OPAQUE_SELF_CONTAINED_CARDS
    ev = CompositionEvent(
        event_id="evt_card",
        effect_id="ge_swiss_grid",
        track="motion_graphics",
        start_sec=2.0,
        end_sec=4.5,
        position=EventPosition(anchor="top_band", x_norm=0.5, y_norm=0.16),
        parameters={"headline": "CLEAR STEPS"},
    )
    metric = TileMetricReport(
        tile_index=1,
        event_id="evt_card",
        effect_id="ge_swiss_grid",
        track="motion_graphics",
        timestamp_sec=3.2,
        contrast_delta=18.0,
        code_flags=["low_contrast"],
    )
    ctx = EffectRenderContext(width=360, height=640, fps=30, duration_sec=10.0)
    patched, notes = _apply_patch_to_event(ev, metric, None, is_portrait=True, frame_bgr=None, ctx=ctx)
    assert patched is not None
    assert not patched.parameters.get("_qa_force_dark_scrim")
    assert notes == []


def test_subtitle_y_nudges_below_low_speaker_chin() -> None:
    """When speaker's chin sits low at y=0.69 on portrait, subtitle center nudges down smoothly to stay clear."""
    va = _make_va([0.33, 0.46, 0.34, 0.23])  # chin_norm = 0.69
    ctx = EffectRenderContext(width=720, height=1280, fps=30, duration_sec=30.0, visual_analysis=va)
    y_safe = _resolve_face_safe_subtitle_y(0.75, is_portrait=True, context=ctx, t_sec=5.0, half_block_norm=0.068)
    # Must push down above 0.79 so top of subtitle (y_safe - 0.068 >= 0.728) clears chin 0.69 + 0.038!
    assert y_safe >= 0.795
    assert y_safe <= 0.86


def test_strip_leaked_skill_names_and_dangling_words() -> None:
    assert strip_leaked_skill_names("STEP DECK COMPLETE GUIDANCE") == "COMPLETE GUIDANCE"
    assert strip_leaked_skill_names("SWISS GRID: E-SEVAI PROCESS") == "E-SEVAI PROCESS"
    assert strip_leaked_skill_names("AFTER ASKING AND CLARIFYING ALL YOUR") == "AFTER ASKING AND CLARIFYING"
