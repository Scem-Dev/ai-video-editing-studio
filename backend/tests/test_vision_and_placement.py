"""Tests for OpenCV subject tracking, Kalman smoothing, foreground matting, and face-safe Placement Solver."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from app.schemas.composition import CompositionDocument, CompositionEvent, EventPosition
from app.schemas.visual_analysis import FrameVisualTelemetry, SafeZoneScore, VisualAnalysisDocument
from app.services.effect_registry import EffectRegistry
from app.services.placement_solver import solve_composition_placement
from app.services.visual_analysis import analyze_video_visuals, compute_foreground_mask


def test_visual_analyzer_tracks_moving_subject_and_computes_matte(tmp_path: Path):
    """Create a synthetic video with a bright subject moving left -> right on a dark studio background."""
    vid_path = tmp_path / "moving_subject.mp4"
    w, h, fps = 640, 360, 15
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(vid_path), fourcc, fps, (w, h))
    for i in range(30):
        frame = np.full((h, w, 3), (24, 20, 18), dtype=np.uint8)
        cx = int(140 + (i / 29.0) * 360)  # moves from x=0.22 to x=0.78
        cv2.circle(frame, (cx, 175), 55, (230, 180, 120), -1)
        writer.write(frame)
    writer.release()

    doc = analyze_video_visuals(vid_path, project_id="proj_cv", sample_fps=5.0)
    assert len(doc.frames) >= 5
    # Tracked Kalman centroid must move monotonically rightward across the clip
    assert doc.frames[-1].subject_center_norm[0] > doc.frames[0].subject_center_norm[0] + 0.25
    assert len(doc.frames[0].safe_zones) == 6

    # Foreground matte separates bright subject cleanly from dark background
    test_frame = np.full((h, w, 3), (24, 20, 18), dtype=np.uint8)
    cv2.circle(test_frame, (320, 180), 60, (240, 200, 160), -1)
    mask = compute_foreground_mask(test_frame)
    assert mask[180, 320] > 180  # center of subject is foreground
    assert mask[10, 10] < 40  # studio corner is background


def test_placement_solver_avoids_speaker_face_and_resolves_conflicts():
    registry = EffectRegistry()
    va = VisualAnalysisDocument(
        project_id="p_solve",
        a_roll_version=1,
        sample_fps=2.0,
        width=1920,
        height=1080,
        duration_sec=8.0,
        frames=[
            FrameVisualTelemetry(
                timestamp_sec=2.0,
                face_box_norm=[0.38, 0.18, 0.24, 0.32],
                subject_center_norm=[0.50, 0.34],
                safe_zones=[
                    SafeZoneScore(zone="right_third", score=0.95, anchor_x_norm=0.82, anchor_y_norm=0.45),
                    SafeZoneScore(zone="left_third", score=0.80, anchor_x_norm=0.18, anchor_y_norm=0.45),
                ],
            )
        ],
    )

    comp = CompositionDocument(
        project_id="p_solve",
        composition_version=1,
        master_cut_version=1,
        events=[
            # Widget mistakenly placed right over the speaker's face (0.5, 0.34) -> must shift to right_third!
            CompositionEvent(
                event_id="e_widget",
                effect_id="glass_widgets",
                track="motion_graphics",
                start_sec=1.0,
                end_sec=3.5,
                position=EventPosition(anchor="center", x_norm=0.5, y_norm=0.34),
                parameters={"label": "SPEED", "value": "10x"},
            ),
            # B-roll and zoom overlapping -> mutually exclusive, second must be dropped
            CompositionEvent(
                event_id="e_broll",
                effect_id="b_roll_overlay",
                track="b_roll",
                start_sec=4.0,
                end_sec=6.5,
                parameters={"search_keywords": "coding studio"},
            ),
            CompositionEvent(
                event_id="e_zoom_conflict",
                effect_id="smooth_punch_in_zoom",
                track="video_fx",
                start_sec=4.5,
                end_sec=6.0,
                parameters={"scale_to": 1.15},
            ),
        ],
    )

    solved = solve_composition_placement(comp, registry, va)
    by_id = {e.event_id: e for e in solved.events}
    assert "e_widget" in by_id
    assert by_id["e_widget"].position.anchor == "right_third"
    assert by_id["e_widget"].position.x_norm == 0.82
    assert "e_broll" in by_id
    assert "e_zoom_conflict" not in by_id
    assert len(solved.audio_mix.sfx_events) >= 1


def test_portrait_9_16_vision_placement_and_top_card_broll_render(tmp_path: Path):
    """Verify vertical 9:16 Reels safe zones, placement solver, captions, and top-card B-roll rendering."""
    from app.core.ffmpeg_utils import probe_media, run_ffmpeg
    from app.schemas.edl import Resolution
    from app.schemas.transcript import ClipTranscript, TranscriptDocument, WordTimestamp
    from app.services.render_engine import render_composition

    vid_path = tmp_path / "reel_vertical.mp4"
    run_ffmpeg(
        [
            "-y",
            "-f",
            "lavfi",
            "-i",
            "color=c=#1e293b:s=540x960:r=24:d=3.0",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:sample_rate=48000:duration=3.0",
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-ar",
            "48000",
            str(vid_path),
        ]
    )

    va = analyze_video_visuals(vid_path, project_id="proj_reel", sample_fps=2.0)
    assert va.width == 540 and va.height == 960
    assert va.frames[0].safe_zones[0].zone in ("top_band", "lower_third")

    registry = EffectRegistry()
    comp = CompositionDocument(
        project_id="proj_reel",
        composition_version=1,
        master_cut_version=1,
        fps=24,
        resolution=Resolution(width=540, height=960),
        events=[
            CompositionEvent(
                event_id="e_cap",
                effect_id="dynamic_captions",
                track="captions",
                start_sec=0.0,
                end_sec=2.9,
                parameters={},
            ),
            CompositionEvent(
                event_id="e_callout",
                effect_id="kinetic_keyword_callout",
                track="motion_graphics",
                start_sec=0.2,
                end_sec=1.6,
                position=EventPosition(anchor="right_third", x_norm=0.82, y_norm=0.45),
                parameters={"headline": "REELS READY", "subtitle": "9:16 vertical layout"},
            ),
            CompositionEvent(
                event_id="e_broll_card",
                effect_id="b_roll_overlay",
                track="b_roll",
                start_sec=1.5,
                end_sec=2.8,
                parameters={"search_keywords": "smartphone analytics", "layout": "top_card"},
            ),
        ],
    )
    solved = solve_composition_placement(comp, registry, va)
    by_id = {e.event_id: e for e in solved.events}
    # Horizontal right_third habit must automatically move to vertical top_band or lower_third
    assert by_id["e_callout"].position.anchor in ("top_band", "lower_third")
    assert by_id["e_cap"].position.y_norm == 0.74

    transcript = TranscriptDocument(
        project_id="proj_reel",
        clips=[
            ClipTranscript(
                asset_id="a_roll",
                duration_sec=3.0,
                language="ta",
                words=[
                    WordTimestamp(id="w1", text="பார்த்தீங்கன்னா", start_sec=0.1, end_sec=0.8),
                    WordTimestamp(id="w2", text="EV", start_sec=0.9, end_sec=1.6),
                    WordTimestamp(id="w3", text="battery", start_sec=1.7, end_sec=2.3),
                    WordTimestamp(id="w4", text="great!", start_sec=2.4, end_sec=2.9),
                ],
            )
        ],
    )
    out_mp4 = tmp_path / "reel_final.mp4"
    # Test automatic fallback when Remotion returns False -> Python MUST draw all text/caption/card overlays!
    import app.services.render_engine as re_mod

    orig_remotion = re_mod._render_remotion_alpha_overlay
    re_mod._render_remotion_alpha_overlay = lambda *a, **kw: False
    try:
        render_composition(
            vid_path,
            solved,
            out_mp4,
            registry=registry,
            visual_analysis=va,
            stitched_transcript=transcript,
            overlay_backend="auto",
        )
    finally:
        re_mod._render_remotion_alpha_overlay = orig_remotion

    out_info = probe_media(out_mp4)
    assert out_info.width == 540 and out_info.height == 960

    # Verify rendered frame at t=0.5s actually contains visible caption & callout pixels (never blank/dropped!)
    cap = cv2.VideoCapture(str(out_mp4))
    cap.set(cv2.CAP_PROP_POS_MSEC, 500.0)
    ok, fr = cap.read()
    cap.release()
    assert ok and fr is not None
    # Background is solid #1e293b (BGR ~59, 41, 30); rendered frame must have bright caption/callout pixels!
    top_band_std = float(np.std(fr[int(960 * 0.06) : int(960 * 0.28), :]))
    caption_band_std = float(np.std(fr[int(960 * 0.66) : int(960 * 0.82), :]))
    assert top_band_std > 12.0, f"Top-band callout text missing! std={top_band_std:.2f}"
    assert caption_band_std > 12.0, f"Lower-third dynamic captions missing! std={caption_band_std:.2f}"
