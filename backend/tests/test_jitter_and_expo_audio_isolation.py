"""Regression tests for anti-jitter reframing, handheld stabilization, and Expo foreground voice isolation."""

from __future__ import annotations

import math
from pathlib import Path

import cv2
import numpy as np

from app.schemas.visual_analysis import FrameVisualTelemetry, VisualAnalysisDocument
from app.services.audio_enhancer import (
    VALID_AUDIO_PRESETS,
    build_dialogue_enhance_filter,
    isolate_foreground_voice_array,
)
from app.services.edl_stitcher import (
    assess_handheld_camera_shake,
    stabilize_handheld_video_ffmpeg,
)
from app.services.render_engine import _apply_eye_track_punchin


def _make_textured_frame(w: int = 360, h: int = 640, shift_x: float = 0.0, shift_y: float = 0.0) -> np.ndarray:
    """Create a rich high-contrast textured synthetic frame shifted by (shift_x, shift_y) px."""
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    sx = xx - float(shift_x)
    sy = yy - float(shift_y)
    # Multi-frequency checkerboard/grid pattern with clear phase-correlation peak
    pat = (
        128.0
        + 45.0 * np.sin(sx * 0.09) * np.cos(sy * 0.09)
        + 35.0 * np.sin(sx * 0.23 + 0.7)
        + 35.0 * np.cos(sy * 0.19 - 0.4)
    )
    img = np.clip(pat, 0, 255).astype(np.uint8)
    bgr = np.stack([img, np.roll(img, 5, axis=1), np.roll(img, 7, axis=0)], axis=2)
    # Add crisp fiducial rectangles so vidstabdetect tracks strong features
    ox = int(round(shift_x))
    oy = int(round(shift_y))
    for rx, ry in [(80, 120), (220, 240), (130, 420), (250, 510)]:
        cv2.rectangle(bgr, (rx + ox, ry + oy), (rx + ox + 46, ry + oy + 46), (245, 220, 60), -1)
        cv2.circle(bgr, (rx + ox + 23, ry + oy + 23), 12, (25, 40, 210), -1)
    return bgr


def _write_mp4(path: Path, frames: list[np.ndarray], fps: float = 30.0) -> None:
    h, w = frames[0].shape[:2]
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(path), fourcc, fps, (w, h))
    try:
        for fr in frames:
            writer.write(fr)
    finally:
        writer.release()


def test_eye_track_ignores_tiny_expo_background_faces_and_crowd_jumps():
    """Tiny 3.4% background passers-by on POV/walkaround expo shots must NEVER trigger zoom-chase."""
    frame = _make_textured_frame(360, 640)
    # Simulate exact expo visual_analysis_v4.json pattern: tiny 3.4% faces jumping x=0.13 -> 0.03 -> 0.59
    expo_va = VisualAnalysisDocument(
        project_id="p_expo",
        a_roll_version=1,
        sample_fps=1.0,
        duration_sec=10.0,
        width=720,
        height=1280,
        frames=[
            FrameVisualTelemetry(timestamp_sec=0.5, face_box_norm=[0.13, 0.21, 0.034, 0.032], eye_line_y_norm=0.22),
            FrameVisualTelemetry(timestamp_sec=1.5, face_box_norm=[0.03, 0.19, 0.033, 0.031], eye_line_y_norm=0.20),
            FrameVisualTelemetry(timestamp_sec=2.5, face_box_norm=[0.59, 0.25, 0.034, 0.033], eye_line_y_norm=0.26),
            FrameVisualTelemetry(timestamp_sec=3.5, face_box_norm=[0.42, 0.22, 0.031, 0.030], eye_line_y_norm=0.23),
        ],
    )
    out = _apply_eye_track_punchin(frame, 1.5, expo_va, has_active_broll=False)
    assert np.array_equal(out, frame), "Tiny 3.4% background faces must return exact untouched frame!"

    # Also test erratic jumping larger faces (multiple people passing by) -> must stay 1.0x untouched
    crowd_va = VisualAnalysisDocument(
        project_id="p_crowd",
        a_roll_version=1,
        sample_fps=2.0,
        duration_sec=10.0,
        width=720,
        height=1280,
        frames=[
            FrameVisualTelemetry(timestamp_sec=1.0, face_box_norm=[0.10, 0.20, 0.11, 0.09], eye_line_y_norm=0.23),
            FrameVisualTelemetry(timestamp_sec=1.5, face_box_norm=[0.78, 0.22, 0.11, 0.09], eye_line_y_norm=0.25),
            FrameVisualTelemetry(timestamp_sec=2.0, face_box_norm=[0.15, 0.21, 0.11, 0.09], eye_line_y_norm=0.24),
        ],
    )
    out_crowd = _apply_eye_track_punchin(frame, 1.5, crowd_va, has_active_broll=False)
    assert np.array_equal(out_crowd, frame), "Jumping multi-person crowd faces must not whip-pan!"


def test_eye_track_applies_smooth_subpixel_reframe_for_steady_primary_speaker():
    """A genuine steady talking-head speaker should receive smooth sub-pixel reframing."""
    frame = _make_textured_frame(360, 640)
    speaker_va = VisualAnalysisDocument(
        project_id="p_talk",
        a_roll_version=1,
        sample_fps=2.0,
        duration_sec=10.0,
        width=720,
        height=1280,
        frames=[
            FrameVisualTelemetry(
                timestamp_sec=float(i) * 0.5,
                face_box_norm=[0.44, 0.24, 0.12, 0.11],
                eye_line_y_norm=0.28,
            )
            for i in range(12)
        ],
    )
    out_a = _apply_eye_track_punchin(frame, 2.00, speaker_va, has_active_broll=False)
    out_b = _apply_eye_track_punchin(frame, 2.04, speaker_va, has_active_broll=False)
    assert out_a.shape == frame.shape
    assert not np.array_equal(out_a, frame), "Steady distant primary speaker should get gentle reframe"
    # Adjacent 40ms frames must differ very gently (no harsh pixel-snapping jump)
    mad = float(np.mean(np.abs(out_a.astype(np.float32) - out_b.astype(np.float32))))
    assert mad < 3.5, f"Expected butter-smooth sub-pixel transition, got MAD={mad:.2f}"


def test_handheld_shake_assessment_and_vidstab_stabilization(tmp_path: Path):
    """Shake detector skips steady tripod video and vidstab measurably stabilizes shaky handheld footage."""
    steady_mp4 = tmp_path / "steady.mp4"
    shaky_mp4 = tmp_path / "shaky.mp4"
    stab_mp4 = tmp_path / "stabilized.mp4"

    steady_frames = [_make_textured_frame(360, 640, 0.0, 0.0) for _ in range(45)]
    _write_mp4(steady_mp4, steady_frames, fps=30.0)

    rng = np.random.default_rng(42)
    shaky_frames = []
    for i in range(45):
        # Simulate handheld walking jitter: alternating +/- 6px micro-jitters
        jx = float(6.0 * math.sin(i * 1.9) + rng.uniform(-2.0, 2.0))
        jy = float(5.5 * math.cos(i * 2.3) + rng.uniform(-2.0, 2.0))
        shaky_frames.append(_make_textured_frame(360, 640, jx, jy))
    _write_mp4(shaky_mp4, shaky_frames, fps=30.0)

    steady_score = assess_handheld_camera_shake(steady_mp4)
    shaky_score = assess_handheld_camera_shake(shaky_mp4)
    assert steady_score < 0.6, f"Steady tripod video should score < 0.6 px/f, got {steady_score}"
    assert shaky_score >= 2.0, f"Shaky handheld video should score >= 2.0 px/f, got {shaky_score}"

    ok = stabilize_handheld_video_ffmpeg(shaky_mp4, stab_mp4, tmp_path, smoothing=10)
    assert ok is True
    assert stab_mp4.is_file() and stab_mp4.stat().st_size > 2048

    post_score = assess_handheld_camera_shake(stab_mp4)
    assert post_score < shaky_score * 0.65, f"Expected vidstab to cut shake strongly: {shaky_score} -> {post_score}"


def test_expo_foreground_voice_isolation_reduces_pa_and_crowd_while_keeping_ambience():
    """Expo isolator drops PA/crowd noise >=10dB in pauses while preserving foreground voice & light ambience."""
    sr = 48000
    dur = 4.0
    n = int(sr * dur)
    t = np.arange(n, dtype=np.float32) / float(sr)
    rng = np.random.default_rng(123)

    # Background: constant expo hall crowd babble + tinny distant PA announcement around 1.8 kHz (RMS ~0.045)
    crowd = rng.normal(0.0, 0.032, size=n).astype(np.float32)
    pa_horn = (0.042 * np.sin(2.0 * np.pi * 1850.0 * t) * (0.5 + 0.5 * np.sin(2.0 * np.pi * 4.5 * t))).astype(
        np.float32
    )
    bg = crowd + pa_horn

    # Foreground close-mic speaker active in [0.6s..1.8s] and [2.6s..3.5s] (warm fundamental + formants)
    fg = np.zeros(n, dtype=np.float32)
    for s0, s1 in [(0.6, 1.8), (2.6, 3.5)]:
        i0, i1 = int(s0 * sr), int(s1 * sr)
        tt = t[i0:i1]
        env = np.maximum(0.0, np.sin(np.pi * np.linspace(0.0, 1.0, i1 - i0, dtype=np.float32))) ** 0.35
        voice = (
            0.28 * np.sin(2.0 * np.pi * 190.0 * tt)
            + 0.22 * np.sin(2.0 * np.pi * 520.0 * tt)
            + 0.14 * np.sin(2.0 * np.pi * 1100.0 * tt)
        )
        fg[i0:i1] = (voice * env).astype(np.float32)

    mixed = np.stack([fg + bg, fg + bg], axis=1)
    cleaned, metrics = isolate_foreground_voice_array(mixed, sr=sr, ambience_mix=0.10, pause_attenuation_db=-15.0)

    assert cleaned.shape == mixed.shape
    # Check pause window [2.05s..2.45s] (pure distant PA + crowd, zero foreground speech)
    p0, p1 = int(2.05 * sr), int(2.45 * sr)
    orig_pause_rms = float(np.sqrt(np.mean(mixed[p0:p1, 0] ** 2)))
    clean_pause_rms = float(np.sqrt(np.mean(cleaned[p0:p1, 0] ** 2)))
    pause_red_db = 20.0 * math.log10((orig_pause_rms + 1e-8) / (clean_pause_rms + 1e-8))

    # Check foreground speech window [0.9s..1.5s]
    f0, f1 = int(0.9 * sr), int(1.5 * sr)
    orig_fg_rms = float(np.sqrt(np.mean(mixed[f0:f1, 0] ** 2)))
    clean_fg_rms = float(np.sqrt(np.mean(cleaned[f0:f1, 0] ** 2)))
    fg_loss_db = 20.0 * math.log10((orig_fg_rms + 1e-8) / (clean_fg_rms + 1e-8))

    assert pause_red_db >= 10.0, f"Expected >=10 dB PA/crowd reduction in pause, got {pause_red_db:.2f} dB"
    assert clean_pause_rms > 0.002, "Natural 10% ambience blend must keep light room feel (not dead silence!)"
    assert fg_loss_db < 3.0, f"Foreground speaker voice lost too much loudness: {fg_loss_db:.2f} dB"
    assert metrics["est_bg_reduction_db"] >= 8.0


def test_audio_preset_filters_include_expo_and_avoid_stage_mic_pumping():
    """All 5 presets must resolve cleanly and stage_mic_hall must include downward expander without 3.5:1 pumping."""
    assert "expo_crowd_isolate" in VALID_AUDIO_PRESETS
    assert build_dialogue_enhance_filter("off") is None
    expo_af = build_dialogue_enhance_filter("expo_crowd_isolate")
    assert expo_af and "acompressor=threshold=-16dB:ratio=2.0" in expo_af
    stage_af = build_dialogue_enhance_filter("stage_mic_hall")
    assert stage_af and "agate=" in stage_af and "ratio=3.5" not in stage_af
