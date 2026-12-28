"""Tests for AI All-Combined default mode, visual+audio auto-SFX planner, and frequent face-BG separation."""

from __future__ import annotations

import math
import wave
from pathlib import Path

import numpy as np

from app.core.auto_sfx_planner import (
    BEHIND_SUBJECT_SKILL_IDS,
    auto_populate_composition_sfx,
    choose_auto_music_bed,
    extract_audio_dynamics_summary,
)
from app.core.render_primitives import EffectRenderContext
from app.schemas.composition import CompositionEvent, EventPosition
from app.schemas.media import ProjectCreate
from app.services.effect_registry import EffectRegistry
from app.services.storyboard_agent import _pick_auto_preset_for_beat

ROOT = Path(__file__).resolve().parents[2]
REGISTRY_DIR = ROOT / "effects_registry"


def test_ai_all_combined_is_new_default_visual_style_mode() -> None:
    proj = ProjectCreate(name="Default Pool Test")
    assert proj.visual_style_mode == "ai_all_combined"


def test_auto_populate_composition_sfx_matches_skills_and_spaces_cues() -> None:
    registry = EffectRegistry(REGISTRY_DIR)
    events = [
        CompositionEvent(
            event_id="e1",
            effect_id="am_violet_stage",
            track="motion_graphics",
            start_sec=0.0,
            end_sec=2.0,
            parameters=registry.apply_parameter_defaults("am_violet_stage", {}),
        ),
        CompositionEvent(
            event_id="e2",
            effect_id="gy_slit_red_title",
            track="behind_subject",
            start_sec=2.2,
            end_sec=4.2,
            parameters=registry.apply_parameter_defaults("gy_slit_red_title", {}),
        ),
        CompositionEvent(
            event_id="e3",
            effect_id="lb_receipt_printer",
            track="motion_graphics",
            start_sec=4.5,
            end_sec=6.5,
            parameters=registry.apply_parameter_defaults("lb_receipt_printer", {}),
        ),
        CompositionEvent(
            event_id="e_cap",
            effect_id="dynamic_captions",
            track="captions",
            start_sec=0.0,
            end_sec=7.0,
            parameters={},
        ),
    ]
    audio_dyn = {"energy_profile": "high_energy", "peak_moments_sec": [2.2]}
    sfx = auto_populate_composition_sfx(events, [], registry, audio_dynamics=audio_dyn)

    by_link = {s.linked_event_id: s for s in sfx}
    assert "e_cap" not in by_link
    assert by_link["e1"].sfx_id == "am_boom"
    assert by_link["e2"].sfx_id == "gy_static"
    assert by_link["e3"].sfx_id == "lb_paper"

    # Auto music bed selection follows dominant suite + audio energy
    assert (
        choose_auto_music_bed(
            [events[1]], visual_style_mode="ai_all_combined", existing_track_id=None, audio_dynamics=audio_dyn
        )
        == "agency_groove_bed"
    )
    assert (
        choose_auto_music_bed(
            [events[0], events[2]],
            visual_style_mode="ai_all_combined",
            existing_track_id=None,
            audio_dynamics={"energy_profile": "calm_intimate"},
        )
        == "amethyst_ambient_bed"
    )


def test_extract_audio_dynamics_summary_on_synthetic_wav(tmp_path: Path) -> None:
    sr = 16000
    dur = 4.0
    n = int(sr * dur)
    t = np.arange(n, dtype=np.float32) / float(sr)
    sig = 0.08 * np.sin(2.0 * math.pi * 220.0 * t)
    # Loud emphasis spike at 2.0..2.5s
    sig[int(2.0 * sr) : int(2.5 * sr)] = 0.85 * np.sin(2.0 * math.pi * 180.0 * t[int(2.0 * sr) : int(2.5 * sr)])
    wav_path = tmp_path / "speech_dyn.wav"
    with wave.open(str(wav_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes((np.clip(sig, -1.0, 1.0) * 32767.0).astype(np.int16).tobytes())

    dyn = extract_audio_dynamics_summary(wav_path, duration_sec=dur)
    assert dyn["has_audio"] is True
    assert any(1.5 <= pk <= 2.6 for pk in dyn["peak_moments_sec"])


def test_behind_subject_frequency_matting_cache_and_universal_depth_flag() -> None:
    registry = EffectRegistry(REGISTRY_DIR)
    valid_ids = {m.id for m in registry.list_effects()}

    picks = [_pick_auto_preset_for_beat(i, "Build momentum fast", "ai_all_combined", valid_ids, []) for i in range(12)]
    behind_hits = sum(1 for eid in picks if eid in BEHIND_SUBJECT_SKILL_IDS)
    assert behind_hits >= 5, f"Expected frequent behind-subject separation in ai_all_combined, got {behind_hits}/12"

    # Verify `place_behind_speaker: True` passes strict manifest validation on a normal overlay skill
    ev = CompositionEvent(
        event_id="ev_depth_text",
        effect_id="glass_lower_third",
        track="motion_graphics",
        start_sec=0.5,
        end_sec=2.5,
        position=EventPosition(anchor="behind_subject", x_norm=0.5, y_norm=0.35),
        parameters={**registry.apply_parameter_defaults("glass_lower_third", {}), "place_behind_speaker": True},
    )
    assert registry.validate_event(ev, total_duration_sec=5.0) == []

    # Verify EffectRenderContext caches foreground matte per frame_idx
    ctx = EffectRenderContext(width=180, height=320, fps=30.0, duration_sec=3.0)
    frame = np.full((320, 180, 3), (40, 50, 60), dtype=np.uint8)
    frame[80:260, 50:130] = (145, 175, 220)
    m1 = ctx.get_foreground_mask(frame, face_box_norm=[0.35, 0.25, 0.30, 0.25], frame_idx=10)
    m2 = ctx.get_foreground_mask(frame, face_box_norm=[0.35, 0.25, 0.30, 0.25], frame_idx=10)
    assert m1 is m2 and m1.shape == (320, 180)


def test_unified_yunet_onnx_detector_wired_across_face_and_body_services() -> None:
    from app.services.face_library import detect_faces_in_frame
    from app.services.visual_analysis import _YUNET_MODEL_PATH, detect_faces_and_eyes_yunet

    assert _YUNET_MODEL_PATH.is_file() and _YUNET_MODEL_PATH.name == "face_detection_yunet_2023mar.onnx"
    blank = np.full((240, 320, 3), (50, 60, 70), dtype=np.uint8)
    assert detect_faces_and_eyes_yunet(blank) == []
    assert detect_faces_in_frame(blank) == []


def test_adaptive_style_engine_contrast_theme_and_orientation_layout() -> None:
    from app.core.adaptive_style_engine import compute_face_safe_layout, resolve_adaptive_style

    bright_marble = np.full((640, 360, 3), (235, 236, 238), dtype=np.uint8)
    dark_studio = np.full((360, 640, 3), (22, 24, 30), dtype=np.uint8)

    ctx_fin = EffectRenderContext(
        width=360,
        height=640,
        fps=30.0,
        duration_sec=3.0,
        adaptive_style={
            "theme_id": "finance_authority",
            "visual_style_mode": "ai_all_combined",
            "audio_energy": "high_energy",
        },
    )
    ad_light = resolve_adaptive_style(bright_marble, None, ctx_fin)
    ad_dark = resolve_adaptive_style(dark_studio, None, ctx_fin)
    assert ad_light.is_light_bg is True
    # On bright walls, text ink MUST switch to dark (not white-on-white!)
    assert ad_light.text_on_video_rgba[0] < 60
    assert ad_dark.is_light_bg is False
    assert ad_dark.text_on_video_rgba[0] > 230

    # Orientation-aware face layout differs cleanly between portrait 9:16 and horizontal 16:9
    lay_p = compute_face_safe_layout(720, 1280, [0.33, 0.39, 0.38, 0.28])
    lay_l = compute_face_safe_layout(1280, 720, [0.41, 0.24, 0.18, 0.34])
    assert lay_p.is_portrait is True and lay_p.safe_bottom_y < 1280 * 0.72
    assert lay_l.is_portrait is False and (lay_l.right_flank_x - lay_l.left_flank_x) > 1280 * 0.45
