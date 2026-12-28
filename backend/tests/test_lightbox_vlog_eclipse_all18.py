"""Tests for all 18 new Lightbox Editorial, Vlog Edits Cinematic, and Eclipse Extra skills."""

from __future__ import annotations

import math
import wave
from pathlib import Path

import numpy as np
from PIL import Image

from app.core.beat_detector import analyze_audio_beats
from app.core.render_primitives import EffectRenderContext
from app.core.video_theme_packs import THEME_PACKS, detect_video_theme_pack
from app.core.vlog_styles import apply_vlog_warm_film_grade
from app.schemas.composition import CompositionEvent, EventPosition
from app.schemas.visual_analysis import FrameVisualTelemetry, VisualAnalysisDocument
from app.services.audio_mixer import ensure_starter_sfx_library
from app.services.effect_registry import EffectRegistry

ROOT = Path(__file__).resolve().parents[2]
REGISTRY_DIR = ROOT / "effects_registry"

ALL_18_NEW_SKILLS = [
    # 7 Lightbox Editorial
    "lb_receipt_printer",
    "lb_chrome_stopwatch",
    "lb_glass_edge_card",
    "lb_behind_head_word_tiles",
    "lb_selection_drag_box",
    "lb_cutout_video_word",
    "lb_circle_wipe_split",
    # 6 Vlog Edits Cinematic
    "vl_gold_place_title",
    "vl_silhouette_flash",
    "vl_camcorder_rec",
    "vl_typed_opener",
    "vl_tile_cascade_pip",
    "vl_whip_blur_cut",
    # 5 Eclipse Extra
    "ec_tv_eye_screen",
    "ec_watch_hands",
    "ec_slabs_reveal",
    "ec_wheel_fan",
    "ec_lamp_reveal",
]


def _make_sample_frame(w: int, h: int) -> np.ndarray:
    frame = np.full((h, w, 3), (48, 56, 68), dtype=np.uint8)
    frame[h // 4 : 3 * h // 4, w // 3 : 2 * w // 3] = (140, 170, 210)
    return frame


def test_all_18_skills_registered_with_previews_and_render_portrait_and_landscape() -> None:
    registry = EffectRegistry(REGISTRY_DIR)
    for skill_id in ALL_18_NEW_SKILLS:
        reg = registry.get(skill_id)
        assert reg is not None, f"Skill {skill_id} is not registered"
        preview = REGISTRY_DIR / skill_id / "preview.gif"
        assert preview.is_file() and preview.stat().st_size > 10_000, f"Missing/tiny preview.gif for {skill_id}"
        mod = registry.load_python_renderer(skill_id)
        assert mod is not None, f"Renderer missing for {skill_id}"

        params = registry.apply_parameter_defaults(skill_id, {})
        ev = CompositionEvent(
            event_id=f"ev_{skill_id}",
            effect_id=skill_id,
            track=reg.manifest.default_track,
            start_sec=0.0,
            end_sec=2.5,
            position=EventPosition(anchor="center", x_norm=0.5, y_norm=0.5),
            parameters=params,
        )
        errors = registry.validate_event(ev, total_duration_sec=5.0)
        assert not errors, f"Manifest validation errors for {skill_id}: {errors}"

        for w, h in ((360, 640), (640, 360)):
            va = VisualAnalysisDocument(
                project_id="test",
                a_roll_version=1,
                sample_fps=2.0,
                duration_sec=5.0,
                width=w,
                height=h,
                frames=[FrameVisualTelemetry(timestamp_sec=0.5, face_box_norm=[0.35, 0.25, 0.30, 0.25])],
            )
            ctx = EffectRenderContext(width=w, height=h, fps=30.0, duration_sec=5.0, visual_analysis=va)
            frame = _make_sample_frame(w, h)
            ctx.current_frame_bgr = frame.copy()

            if hasattr(mod, "apply_frame"):
                out = mod.apply_frame(frame.copy(), 0.55, 33, ev, ctx)
                assert out is not None and out.shape == (h, w, 3) and out.dtype == np.uint8
            if hasattr(mod, "draw_overlay_rgba"):
                canvas = Image.new("RGBA", (w, h), (0, 0, 0, 0))
                mod.draw_overlay_rgba(canvas, 0.55, 33, ev, ctx)
                arr = np.array(canvas)
                assert arr.shape == (h, w, 4)
                assert int(arr[:, :, 3].max()) > 0, f"Overlay rendered blank for {skill_id} ({w}x{h})"


def test_eclipse_suite_now_has_all_13_skills() -> None:
    registry = EffectRegistry(REGISTRY_DIR)
    ec_ids = sorted(m.id for m in registry.list_effects() if m.id.startswith("ec_"))
    assert len(ec_ids) == 13, f"Expected 13 Eclipse skills, got {len(ec_ids)}: {ec_ids}"


def test_beat_detector_detects_synthetic_120_bpm_track(tmp_path: Path) -> None:
    sr = 22050
    dur = 8.0
    n = int(sr * dur)
    sig = np.zeros(n, dtype=np.float32)
    # 120 BPM = 1 kick every 0.50s, with a stronger drop burst at 4.0s
    for k in range(16):
        beat_t = k * 0.5
        idx = int(beat_t * sr)
        burst_len = min(int(0.08 * sr), n - idx)
        if burst_len <= 0:
            continue
        bt = np.arange(burst_len, dtype=np.float32) / float(sr)
        env = np.exp(-bt * 35.0)
        amp = 0.95 if k >= 8 else 0.55
        sig[idx : idx + burst_len] += amp * env * np.sin(2.0 * math.pi * 65.0 * bt)
        sig[idx : idx + burst_len] += 0.25 * amp * env * np.sin(2.0 * math.pi * 1200.0 * bt)
    sig = np.clip(sig, -1.0, 1.0)
    wav_path = tmp_path / "beat_120.wav"
    pcm = (sig * 32767.0).astype(np.int16)
    with wave.open(str(wav_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())

    res = analyze_audio_beats(wav_path)
    assert res.duration_sec > 7.5
    assert 105.0 <= res.bpm <= 135.0, f"Unexpected BPM: {res.bpm}"
    assert len(res.beats) >= 10
    assert len(res.downbeats) >= 2


def test_lightbox_and_vlog_sfx_registered_and_non_empty(tmp_path: Path) -> None:
    sfx = ensure_starter_sfx_library(tmp_path / "sfx")
    expected_keys = [
        "lb_paper",
        "lb_pen",
        "lb_label",
        "lb_card",
        "vl_shutter_1",
        "vl_shutter_2",
        "vl_shutter_3",
        "vl_shutter_4",
        "vl_flash",
        "vl_glitch",
        "vl_whip",
        "vl_sub",
        "vl_tick",
        "vl_beep",
    ]
    for k in expected_keys:
        assert k in sfx, f"Missing SFX key: {k}"
        assert sfx[k].is_file() and sfx[k].stat().st_size > 1000, f"SFX file empty/missing for {k}"


def test_theme_packs_and_vlog_warm_film_grade() -> None:
    assert "lightbox_editorial" in THEME_PACKS
    assert "vlog_cinematic" in THEME_PACKS
    lb_pack = detect_video_theme_pack("minimal editorial design", explicit_theme_id="lightbox_editorial")
    vl_pack = detect_video_theme_pack("cinematic travel vlog", explicit_theme_id="vlog_cinematic")
    assert lb_pack.theme_id == "lightbox_editorial"
    assert lb_pack.highlight_color_hex == "#F0352B"
    assert vl_pack.theme_id == "vlog_cinematic"
    assert vl_pack.highlight_color_hex == "#F6B808"

    frame = _make_sample_frame(320, 180)
    graded = apply_vlog_warm_film_grade(frame, warm=0.75, sat=1.18)
    assert graded.shape == frame.shape and graded.dtype == np.uint8
    assert not np.array_equal(graded, frame)
