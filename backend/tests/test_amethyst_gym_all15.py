"""Tests for all 15 new Amethyst Glass (8) and Gym / Hype Edits (7) skills, LUT, and audio."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from app.core.gym_styles import apply_gym_teal_grade
from app.core.render_primitives import EffectRenderContext
from app.core.video_theme_packs import THEME_PACKS, detect_video_theme_pack
from app.schemas.composition import CompositionEvent, EventPosition
from app.schemas.visual_analysis import FrameVisualTelemetry, VisualAnalysisDocument
from app.services.audio_mixer import ensure_starter_sfx_library
from app.services.effect_registry import EffectRegistry

ROOT = Path(__file__).resolve().parents[2]
REGISTRY_DIR = ROOT / "effects_registry"

ALL_15_SKILLS = [
    # 8 Amethyst Glass
    "am_glass_turntable_poster",
    "am_violet_stage",
    "am_exploded_glass_stack",
    "am_hero_silhouette_row",
    "am_walking_crowd_path",
    "am_behind_head_glass",
    "am_antigravity_float_strike",
    "am_cursor_click_ripple",
    # 7 Gym / Hype Edits
    "gy_slit_red_title",
    "gy_bw_plate_flicker",
    "gy_sweep_bw_bands",
    "gy_side_panels_outro",
    "gy_clone_rise_split",
    "gy_stepped_white_wipe",
    "gy_border_punch_focus",
]


def _make_sample_frame(w: int, h: int) -> np.ndarray:
    frame = np.full((h, w, 3), (48, 56, 68), dtype=np.uint8)
    frame[h // 4 : 3 * h // 4, w // 3 : 2 * w // 3] = (140, 170, 210)
    return frame


def test_all_15_skills_registered_with_previews_and_render_portrait_and_landscape() -> None:
    registry = EffectRegistry(REGISTRY_DIR)
    for skill_id in ALL_15_SKILLS:
        reg = registry.get(skill_id)
        assert reg is not None, f"Skill {skill_id} not registered"
        preview = REGISTRY_DIR / skill_id / "preview.gif"
        assert preview.is_file() and preview.stat().st_size > 8_000, f"Missing/tiny preview.gif for {skill_id}"
        mod = registry.load_python_renderer(skill_id)
        assert mod is not None and hasattr(mod, "apply_frame"), f"Renderer missing for {skill_id}"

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
            out = mod.apply_frame(frame.copy(), 0.55, 22, ev, ctx)
            assert out is not None and out.shape == (h, w, 3) and out.dtype == np.uint8


def test_amethyst_and_gym_assets_bundled_inside_app() -> None:
    am_dir = ROOT / "backend" / "app" / "assets" / "amethyst"
    gy_dir = ROOT / "backend" / "app" / "assets" / "gym_edits"
    assert (am_dir / "art" / "gem.webp").is_file()
    assert len(list((am_dir / "art" / "turn" / "gem").glob("*.webp"))) == 48
    assert len(list((am_dir / "art" / "turn" / "zero").glob("*.webp"))) == 48
    assert len(list((am_dir / "art" / "people").glob("*.webp"))) == 8
    assert (am_dir / "fonts" / "BodoniModa-Italic.ttf").is_file()
    assert (gy_dir / "fonts" / "Anton-Regular.ttf").is_file()
    assert (gy_dir / "sfx" / "static.wav").is_file()


def test_amethyst_and_gym_sfx_and_ambient_bed(tmp_path: Path) -> None:
    sfx = ensure_starter_sfx_library(tmp_path / "sfx")
    for key in ("am_air_bloom", "am_shimmer", "am_boom", "am_pop", "amethyst_ambient_bed", "gy_static"):
        assert key in sfx, f"Missing audio key: {key}"
        assert sfx[key].is_file() and sfx[key].stat().st_size > 2000


def test_theme_packs_and_gym_teal_grade() -> None:
    assert "amethyst_glass" in THEME_PACKS
    assert "gym_hype" in THEME_PACKS
    am_pack = detect_video_theme_pack("lavender glass", explicit_theme_id="amethyst_glass")
    gy_pack = detect_video_theme_pack("discipline gym", explicit_theme_id="gym_hype")
    assert am_pack.theme_id == "amethyst_glass"
    assert am_pack.highlight_color_hex == "#A654EA"
    assert gy_pack.theme_id == "gym_hype"
    assert gy_pack.highlight_color_hex == "#DE171A"

    frame = _make_sample_frame(320, 180)
    graded = apply_gym_teal_grade(frame, edge_side="left")
    assert graded.shape == frame.shape and graded.dtype == np.uint8
    assert not np.array_equal(graded, frame)
