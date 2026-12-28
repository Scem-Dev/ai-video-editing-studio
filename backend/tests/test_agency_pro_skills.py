"""Unit tests for Commercial Agency Pro (`ag_*`) skills, filmic color grade, broadcast voice & Foley SFX."""

from __future__ import annotations

import numpy as np
from PIL import Image

from app.core.agency_styles import apply_agency_color_grade
from app.core.render_primitives import EffectRenderContext
from app.core.video_theme_packs import detect_video_theme_pack
from app.schemas.composition import CompositionEvent, EventPosition
from app.services.audio_enhancer import build_dialogue_enhance_filter
from app.services.audio_mixer import ensure_starter_sfx_library
from app.services.effect_registry import get_effect_registry

AGENCY_SKILL_IDS = [
    "ag_hero_kinetic_text",
    "ag_behind_head_google",
    "ag_behind_head_badges",
    "ag_bg_swap_price_counters",
    "ag_radial_wheel_explainer",
    "ag_curved_halo_text",
    "ag_phone_pov_zoom",
    "ag_branded_outro_card",
]


def test_agency_color_grade_lifts_blacks_and_preserves_shape() -> None:
    dark = np.zeros((180, 320, 3), dtype=np.uint8)
    graded = apply_agency_color_grade(dark, strength=1.0)
    assert graded.shape == dark.shape
    assert graded.dtype == np.uint8
    # Soft lifted matte black point (> 8) with slightly cool slate tint (B >= R)
    assert int(graded[:, :, 0].mean()) >= 8
    assert int(graded[:, :, 0].mean()) >= int(graded[:, :, 2].mean())


def test_all_8_agency_skills_registered_and_render_portrait_and_landscape() -> None:
    reg = get_effect_registry()
    for eid in AGENCY_SKILL_IDS:
        plugin = reg.get(eid)
        assert plugin is not None, f"Missing Agency Pro skill in registry: {eid}"
        assert (plugin.directory / "preview.gif").is_file(), f"Missing preview.gif for {eid}"
        mod = reg.load_python_renderer(eid)
        assert mod is not None

        params = reg.apply_parameter_defaults(eid, {})
        ev = CompositionEvent(
            event_id=f"test_{eid}",
            effect_id=eid,
            track=plugin.manifest.default_track,
            start_sec=0.0,
            end_sec=2.8,
            position=EventPosition(anchor="center", x_norm=0.5, y_norm=0.5, scale=1.0),
            parameters=params,
        )

        for w, h in ((360, 640), (640, 360)):
            ctx = EffectRenderContext(width=w, height=h, fps=30.0, duration_sec=2.8)
            frame = np.full((h, w, 3), (210, 200, 175), dtype=np.uint8)
            try:
                if hasattr(mod, "apply_frame"):
                    out = mod.apply_frame(frame, 0.62, 45, ev, ctx)
                    assert out.shape == (h, w, 3)
                    assert out.dtype == np.uint8
                else:
                    canvas = Image.new("RGBA", (w, h), (0, 0, 0, 0))
                    mod.draw_overlay_rgba(canvas, 0.62, 45, ev, ctx)
                    assert canvas.size == (w, h)
                    assert np.asarray(canvas)[:, :, 3].max() > 0
            finally:
                ctx.close()


def test_agency_broadcast_voice_theme_pack_and_foley_sfx(tmp_path) -> None:
    af = build_dialogue_enhance_filter("agency_broadcast")
    assert af is not None
    assert "acompressor" in af
    assert "ratio=4.0" in af

    tp = detect_video_theme_pack("business agency reel", explicit_theme_id="agency_pro")
    assert tp.theme_id == "agency_pro"
    assert tp.highlight_color_hex.upper() == "#E51A1A"

    catalog = ensure_starter_sfx_library(tmp_path)
    for key in (
        "agency_ui_pop",
        "agency_keyboard_type",
        "agency_counter_ticks",
        "agency_cash_snap",
        "agency_pencil_write",
        "agency_clapper_snap",
        "agency_whoosh_zoom",
        "agency_groove_bed",
    ):
        assert key in catalog
        assert catalog[key].is_file()
        assert catalog[key].stat().st_size > 1000
