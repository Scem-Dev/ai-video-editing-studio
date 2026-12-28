"""Unit tests for the MIT-licensed Eclipse Moving Posters skills, YuNet face detection, and procedural SFX."""

from __future__ import annotations

import numpy as np
from PIL import Image

from app.core.eclipse_styles import ECLIPSE_ART_DIR, ECLIPSE_FONT_PATH
from app.core.render_primitives import EffectRenderContext
from app.core.video_theme_packs import detect_video_theme_pack
from app.schemas.composition import CompositionEvent, EventPosition
from app.services.audio_mixer import ensure_starter_sfx_library
from app.services.effect_registry import get_effect_registry
from app.services.visual_analysis import _YUNET_MODEL_PATH, _load_yunet_detector

ECLIPSE_SKILL_IDS = [
    "ec_poster_light",
    "ec_poster_dark",
    "ec_behind_head_disc",
    "ec_idea_bulb",
    "ec_red_eclipse",
    "ec_pie_timer",
    "ec_marquee_scroll",
    "ec_3d_polyhedron",
]


def test_eclipse_assets_and_yunet_loaded() -> None:
    assert ECLIPSE_ART_DIR.is_dir()
    assert len(list(ECLIPSE_ART_DIR.glob("*.webp"))) >= 20
    assert ECLIPSE_FONT_PATH.is_file()
    assert _YUNET_MODEL_PATH.is_file()
    det = _load_yunet_detector(320, 320)
    assert det is not None


def test_all_8_eclipse_skills_registered_with_previews_and_render_portrait_and_landscape() -> None:
    reg = get_effect_registry()
    for eid in ECLIPSE_SKILL_IDS:
        plugin = reg.get(eid)
        assert plugin is not None, f"Missing Eclipse skill in registry: {eid}"
        assert (plugin.directory / "preview.gif").is_file(), f"Missing preview.gif for {eid}"
        mod = reg.load_python_renderer(eid)
        assert mod is not None

        params = reg.apply_parameter_defaults(eid, {})
        ev = CompositionEvent(
            event_id=f"test_{eid}",
            effect_id=eid,
            track=plugin.manifest.default_track,
            start_sec=0.0,
            end_sec=2.4,
            position=EventPosition(anchor="center", x_norm=0.5, y_norm=0.5, scale=1.0),
            parameters=params,
        )

        for w, h in ((360, 640), (640, 360)):
            ctx = EffectRenderContext(width=w, height=h, fps=30.0, duration_sec=2.4)
            frame = np.full((h, w, 3), 42, dtype=np.uint8)
            try:
                if hasattr(mod, "apply_frame"):
                    out = mod.apply_frame(frame, 0.55, 40, ev, ctx)
                    assert out.shape == (h, w, 3)
                    assert out.dtype == np.uint8
                else:
                    canvas = Image.new("RGBA", (w, h), (0, 0, 0, 0))
                    mod.draw_overlay_rgba(canvas, 0.55, 40, ev, ctx)
                    assert canvas.size == (w, h)
                    assert np.asarray(canvas)[:, :, 3].max() > 0
            finally:
                ctx.close()


def test_eclipse_theme_pack_and_sfx_library(tmp_path) -> None:
    tp = detect_video_theme_pack("some sample transcript", explicit_theme_id="eclipse_poster")
    assert tp.theme_id == "eclipse_poster"
    assert tp.highlight_color_hex.lower() == "#d30d0f"

    catalog = ensure_starter_sfx_library(tmp_path)
    for key in ("eclipse_whoosh", "eclipse_thump", "eclipse_bulb", "eclipse_ticks", "eclipse_riser", "eclipse_boom"):
        assert key in catalog
        assert catalog[key].is_file()
        assert catalog[key].stat().st_size > 1000
