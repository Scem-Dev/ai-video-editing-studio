"""Verify all 19 MIT Ghost-Editor styles are discovered, render cleanly (9:16 & 16:9), and have GIFs."""

from __future__ import annotations

import numpy as np
from PIL import Image

from app.core.render_primitives import EffectRenderContext
from app.schemas.composition import CompositionEvent, EventPosition
from app.services.effect_registry import get_effect_registry
from app.services.plugin_previews import _sample_params_for_manifest

EXPECTED_19_IDS = [
    "ge_clean_os",
    "ge_seoul_list",
    "ge_result_card",
    "ge_face_result",
    "ge_stan_style",
    "ge_vector_explainer",
    "ge_pov_montage",
    "ge_kinetic_doc",
    "ge_whiteboard",
    "ge_step_deck",
    "ge_product_page",
    "ge_tactile_paper",
    "ge_caption_news",
    "ge_news_package",
    "ge_telestrator",
    "ge_halftone_dossier",
    "ge_swiss_grid",
    "ge_data_story",
    "ge_hologram_hud",
]


def test_all_19_ghost_editor_skills_discovered_and_have_animated_gifs() -> None:
    reg = get_effect_registry()
    reg.reload()
    discovered_ids = {m.id for m in reg.list_effects()}
    for eid in EXPECTED_19_IDS:
        assert eid in discovered_ids, f"Missing Ghost-Editor skill: {eid}"
        plugin = reg.get(eid)
        assert plugin is not None
        assert plugin.python_renderer_path is not None and plugin.python_renderer_path.is_file()
        gif_path = plugin.directory / "preview.gif"
        assert gif_path.is_file() and gif_path.stat().st_size > 1024
        with Image.open(gif_path) as im:
            assert getattr(im, "is_animated", False), f"{eid} preview.gif is not animated"
            assert getattr(im, "n_frames", 1) >= 3, f"{eid} preview.gif has too few frames"


def test_all_19_ghost_editor_skills_render_portrait_and_landscape() -> None:
    reg = get_effect_registry()
    for eid in EXPECTED_19_IDS:
        plugin = reg.get(eid)
        assert plugin is not None
        mod = reg.load_python_renderer(eid)
        assert mod is not None and hasattr(mod, "draw_overlay_rgba")
        sample_params = _sample_params_for_manifest(plugin.manifest)
        ev = CompositionEvent(
            event_id=f"test_{eid}",
            effect_id=eid,
            track=plugin.manifest.default_track,
            start_sec=0.0,
            end_sec=2.5,
            position=EventPosition(anchor="center", x_norm=0.5, y_norm=0.5, scale=1.0),
            parameters=sample_params,
        )
        # Validate event against manifest JSON schema
        errs = reg.validate_event(ev, total_duration_sec=10.0)
        assert errs == [], f"Schema validation errors for {eid}: {errs}"

        for w, h in ((1080, 1920), (1920, 1080)):
            canvas = Image.new("RGBA", (w, h), (0, 0, 0, 0))
            ctx = EffectRenderContext(width=w, height=h, fps=30.0, duration_sec=2.5)
            mod.draw_overlay_rgba(canvas, 0.55, 16, ev, ctx)
            alpha = np.asarray(canvas, dtype=np.uint8)[:, :, 3]
            assert int((alpha > 20).sum()) > 500, f"{eid} drew empty overlay at {w}x{h}"
