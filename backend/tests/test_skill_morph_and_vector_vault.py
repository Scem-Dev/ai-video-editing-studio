"""Comprehensive regression tests for Visual QA Skill Rescue, Shared Vector Vault, and 6-Axis Skill Morph Engine."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from app.core.ae_fullscreen_styles import (
    render_ae_editorial_quote_card,
    render_ae_kinetic_title_slate,
)
from app.core.eclipse_styles import render_ec_3d_polyhedron, render_ec_idea_bulb
from app.core.render_primitives import EffectRenderContext
from app.core.skill_morph_engine import (
    FRAME_STYLES,
    LINE_STYLES,
    SURFACE_FINISHES,
    VECTOR_MOTIONS,
    assign_composition_morph_profiles,
    compute_vector_motion_transform,
    draw_morphed_divider,
    draw_morphed_frame,
    paste_animated_vault_vector,
)
from app.core.starter_vectors import STARTER_VECTORS
from app.core.svg_vector_renderer import (
    rasterize_svg_to_rgba,
    render_extruded_3d_vector,
    render_procedural_3d_shape,
)
from app.schemas.composition import CompositionDocument, CompositionEvent, EventPosition
from app.schemas.edl import Resolution
from app.services.effect_registry import get_effect_registry
from app.services.vector_vault import (
    delete_vault_vector,
    ensure_vector_vault_seeded,
    match_vector_for_context,
    render_vault_vector_rgba,
    save_custom_vector_to_vault,
)
from app.services.visual_qa_gate import (
    _INTENTIONAL_EDITORIAL_SLATES,
    TileMetricReport,
    _apply_patch_to_event,
    apply_qa_overlay_transforms,
)


def test_qa_gate_rescues_avoided_skills_in_place_without_swapping():
    """Editorial Lightbox/Amethyst slates are exempted from face_washout & oversized cards auto-fit above face."""
    for sid in (
        "lb_selection_drag_box",
        "lb_chrome_stopwatch",
        "lb_receipt_printer",
        "am_cursor_click_ripple",
        "am_exploded_glass_stack",
        "am_antigravity_float_strike",
    ):
        assert sid in _INTENTIONAL_EDITORIAL_SLATES

    # Oversized graphic drawn right over the center face (y=400..880 on 720x1280)
    layer = Image.new("RGBA", (720, 1280), (0, 0, 0, 0))
    ImageDraw.Draw(layer, "RGBA").rounded_rectangle((80, 420, 640, 880), radius=18, fill=(245, 158, 11, 240))
    fitted = apply_qa_overlay_transforms(layer, {"_qa_fit_top_box": True, "_qa_max_y_norm": 0.34}, 720, 1280)
    bb = fitted.getbbox()
    assert bb is not None
    assert bb[3] <= int(1280 * 0.35), f"Expected graphic rescued above y=448px, got bottom={bb[3]}"

    # Patching face_overlap must enable `_qa_fit_top_box` and KEEP the exact original effect_id!
    ev = CompositionEvent(
        event_id="evt_chart",
        track="motion_graphics",
        effect_id="bar_chart_comparison",
        start_sec=2.0,
        end_sec=4.5,
        position=EventPosition(anchor="center", x_norm=0.5, y_norm=0.5),
        parameters={"title": "EV Range Compare"},
    )
    met = TileMetricReport(
        tile_index=1,
        event_id="evt_chart",
        effect_id="bar_chart_comparison",
        track="motion_graphics",
        timestamp_sec=3.0,
        code_flags=["face_overlap", "subtitle_collision"],
        face_overlap_ratio=0.45,
        subtitle_collision_ratio=0.30,
    )
    ctx = EffectRenderContext(width=720, height=1280, fps=30.0, duration_sec=10.0)
    repaired, notes = _apply_patch_to_event(ev, met, None, is_portrait=True, frame_bgr=None, ctx=ctx)
    assert repaired is not None
    assert repaired.effect_id == "bar_chart_comparison"
    assert repaired.parameters.get("_qa_fit_top_box") is True
    assert notes


def test_all_48_starter_vectors_render_recolor_and_match_loosely(tmp_path: Path):
    """All 48 starter SVGs must rasterize cleanly, recolor via palette tokens, and match loosely by situation."""
    assert len(STARTER_VECTORS) >= 48
    catalog = ensure_vector_vault_seeded(vault_root=tmp_path)
    assert len(catalog) >= 48

    # Verify every starter SVG draws clean non-transparent content
    for item in catalog:
        img = render_vault_vector_rgba(item["id"], size_px=96, vault_root=tmp_path)
        assert img is not None
        cov = float(np.mean(np.asarray(img)[:, :, 3] > 20))
        assert 0.04 <= cov <= 0.96, f"Vector {item['id']} bad coverage {cov:.3f}"

    # Verify palette token substitution genuinely changes rendered RGB
    v_a = render_vault_vector_rgba("party_balloon", size_px=96, primary_hex="#EF4444", vault_root=tmp_path)
    v_b = render_vault_vector_rgba("party_balloon", size_px=96, primary_hex="#0EA5E9", vault_root=tmp_path)
    assert v_a is not None and v_b is not None
    diff = float(np.mean(np.abs(np.asarray(v_a, dtype=np.float32) - np.asarray(v_b, dtype=np.float32))))
    assert diff > 10.0, "Palette token substitution must recolor vector pixels"

    # Loose situational matching (without requiring exact icon name!)
    m_call = match_vector_for_context(
        "customers calling our showroom for booking and support",
        genre="business_tech_explainer",
        vault_root=tmp_path,
    )
    assert m_call["category"] == "communication"

    m_party = match_vector_for_context(
        "happy daughter celebration at home with family",
        genre="personal_family_vlog",
        vault_root=tmp_path,
    )
    assert m_party["category"] in ("celebration", "story_emotion")

    # Rotation across consecutive videos in a round avoids duplicating the exact same icon
    round_counts: dict[str, int] = {}
    picks = []
    for i in range(4):
        hit = match_vector_for_context(
            "smart business growth strategy",
            genre="business_tech_explainer",
            round_vector_counts=round_counts,
            seed_index=i,
            vault_root=tmp_path,
        )
        picks.append(hit["id"])
        round_counts[hit["id"]] = round_counts.get(hit["id"], 0) + 1
    assert len(set(picks)) >= 3, f"Expected diverse vector rotation across batch, got {picks}"

    # Custom vector save & delete round-trip
    solar_svg = (
        '<svg viewBox="0 0 256 256">'
        '<rect x="36" y="64" width="184" height="128" rx="12" fill="#PRIMARY#" stroke="#INK#" stroke-width="8"/>'
        '<line x1="36" y1="128" x2="220" y2="128" stroke="#SURFACE#" stroke-width="6"/>'
        "</svg>"
    )
    saved = save_custom_vector_to_vault(
        name="Test Solar Panel",
        svg_text=solar_svg,
        category="tech_ai",
        broad_themes=["solar", "energy", "roof", "sunlight"],
        vault_root=tmp_path,
    )
    assert saved["id"] == "test_solar_panel"
    assert delete_vault_vector("test_solar_panel", vault_root=tmp_path) is True


def test_skill_morph_frames_lines_motions_and_3d_extrusion():
    """All 10 frame silhouettes, 7 line styles (incl. icon_chain), 10 motions, and 2D->3D extrusion must render."""
    # All 10 frames produce non-empty distinct canvases
    frame_sigs = set()
    for fs in FRAME_STYLES:
        c = Image.new("RGBA", (360, 220), (0, 0, 0, 0))
        draw_morphed_frame(c, (40, 35, 320, 185), frame_style=fs, frame_idx=8)
        arr = np.asarray(c)
        assert int(arr[:, :, 3].max()) > 100
        frame_sigs.add(int(np.sum(arr[:, :, 3] > 80)))
    assert len(frame_sigs) >= 6, "Morphed frame styles should produce genuinely distinct silhouettes"

    # All 7 line styles including icon_chain
    for ls in LINE_STYLES:
        c = Image.new("RGBA", (420, 80), (0, 0, 0, 0))
        draw_morphed_divider(c, 20, 40, 400, 40, line_style=ls, vector_id="party_balloon", frame_idx=6, progress=0.5)
        assert int(np.asarray(c)[:, :, 3].max()) > 100

    # All 10 motion physics curves + all 5 surface finishes
    for m in VECTOR_MOTIONS:
        dx, dy, sc, rot, am = compute_vector_motion_transform(m, 0.45, 12, 120)
        assert sc > 0.1 and am > 0.5
    for fin in SURFACE_FINISHES:
        img = rasterize_svg_to_rgba(STARTER_VECTORS[0]["svg"], size_px=96, finish=fin)
        assert int(np.asarray(img)[:, :, 3].max()) > 120

    # 2D-to-3D extrusion & shaded 3D primitives
    bulb_rgba = render_vault_vector_rgba("idea_bulb", size_px=120)
    assert bulb_rgba is not None
    ext3d = render_extruded_3d_vector(bulb_rgba, rot_y_rad=0.65, depth_layers=10)
    assert int(np.asarray(ext3d)[:, :, 3].max()) > 180

    for sh in ("diamond", "icosahedron", "pyramid", "coin", "prism", "cube"):
        solid = render_procedural_3d_shape(sh, 128, rot_y=0.7)
        assert int(np.asarray(solid)[:, :, 3].max()) > 180


def test_morphed_ae_eclipse_3d_suites_and_manifest_validation():
    """Morphed compositions pass strict EffectRegistry manifest validation and render across AE/Eclipse/3D."""
    registry = get_effect_registry()
    comp = CompositionDocument(
        project_id="p_morph",
        master_cut_version=1,
        storyboard_version=1,
        composition_version=1,
        resolution=Resolution(width=720, height=1280),
        fps=30,
        events=[
            CompositionEvent(
                event_id="e1",
                track="motion_graphics",
                effect_id="ae_kinetic_title_slate",
                start_sec=1.5,
                end_sec=4.0,
                position=EventPosition(anchor="full_frame", x_norm=0.5, y_norm=0.5),
                parameters={"kicker": "SMART TIP", "headline": "CALL OUR SHOWROOM TODAY"},
            ),
            CompositionEvent(
                event_id="e2",
                track="motion_graphics",
                effect_id="ae_editorial_quote_card",
                start_sec=4.5,
                end_sec=7.0,
                position=EventPosition(anchor="full_frame", x_norm=0.5, y_norm=0.5),
                parameters={"kicker": "PARTY TIME", "headline": "HAPPY BIRTHDAY CELEBRATION"},
            ),
            CompositionEvent(
                event_id="e3",
                track="3d_objects",
                effect_id="custom_3d_object",
                start_sec=7.5,
                end_sec=9.5,
                position=EventPosition(anchor="top_band", x_norm=0.5, y_norm=0.22),
                parameters={"shape": "cube", "caption": "EV SCOOTER"},
            ),
        ],
    )
    morphed_v1 = assign_composition_morph_profiles(comp, genre="business_tech_explainer", round_morph_index=0)
    morphed_v2 = assign_composition_morph_profiles(comp, genre="business_tech_explainer", round_morph_index=1)

    # Strict registry validation MUST accept `_morph` with 0 errors!
    assert registry.validate_composition(morphed_v1, total_duration_sec=12.0) == []
    assert (
        morphed_v1.events[0].parameters["_morph"]["frame_style"]
        != morphed_v2.events[0].parameters["_morph"]["frame_style"]
    )

    # Smoke-render AE, Eclipse, and 3D renderers with `_morph` active
    frame = np.full((640, 360, 3), 40, dtype=np.uint8)
    ctx = EffectRenderContext(width=360, height=640, fps=30.0, duration_sec=12.0, current_frame_bgr=frame)

    out_ae1 = render_ae_kinetic_title_slate(frame, 0.5, 15, morphed_v1.events[0], ctx)
    out_ae2 = render_ae_editorial_quote_card(frame, 0.5, 15, morphed_v1.events[1], ctx)
    assert out_ae1.shape == frame.shape and out_ae2.shape == frame.shape

    ev_ec = morphed_v1.events[0].model_copy(update={"effect_id": "ec_3d_polyhedron"})
    out_ec3d = render_ec_3d_polyhedron(frame, 0.5, 15, ev_ec, ctx)
    out_ecbulb = render_ec_idea_bulb(frame, 0.5, 15, ev_ec.model_copy(update={"effect_id": "ec_idea_bulb"}), ctx)
    assert out_ec3d.shape == frame.shape and out_ecbulb.shape == frame.shape

    mod_3d = registry.load_python_renderer("custom_3d_object")
    assert mod_3d is not None
    c3d = Image.new("RGBA", (360, 640), (0, 0, 0, 0))
    mod_3d.draw_overlay_rgba(c3d, 0.5, 15, morphed_v1.events[2], ctx)
    assert int(np.asarray(c3d)[:, :, 3].max()) > 180

    c_vec = Image.new("RGBA", (360, 360), (0, 0, 0, 0))
    assert paste_animated_vault_vector(c_vec, "retro_telephone", 180, 180, 140, 0.5, 15, motion="ring_wiggle") is True
