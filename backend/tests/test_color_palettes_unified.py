"""Tests for the Top-40 ColorHunt Unified Palette System, max-2-per-round rotation, API, and multi-skill enforcement."""

from __future__ import annotations

import re
from collections import Counter

import numpy as np
from fastapi.testclient import TestClient
from PIL import Image

from app.core.adaptive_style_engine import resolve_adaptive_style
from app.core.color_palettes import (
    PALETTES_BY_ID,
    TOP_40_COLORHUNT_PALETTES,
    active_studio_palette_context,
    get_active_studio_palette,
    select_studio_palette,
)
from app.core.design_tokens import resolve_palette
from app.core.editorial_caption_renderer import _resolve_caption_theme
from app.core.render_primitives import EffectRenderContext
from app.main import app
from app.schemas.composition import CompositionEvent, EventPosition
from app.services.effect_registry import get_effect_registry

HEX_RE = re.compile(r"^#[0-9A-Fa-f]{6}$")


def test_top_40_colorhunt_palettes_schema_and_six_colors():
    assert len(TOP_40_COLORHUNT_PALETTES) == 40
    assert len(PALETTES_BY_ID) == 40
    for pal in TOP_40_COLORHUNT_PALETTES:
        assert len(pal.colors) == 6
        assert len(set(c.upper() for c in pal.colors)) >= 5, f"{pal.id} has duplicate swatch hexes"
        for hx in pal.colors:
            assert HEX_RE.match(hx), f"Invalid hex {hx} in {pal.id}"
        assert pal.source == "colorhunt.co"


def test_auto_selection_never_exceeds_two_videos_per_round():
    round_counts: dict[str, int] = {}
    chosen_ids: list[str] = []
    # Simulate a 12-video Autopilot round with the exact same theme
    for _ in range(12):
        pal = select_studio_palette(
            requested_palette_id="auto",
            theme_id="finance_authority",
            visual_style_mode="ai_all_combined",
            round_usage_counts=round_counts,
            max_per_round=2,
            record_usage=False,
        )
        chosen_ids.append(pal.id)

    counts = Counter(chosen_ids)
    assert max(counts.values()) <= 2, f"Palette repeated >2 times in round: {counts}"
    # Because we have 40 palettes, a 12-video round should pick 12 distinct palettes before reusing any!
    assert len(counts) == 12


def test_explicit_palette_override_bypasses_round_cap():
    round_counts: dict[str, int] = {}
    for _ in range(5):
        pal = select_studio_palette(
            requested_palette_id="ch_02_midnight_gold",
            theme_id="tech_modern",
            round_usage_counts=round_counts,
            max_per_round=2,
            record_usage=False,
        )
        assert pal.id == "ch_02_midnight_gold"


def test_context_locks_adaptive_design_tokens_and_captions():
    pal = PALETTES_BY_ID["ch_01_cyber_slate_teal"]
    frame = np.full((1280, 720, 3), 240, dtype=np.uint8)
    ctx = EffectRenderContext(width=720, height=1280, fps=30.0, duration_sec=10.0)
    ev = CompositionEvent(
        event_id="ev_pal_1",
        effect_id="ag_diamond_badges",
        track="behind_subject",
        start_sec=0.0,
        end_sec=3.0,
        position=EventPosition(anchor="behind_subject", x_norm=0.5, y_norm=0.25),
        parameters={"accent_hex": "#FF0000"},
    )

    assert get_active_studio_palette() is None
    with active_studio_palette_context(pal.id):
        assert get_active_studio_palette() == pal
        ad = resolve_adaptive_style(frame, ev, ctx, default_accent_hex="#E51A1A")
        assert ad.accent_hex.upper() == pal.accent_hex.upper()
        assert ad.secondary_hex.upper() == pal.secondary_hex.upper()
        assert ad.backdrop_dark_hex.upper() == pal.surface_dark_hex.upper()
        assert ad.backdrop_light_hex.upper() == pal.surface_light_hex.upper()

        dt = resolve_palette("auto_rainbow", phrase_seed="totally_random_seed_1")
        dt2 = resolve_palette("golden_glow", phrase_seed="totally_random_seed_2")
        assert dt["hex"].upper() == pal.accent_hex.upper()
        assert dt2["hex"].upper() == pal.accent_hex.upper()
        assert dt["top_hex"].upper() == pal.highlight_hex.upper()

        cap_theme = _resolve_caption_theme({"highlight_color": "#FF00FF"}, ctx)
        assert cap_theme.highlight_color_hex.upper() == pal.highlight_hex.upper()
        assert cap_theme.glow_color_hex.upper() == pal.accent_hex.upper()
    assert get_active_studio_palette() is None


def test_diverse_skill_suites_render_cleanly_under_locked_palette():
    registry = get_effect_registry()
    frame = np.full((640, 360, 3), (220, 224, 230), dtype=np.uint8)
    ctx = EffectRenderContext(
        width=360,
        height=640,
        fps=30.0,
        duration_sec=10.0,
        adaptive_style=PALETTES_BY_ID["ch_02_midnight_gold"].to_adaptive_dict(),
    )
    ctx.current_frame_bgr = frame

    skill_cases = [
        ("vs_split_pill", "motion_graphics", {"left_label": "OLD WAY", "right_label": "NEW WAY"}),
        ("simple_good_bad_pill", "motion_graphics", {"verdict": "bad", "text": "AVOID RISK"}),
        ("colorful_meter_bar", "motion_graphics", {"label": "TRUST", "percent": 92}),
        ("product_launch_cta", "motion_graphics", {"style_mode": "social_follow_pill", "handle": "@studio"}),
        ("ge_news_package", "motion_graphics", {"category": "LIVE", "headline": "MARKET UPDATE", "ticker": "VERIFIED"}),
        ("ge_swiss_grid", "motion_graphics", {"chapter": "01", "headline": "CLEAN DESIGN", "signal_note": "KEY"}),
        ("ag_behind_head_badges", "behind_subject", {"left_label": "GROWTH", "right_label": "PROFIT"}),
        ("ec_behind_head_disc", "behind_subject", {"headline": "FOCUS", "micro_label": "RULE 01"}),
    ]

    with active_studio_palette_context("ch_02_midnight_gold"):
        for eff_id, track, params in skill_cases:
            mod = registry.load_python_renderer(eff_id)
            assert mod is not None, f"Missing renderer for {eff_id}"
            ev = CompositionEvent(
                event_id=f"ev_{eff_id}",
                effect_id=eff_id,
                track=track,
                start_sec=0.0,
                end_sec=3.0,
                position=EventPosition(anchor="top_band", x_norm=0.5, y_norm=0.22),
                parameters=params,
            )
            if hasattr(mod, "apply_frame"):
                out = mod.apply_frame(frame.copy(), 0.5, 15, ev, ctx)
                assert out.shape == frame.shape
            elif hasattr(mod, "draw_overlay_rgba"):
                canvas = Image.new("RGBA", (360, 640), (0, 0, 0, 0))
                mod.draw_overlay_rgba(canvas, 0.5, 15, ev, ctx)
                assert canvas.getbbox() is not None, f"{eff_id} drew nothing!"


def test_color_palettes_api_and_project_persistence():
    with TestClient(app) as client:
        res = client.get("/api/effects/color-palettes")
        assert res.status_code == 200
        body = res.json()
        assert body["count"] == 40
        assert body["max_per_round_auto"] == 2
        assert len(body["palettes"]) == 40
        assert all(len(p["colors"]) == 6 for p in body["palettes"])

        create_res = client.post("/api/projects", json={"name": "Palette Test Project"})
        assert create_res.status_code == 201
        proj = create_res.json()
        assert proj["color_palette_id"] == "auto"

        patch_res = client.patch(f"/api/projects/{proj['id']}", json={"color_palette_id": "ch_02_midnight_gold"})
        assert patch_res.status_code == 200
        assert patch_res.json()["color_palette_id"] == "ch_02_midnight_gold"

        client.delete(f"/api/projects/{proj['id']}")
