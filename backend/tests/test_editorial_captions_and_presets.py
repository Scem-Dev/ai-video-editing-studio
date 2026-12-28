"""Tests for Glass Editorial 3-font captions, Important-Word scorer, Frosted Lower-Thirds, and 5 HyperFrames presets."""

from __future__ import annotations

import numpy as np
from PIL import Image

from app.core.design_tokens import (
    apply_broll_art_style,
    pick_hero_and_secondary_indices,
    resolve_palette,
)
from app.core.render_primitives import EffectRenderContext, alpha_composite_bgr_over_rgba
from app.schemas.composition import CompositionEvent, EventPosition
from app.schemas.transcript import ClipTranscript, TranscriptDocument, WordTimestamp
from app.services.effect_registry import EffectRegistry


def test_important_word_scorer_picks_matters_over_that_and_here() -> None:
    words = [
        {"text": "That", "active": False},
        {"text": "Matters", "active": True},
        {"text": "here", "active": False},
    ]
    hero_idx, sec_idx = pick_hero_and_secondary_indices(words)
    assert hero_idx == 1
    assert sec_idx is None

    # Numbers & multipliers win over helper words too
    metric_words = [
        {"text": "with", "active": False},
        {"text": "500+", "active": False},
        {"text": "Cycles", "active": True},
        {"text": "here", "active": False},
    ]
    h2, s2 = pick_hero_and_secondary_indices(metric_words)
    assert h2 == 1
    assert s2 == 2


def test_auto_rainbow_palette_and_10_broll_art_styles() -> None:
    p1 = resolve_palette("auto_rainbow", phrase_seed="matters")
    p2 = resolve_palette("hot_magenta", phrase_seed="ramya")
    assert p1["hex"].startswith("#")
    assert p2["hex"] == "#ff1e9a"

    styled = apply_broll_art_style("Electric scooter on morning street", "toy_bricks")
    assert "plastic toy bricks" in styled.lower()


def test_all_7_new_editorial_and_hyperframes_plugins_discover_and_render() -> None:
    reg = EffectRegistry()
    ids = {e.id for e in reg.list_effects()}
    expected_new = {
        "glass_editorial_captions",
        "glass_lower_third",
        "split_showcase_list",
        "neon_repo_list_card",
        "animated_architecture_diagram",
        "tegaki_handwriting_note",
        "product_launch_cta",
    }
    assert expected_new.issubset(ids)

    # Create a textured warm portrait frame (1080x1920) to verify frosted-glass blur & pixel changes
    yy, xx = np.mgrid[0:1920, 0:1080]
    base_bgr = np.zeros((1920, 1080, 3), dtype=np.uint8)
    base_bgr[:, :, 0] = np.clip(40 + (yy // 16), 0, 255)
    base_bgr[:, :, 1] = np.clip(70 + ((xx + yy) // 24) % 120, 0, 255)
    base_bgr[:, :, 2] = np.clip(120 + (xx // 12), 0, 255)

    tr = TranscriptDocument(
        project_id="proj_editorial",
        clips=[
            ClipTranscript(
                asset_id="a_roll",
                duration_sec=4.0,
                language="en",
                words=[
                    WordTimestamp(id="w1", text="That", start_sec=0.2, end_sec=0.6),
                    WordTimestamp(id="w2", text="Matters", start_sec=0.6, end_sec=1.2),
                    WordTimestamp(id="w3", text="here", start_sec=1.2, end_sec=1.6),
                ],
            )
        ],
    )
    ctx = EffectRenderContext(
        width=1080,
        height=1920,
        fps=30.0,
        duration_sec=4.0,
        stitched_transcript=tr,
        current_frame_bgr=base_bgr,
    )

    for eid in expected_new:
        mod = reg.load_python_renderer(eid)
        assert mod is not None, f"Missing Python renderer for {eid}"
        ev = CompositionEvent(
            event_id=f"ev_{eid}",
            effect_id=eid,
            track=reg.get(eid).manifest.default_track,  # type: ignore[union-attr]
            start_sec=0.0,
            end_sec=2.0,
            position=EventPosition(
                anchor="lower_third" if "caption" in eid or "lower" in eid else "top_band", x_norm=0.5, y_norm=0.68
            ),
            parameters=reg.apply_parameter_defaults(eid, {}),
        )
        if hasattr(mod, "apply_frame"):
            out = mod.apply_frame(base_bgr.copy(), 0.5, 15, ev, ctx)
            assert out.shape == base_bgr.shape
            assert not np.array_equal(out, base_bgr)
        else:
            canvas = Image.new("RGBA", (1080, 1920), (0, 0, 0, 0))
            mod.draw_overlay_rgba(canvas, 0.45, 14, ev, ctx)
            comp_bgr = alpha_composite_bgr_over_rgba(base_bgr, canvas)
            assert not np.array_equal(comp_bgr, base_bgr)
