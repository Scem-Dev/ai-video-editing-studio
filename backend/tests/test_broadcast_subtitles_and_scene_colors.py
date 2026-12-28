"""Tests for 3-7 word stationary English broadcast subtitles, ON/OFF toggle, 5yo simplicity, & scene-adaptive colors."""

from __future__ import annotations

import numpy as np
from PIL import Image

from app.core.caption_curator import (
    build_english_subtitle_pages,
    get_locked_subtitle_page_at,
    simplify_for_five_year_old,
)
from app.core.render_primitives import EffectRenderContext, alpha_composite_bgr_over_rgba
from app.core.video_theme_extractor import extract_scene_palette_from_frame
from app.schemas.composition import CompositionEvent, EventPosition
from app.schemas.transcript import ClipTranscript, TranscriptDocument, TranslatedSegmentSpan, WordTimestamp
from app.services.effect_registry import EffectRegistry


def test_stationary_3_to_7_word_english_pages_never_jump_or_emit_indic_gibberish() -> None:
    # Tamil speech with fluent English translation -> subtitles MUST be 3-7 word pure English pages!
    tr = TranscriptDocument(
        project_id="proj_en_sub",
        clips=[
            ClipTranscript(
                asset_id="a_roll",
                duration_sec=6.0,
                language="ta",
                translated_segments=[
                    TranslatedSegmentSpan(
                        start_sec=0.2,
                        end_sec=2.6,
                        text="இப்ப பாத்தீங்கன்னா லெட் ஆசிட் பேட்டரி 500 சைக்கிள் வரும்",
                        english_text="Lead acid batteries last five hundred charge cycles.",
                    ),
                    TranslatedSegmentSpan(
                        start_sec=2.8,
                        end_sec=5.2,
                        text="தினமும் பத்து கிலோமீட்டர் போறவங்களுக்கு இது போதும்",
                        english_text="This is great for short daily trips.",
                    ),
                ],
                words=[
                    WordTimestamp(id="w1", text="இப்ப", start_sec=0.2, end_sec=0.5),
                    WordTimestamp(id="w2", text="பாத்தீங்கன்னா", start_sec=0.5, end_sec=1.0),
                ],
            )
        ],
    )

    pages = build_english_subtitle_pages(tr, min_words=3, max_words=7)
    assert len(pages) >= 2
    for pg in pages:
        assert 3 <= len(pg["words"]) <= 7
        joined = " ".join(w["text"] for w in pg["words"])
        assert all(ord(c) < 128 for c in joined)
        assert "paath" not in joined.lower()

    # Verify page words stay 100% stationary between t=0.4s and t=1.4s while ONLY active word moves!
    cache: dict = {}
    p_early = get_locked_subtitle_page_at(tr, 0.4, cache=cache)
    p_mid = get_locked_subtitle_page_at(tr, 1.3, cache=cache)
    assert [w["text"] for w in p_early] == [w["text"] for w in p_mid]
    assert sum(1 for w in p_early if w["active"]) == 1
    assert sum(1 for w in p_mid if w["active"]) == 1
    assert [w["active"] for w in p_early] != [w["active"] for w in p_mid]


def test_five_year_old_simplifier_keeps_1_to_3_simple_words() -> None:
    assert simplify_for_five_year_old("The utilization of economical batteries", max_words=3) == "USE LOW COST"
    assert simplify_for_five_year_old("500+ Battery Cycles Lifespan", max_words=2) == "500+ BATTERY"


def test_scene_adaptive_colors_differ_across_different_video_sequences() -> None:
    # Scene A: Deep Ocean Blue studio background (BGR: high B)
    blue_scene = np.full((240, 240, 3), (210, 80, 20), dtype=np.uint8)
    # Scene B: Lush Forest Green outdoor shot (BGR: high G)
    green_scene = np.full((240, 240, 3), (35, 195, 30), dtype=np.uint8)

    pal_blue = extract_scene_palette_from_frame(blue_scene, seed_key="vid_a")
    pal_green = extract_scene_palette_from_frame(green_scene, seed_key="vid_b")
    assert pal_blue["hex"] != pal_green["hex"]
    assert pal_blue["card_tint_rgba"] != pal_green["card_tint_rgba"]


def test_all_10_new_simple_colorful_presets_discover_and_render() -> None:
    reg = EffectRegistry()
    ids = {e.id for e in reg.list_effects()}
    new_10 = {
        "big_number_pop",
        "simple_good_bad_pill",
        "vs_split_pill",
        "rough_circle_highlight",
        "rough_marker_underline",
        "simple_step_badge",
        "colorful_meter_bar",
        "donut_ring_stat",
        "arrow_change_badge",
        "scene_mood_aura",
    }
    assert new_10.issubset(ids)

    frame_bgr = np.full((1920, 1080, 3), (160, 75, 35), dtype=np.uint8)
    ctx = EffectRenderContext(width=1080, height=1920, fps=30.0, duration_sec=4.0, current_frame_bgr=frame_bgr)
    for eid in new_10:
        mod = reg.load_python_renderer(eid)
        assert mod is not None
        ev = CompositionEvent(
            event_id=f"e_{eid}",
            effect_id=eid,
            track=reg.get(eid).manifest.default_track,  # type: ignore[union-attr]
            start_sec=0.0,
            end_sec=2.5,
            position=EventPosition(anchor="top_band", x_norm=0.5, y_norm=0.16),
            parameters=reg.apply_parameter_defaults(eid, {}),
        )
        if hasattr(mod, "apply_frame"):
            out = mod.apply_frame(frame_bgr.copy(), 0.5, 15, ev, ctx)
            assert not np.array_equal(out, frame_bgr)
        else:
            canvas = Image.new("RGBA", (1080, 1920), (0, 0, 0, 0))
            mod.draw_overlay_rgba(canvas, 0.55, 16, ev, ctx)
            comp = alpha_composite_bgr_over_rgba(frame_bgr, canvas)
            assert not np.array_equal(comp, frame_bgr)
