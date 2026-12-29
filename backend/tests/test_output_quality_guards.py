"""Permanent regression tests guarding against visual, audio, copy, and cut-ending bugs."""

from __future__ import annotations

import re
import subprocess
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image

from app.core.amethyst_styles import render_am_cursor_click_ripple
from app.core.ffmpeg_utils import run_ffmpeg
from app.core.ghost_editor_styles import render_ghost_editor_style
from app.core.learned_preset_engine import render_learned_blueprint_rgba
from app.core.render_primitives import EffectRenderContext, clip_text_words
from app.core.skill_morph_engine import composite_morph_companion_vector
from app.schemas.composition import AudioMixConfig, CompositionEvent, EventPosition
from app.schemas.transcript import ClipTranscript, WordTimestamp
from app.services.audio_mixer import mix_composition_audio
from app.services.edl_stitcher import _polish_edl_cut_continuity
from app.services.skill_diversity_engine import (
    VideoGenreProfile,
    filter_and_upgrade_events_for_genre_and_coherence,
    is_coherent_graphic_phrase,
)


def test_companion_vector_skips_cards_and_ctas_by_default() -> None:
    """Random Vector Vault icons must NOT be stamped over cards, CTAs, or typography by default."""
    for eid in ("product_launch_cta", "ag_hero_kinetic_text", "stop_motion_collage", "ge_caption_news"):
        canvas = Image.new("RGBA", (720, 1280), (0, 0, 0, 0))
        ev = SimpleNamespace(
            effect_id=eid,
            parameters={"_morph": {"vector_id": "rocket_3d", "vector_placement": "top_right_sticker"}},
        )
        composite_morph_companion_vector(
            canvas,
            ev,
            0.5,
            15,
            bbox=(100, 160, 620, 290),
            primary_hex="#6366f1",
            secondary_hex="#22d3ee",
            accent_hex="#f97316",
        )
        assert canvas.getbbox() is None, f"Unexpected companion sticker drawn onto {eid}!"


def test_stop_motion_collage_dark_ink_and_no_top_clipping(tmp_path: Path) -> None:
    """stop_motion_collage must draw high-contrast dark ink on paper with zero ascender clipping."""
    frame_bgr = np.full((1280, 720, 3), 40, dtype=np.uint8)
    ctx = EffectRenderContext(width=720, height=1280, fps=30, duration_sec=5.0, current_frame_bgr=frame_bgr)
    bp_file = tmp_path / "blueprint.json"
    bp_file.write_text('{"layout_archetype": "stop_motion_collage"}', encoding="utf-8")
    ev = CompositionEvent(
        event_id="ev_smc",
        effect_id="learned_style_card",
        track="motion_graphics",
        start_sec=1.0,
        end_sec=4.0,
        position=EventPosition(anchor="top_band", x_norm=0.5, y_norm=0.18),
        parameters={
            "archetype": "stop_motion_collage",
            "headline": "DON'T JUST VISIT TAJ MAHAL",
            "badge_text": "DELHI MUST VISIT",
            "accent_color": "#F97316",
            "secondary_color": "#FACC15",
        },
        justification="test collage card",
    )
    canvas = Image.new("RGBA", (720, 1280), (0, 0, 0, 0))
    render_learned_blueprint_rgba(canvas, 0.55, 16, ev, ctx, bp_file)
    bbox = canvas.getbbox()
    assert bbox is not None
    # Card sits cleanly inside canvas with top breathing margin
    assert bbox[1] >= 12
    # Paper card has high-contrast dark ink pixels (rgb < 40) for the headline
    arr = np.asarray(canvas, dtype=np.uint8)
    roi = arr[bbox[1] + 20 : bbox[3] - 12, bbox[0] + 20 : bbox[2] - 20]
    dark_ink_px = int(
        np.sum((roi[:, :, 3] > 200) & (roi[:, :, 0] < 45) & (roi[:, :, 1] < 45) & (roi[:, :, 2] < 45))
    )
    assert dark_ink_px >= 150, f"Expected crisp dark ink headline on light paper, got only {dark_ink_px} dark pixels"


def test_clip_text_words_never_chops_mid_word() -> None:
    """Word-boundary truncation must NEVER produce clipped partial words like 'marke' or 'NEW TE'."""
    assert clip_text_words("we haven't done enough marketing", 28) == "we haven't done enough"
    assert clip_text_words("time to build NEW TECH", 20) == "time to build NEW"
    assert clip_text_words("REAL-TIME RANGE DISPLAY", 24) == "REAL-TIME RANGE DISPLAY"
    assert clip_text_words("Supercalifragilistic", 10) == "Supercalif"


def test_amethyst_and_caption_news_render_cleanly_in_portrait() -> None:
    """Amethyst display word & Ghost Editor caption news fit safely inside 720x1280 portrait canvas."""
    frame_bgr = np.full((1280, 720, 3), 24, dtype=np.uint8)
    ctx = EffectRenderContext(width=720, height=1280, fps=30, duration_sec=5.0, current_frame_bgr=frame_bgr)

    ev_am = CompositionEvent(
        event_id="ev_am",
        effect_id="am_cursor_click_ripple",
        track="motion_graphics",
        start_sec=0.0,
        end_sec=3.0,
        position=EventPosition(anchor="full_frame", x_norm=0.5, y_norm=0.5),
        parameters={"kicker": "time to build", "display_word": "NEW TECH"},
        justification="test amethyst",
    )
    out_am = render_am_cursor_click_ripple(frame_bgr, 0.65, 18, ev_am, ctx)
    assert out_am.shape == frame_bgr.shape

    ev_ge = CompositionEvent(
        event_id="ev_ge",
        effect_id="ge_caption_news",
        track="motion_graphics",
        start_sec=0.0,
        end_sec=3.0,
        position=EventPosition(anchor="top_band", x_norm=0.5, y_norm=0.18),
        parameters={
            "channel_bug": "EV EXPO",
            "source_tag": "R&D INSIGHT",
            "lead_text": "we haven't done enough marketing",
            "keyword": "REALITY",
        },
        justification="test caption news",
    )
    ge_canvas = Image.new("RGBA", (720, 1280), (0, 0, 0, 0))
    render_ghost_editor_style("ge_caption_news", ge_canvas, 0.65, 18, ev_ge, ctx)
    ge_bbox = ge_canvas.getbbox()
    assert ge_bbox is not None
    assert ge_bbox[0] >= 0 and ge_bbox[2] <= 720


def test_coherence_guard_blocks_placeholders_orphans_and_duplicate_subtitles() -> None:
    """Placeholder leaks, SaaS CRM leaks, orphan single nouns, and duplicate subtitles are rejected/cleaned."""
    bad_phrases = [
        "Highlight LIKE This",
        "WERE SAME",
        "MODEL",
        "VIEW",
        "GOOD",
        "SITTING",
        "PURCHASE COMPLETE",
        "CLIENT ONBOARDED",
    ]
    for phrase in bad_phrases:
        assert not is_coherent_graphic_phrase(phrase), f"Should reject incoherent/leaked phrase: {phrase!r}"

    assert is_coherent_graphic_phrase("REAL-TIME RANGE")
    assert is_coherent_graphic_phrase("CONVERT PETROL TO EV")

    profile = VideoGenreProfile(
        genre="business_tech_explainer",
        allow_corporate_flowcharts=True,
        allow_ai_generated_people_broll=True,
        allow_social_cta=True,
        allow_agency_outro=False,
        prefer_split_50_50_on_opaque=True,
    )
    ev_bad = CompositionEvent(
        event_id="ev_bad",
        effect_id="ag_hero_kinetic_text",
        track="motion_graphics",
        start_sec=2.0,
        end_sec=4.0,
        position=EventPosition(anchor="top_band", x_norm=0.5, y_norm=0.16),
        parameters={"top_line": "Highlight", "hero_word": "LIKE", "bottom_line": "This"},
        justification="bad leak",
    )
    ev_dup_sub = CompositionEvent(
        event_id="ev_dup",
        effect_id="learned_style_card",
        track="motion_graphics",
        start_sec=5.0,
        end_sec=8.0,
        position=EventPosition(anchor="top_band", x_norm=0.5, y_norm=0.18),
        parameters={"headline": "CUSTOMERS SITTING", "subtitle": "Sitting"},
        justification="dup sub",
    )
    kept = filter_and_upgrade_events_for_genre_and_coherence([ev_bad, ev_dup_sub], profile)
    assert [e.event_id for e in kept] == ["ev_dup"]
    assert kept[0].parameters.get("subtitle") == ""


def test_audio_mixer_true_peak_stays_below_minus_one_dbfs(tmp_path: Path) -> None:
    """Audio mixer limiter (`level=disabled`, `limit=0.84`) must prevent digital clipping (> -1.0 dBFS True Peak)."""
    src_mp4 = tmp_path / "hot_input.mp4"
    out_mp4 = tmp_path / "mixed_output.mp4"
    # Create a 4s video with very hot (-0.5 dBFS) sine+impulse dialogue so any auto-makeup limiter would clip!
    run_ffmpeg(
        [
            "-y",
            "-f",
            "lavfi",
            "-i",
            "color=c=black:s=320x240:r=25:d=4",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:sample_rate=48000:duration=4,volume=0.95",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            str(src_mp4),
        ]
    )
    mix_composition_audio(
        video_with_dialogue_path=src_mp4,
        output_video_path=out_mp4,
        audio_mix=AudioMixConfig(
            music_track_id="minimal_pulse_bed",
            music_base_db=-18.0,
            duck_under_speech_db=-10.0,
            target_lufs=-14.0,
            sfx_events=[],
        ),
    )
    assert out_mp4.is_file()

    # Measure real True Peak via FFmpeg ebur128
    proc = subprocess.run(
        [
            "ffmpeg",
            "-hide_banner",
            "-i",
            str(out_mp4),
            "-af",
            "ebur128=peak=true",
            "-f",
            "null",
            "-",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    matches = re.findall(r"Peak:\s*([+-]?\d+(?:\.\d+)?)\s*dBFS", proc.stderr)
    assert matches, f"Could not parse ebur128 True Peak from stderr:\n{proc.stderr[-500:]}"
    true_peak_db = float(matches[-1])
    assert true_peak_db <= -0.9, f"Digital clipping regression! Measured True Peak = {true_peak_db:+.2f} dBFS"


def test_edl_stitcher_trims_dangling_fragment_and_adds_breath_tail() -> None:
    """Final cut must trim trailing unfinished sentence starts AND keep +0.20s breath tail on last word."""
    words = [
        WordTimestamp(id="w1", text="Visit", start_sec=0.20, end_sec=0.55),
        WordTimestamp(id="w2", text="India", start_sec=0.60, end_sec=1.00),
        WordTimestamp(id="w3", text="Gate", start_sec=1.05, end_sec=1.40),
        WordTimestamp(id="w4", text="at", start_sec=1.45, end_sec=1.60),
        WordTimestamp(id="w5", text="night.", start_sec=1.65, end_sec=2.10),
        # 0.65s pause then an unfinished 2-word start of next sentence chopped off at 3.20s
        WordTimestamp(id="w6", text="Taj", start_sec=2.75, end_sec=2.95),
        WordTimestamp(id="w7", text="Mahal", start_sec=2.98, end_sec=3.20),
    ]
    clip = ClipTranscript(asset_id="a1", filename="clip.mp4", duration_sec=5.0, words=words)
    polished = _polish_edl_cut_continuity(
        [("seg1", "a1", 0.15, 3.22)],
        clips_by_asset={"a1": clip},
        asset_durations={"a1": 5.0},
    )
    assert len(polished) == 1
    _, _, s_in, s_out = polished[0]
    # Must have trimmed off the dangling "Taj Mahal" fragment and stopped cleanly after "night." + breath tail!
    assert 2.25 <= s_out <= 2.35, f"Expected trim after 'night.' (2.25..2.35s), got {s_out}"

    # Case 2: Tight ending on final word without dangling fragment -> must pad +0.20s breath tail!
    words2 = [
        WordTimestamp(id="x1", text="Check", start_sec=0.20, end_sec=0.60),
        WordTimestamp(id="x2", text="real-time", start_sec=0.65, end_sec=1.20),
        WordTimestamp(id="x3", text="range.", start_sec=1.25, end_sec=1.70),
    ]
    clip2 = ClipTranscript(asset_id="a2", filename="clip2.mp4", duration_sec=4.0, words=words2)
    polished2 = _polish_edl_cut_continuity(
        [("seg2", "a2", 0.15, 1.72)],
        clips_by_asset={"a2": clip2},
        asset_durations={"a2": 4.0},
    )
    assert polished2[0][3] >= 1.89, f"Expected >= 1.89s breath tail after 1.70s word end, got {polished2[0][3]}"
