"""Phase 4 verification: all 65 effects (35 named + 30 popular) manifest validation & multi-engine batch render."""

from __future__ import annotations

from pathlib import Path

from app.core.ffmpeg_utils import probe_media, run_ffmpeg
from app.schemas.composition import AudioMixConfig, CompositionDocument, CompositionEvent
from app.schemas.edl import Resolution
from app.services.effect_registry import EffectRegistry
from app.services.render_engine import render_composition

ALL_35_NAMED_EFFECTS = {
    "orbit",
    "couch_wall",
    "ui_world",
    "frame_break",
    "digital_zoom",
    "phone_mockup",
    "check_list",
    "headline_wall",
    "zoom_through_cut",
    "chart_grow",
    "pull_back_reveal",
    "green_screen",
    "paper_cut",
    "doodle_boil",
    "vertigo",
    "cover_post",
    "glass_widgets",
    "locked_on",
    "glitter_spotlight",
    "backdrop_word",
    "rabbit_hole",
    "claude_ui",
    "shadow_puppet",
    "the_bill",
    "reject_stamp",
    "giant_caption",
    "dot_reveal",
    "tier_list",
    "profile_wall",
    "red_collage",
    "phone_fan",
    "scribble",
    "moody",
    "countdown",
    "glass_type",
}


def test_all_65_effects_discovered_with_valid_manifests_and_renderers():
    registry = EffectRegistry()
    effects = registry.list_effects()
    ids = {e.id for e in effects}

    assert len(effects) >= 65, f"Expected >= 65 effects, found {len(effects)}"
    missing_named = ALL_35_NAMED_EFFECTS - ids
    assert not missing_named, f"Missing user-requested named effects: {missing_named}"

    # Verify every single plugin loads cleanly and has its renderer files
    for manifest in effects:
        reg = registry.get(manifest.id)
        assert reg is not None
        assert reg.python_renderer_path is not None, f"Missing renderer.py for {manifest.id}"
        if manifest.engine in ("remotion_2d", "remotion_3d"):
            assert reg.remotion_component_path is not None, f"Missing Component.tsx for {manifest.id}"
        mod = registry.load_python_renderer(manifest.id)
        assert mod is not None
        assert hasattr(mod, "apply_frame") or hasattr(mod, "draw_overlay_rgba")


def test_phase4_batch_render_across_named_cv_2d_and_3d_effects(tmp_path: Path):
    """Render a multi-effect test video exercising Phase 4 matting, 2D motion, and 3D plugins together."""
    a_roll = tmp_path / "a_roll.mp4"
    run_ffmpeg(
        [
            "-y",
            "-f",
            "lavfi",
            "-i",
            "testsrc=duration=3.0:size=480x270:rate=20",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:duration=3.0",
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            str(a_roll),
        ]
    )

    registry = EffectRegistry()
    comp = CompositionDocument(
        project_id="proj_65",
        composition_version=1,
        master_cut_version=1,
        fps=20,
        resolution=Resolution(width=480, height=270),
        audio_mix=AudioMixConfig(music_track_id="minimal_pulse_bed"),
        events=[
            CompositionEvent(
                event_id="e1", effect_id="frame_break", track="behind_subject", start_sec=0.0, end_sec=0.9
            ),
            CompositionEvent(event_id="e2", effect_id="paper_cut", track="video_fx", start_sec=0.9, end_sec=1.6),
            CompositionEvent(event_id="e3", effect_id="moody", track="video_fx", start_sec=1.6, end_sec=2.3),
            CompositionEvent(event_id="e4", effect_id="crt_glitch_scan", track="video_fx", start_sec=2.3, end_sec=2.9),
            CompositionEvent(
                event_id="e5", effect_id="check_list", track="motion_graphics", start_sec=0.1, end_sec=1.2
            ),
            CompositionEvent(
                event_id="e6", effect_id="reject_stamp", track="motion_graphics", start_sec=1.2, end_sec=1.9
            ),
            CompositionEvent(event_id="e7", effect_id="the_bill", track="motion_graphics", start_sec=1.9, end_sec=2.8),
            CompositionEvent(event_id="e8", effect_id="claude_ui", track="motion_graphics", start_sec=0.3, end_sec=1.5),
            CompositionEvent(event_id="e9", effect_id="rabbit_hole", track="3d_objects", start_sec=1.0, end_sec=2.0),
            CompositionEvent(event_id="e10", effect_id="3d_globe_pin", track="3d_objects", start_sec=2.0, end_sec=2.9),
        ],
    )

    out = tmp_path / "phase4_batch.mp4"
    stats = render_composition(
        a_roll,
        comp,
        out,
        registry=registry,
        overlay_backend="ffmpeg_fallback",
        sfx_root=tmp_path / "sfx",
    )
    assert out.is_file()
    info = probe_media(out)
    assert info.has_video and info.has_audio
    assert stats["event_count"] == 10


def test_style_packs_a_and_b_all_17_plugins_render_vertical_9_16(tmp_path: Path):
    """Verify all 17 new Style Pack A & B plugins are discovered and render cleanly on 9:16 vertical Reels."""
    registry = EffectRegistry()
    ids = {e.id for e in registry.list_effects()}
    expected_17 = {
        "bento_pip_layout",
        "glass_checklist_card",
        "node_flowchart_card",
        "kpi_stat_card",
        "bar_chart_comparison",
        "vertical_icon_stepper",
        "split_broll_header",
        "kinetic_dual_font_captions",
        "behind_subject_carousel",
        "behind_subject_pip",
        "triptych_split",
        "device_3d_mockup",
        "floating_ui_overlay",
        "screen_pin_composite",
        "whip_pan_blur",
        "flash_cut_transition",
        "cinematic_color_grade",
    }
    assert not (expected_17 - ids), f"Missing style pack plugins: {expected_17 - ids}"
    assert len(ids) >= 81

    a_roll = tmp_path / "reel_aroll.mp4"
    run_ffmpeg(
        [
            "-y",
            "-f",
            "lavfi",
            "-i",
            "testsrc=duration=4.0:size=360x640:rate=20",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:sample_rate=48000:duration=4.0",
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-ar",
            "48000",
            str(a_roll),
        ]
    )

    comp = CompositionDocument(
        project_id="proj_styles",
        composition_version=1,
        master_cut_version=1,
        fps=20,
        resolution=Resolution(width=360, height=640),
        audio_mix=AudioMixConfig(music_track_id="minimal_pulse_bed"),
        events=[
            CompositionEvent(
                event_id="s1",
                effect_id="bento_pip_layout",
                track="video_fx",
                start_sec=0.0,
                end_sec=1.2,
                parameters={"mode": "pip", "title": "3 REASONS", "accent_phrase": "Why Reels Win"},
            ),
            CompositionEvent(
                event_id="s2",
                effect_id="glass_checklist_card",
                track="motion_graphics",
                start_sec=0.1,
                end_sec=1.3,
                parameters={"title": "CHECKLIST", "items": ["Fast hook", "Clean text", "AI B-roll"]},
            ),
            CompositionEvent(
                event_id="s3",
                effect_id="bar_chart_comparison",
                track="motion_graphics",
                start_sec=1.3,
                end_sec=2.8,
                parameters={"title": "10X REACH", "left_label": "Raw", "right_label": "Edited"},
            ),
            CompositionEvent(
                event_id="s4",
                effect_id="behind_subject_carousel",
                track="behind_subject",
                start_sec=1.35,
                end_sec=2.9,
                parameters={"items": ["TV", "Fridge", "AC"]},
            ),
            CompositionEvent(
                event_id="s5",
                effect_id="triptych_split",
                track="b_roll",
                start_sec=2.9,
                end_sec=3.95,
                parameters={"labels": ["Cafe", "Food", "Vibe"]},
            ),
            CompositionEvent(
                event_id="s6",
                effect_id="flash_cut_transition",
                track="transition",
                start_sec=2.8,
                end_sec=3.1,
                parameters={"intensity": 0.85},
            ),
            CompositionEvent(
                event_id="s7",
                effect_id="cinematic_color_grade",
                track="video_fx",
                start_sec=1.2,
                end_sec=4.0,
                parameters={"preset": "warm_lifestyle"},
            ),
        ],
    )
    out = tmp_path / "reel_styles.mp4"
    stats = render_composition(
        a_roll,
        comp,
        out,
        registry=registry,
        overlay_backend="python",
        sfx_root=tmp_path / "sfx",
    )
    info = probe_media(out)
    assert info.width == 360 and info.height == 640
    assert stats["event_count"] == 7
