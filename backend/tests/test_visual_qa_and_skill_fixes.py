"""Unit & visual integration tests for the 8 skill visual fixes and the Pre-Render AI Visual QA Gate."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from app.ai.base import AIProvider, UploadedMediaHandle
from app.core.agency_styles import _format_diamond_lines, render_ag_behind_head_badges, render_ag_curved_halo_text
from app.core.amethyst_styles import render_am_behind_head_glass
from app.core.eclipse_styles import render_ec_behind_head_disc
from app.core.gym_styles import render_gy_clone_rise_split
from app.core.hyperframes_presets_lib import draw_product_launch_cta_rgba
from app.core.lightbox_styles import render_lb_behind_head_word_tiles
from app.core.render_primitives import EffectRenderContext
from app.core.vlog_styles import render_vl_gold_place_title
from app.schemas.composition import CompositionDocument, CompositionEvent, EventPosition
from app.schemas.edl import Resolution
from app.services.effect_registry import get_effect_registry
from app.services.visual_qa_gate import (
    TilePatchSpec,
    VisualQACriticResponse,
    VisualQATileVerdict,
    deduplicate_overlapping_visual_events,
    run_pre_render_visual_qa,
)


class _StubVisionCriticProvider(AIProvider):
    """Deterministic stub AIProvider that simulates Gemini Vision returning a real structured patch."""

    def upload_media(self, file_path: Path, mime_type: str = "image/jpeg") -> UploadedMediaHandle:
        return UploadedMediaHandle(uri=f"stub://{file_path.name}", mime_type=mime_type, provider_name="stub")

    def cleanup_media(self, handle: UploadedMediaHandle) -> None:
        return None

    def _complete_json(self, *, system_prompt, user_prompt, json_schema, model=None, media=None) -> str:
        resp = VisualQACriticResponse(
            overall_score=8.8,
            summary="Detected clipped/low-contrast edit and nudged into clean upper safe zone.",
            verdicts=[
                VisualQATileVerdict(
                    tile_index=1,
                    event_id="evt_diamond",
                    status="fix",
                    score=7.2,
                    issues=["text_too_long"],
                    feedback="Shortened diamond badge text to 'BLUEPRINT' for crisp legibility.",
                    patch=TilePatchSpec(text_override="BLUEPRINT"),
                )
            ],
        )
        return resp.model_dump_json()


def _make_portrait_video(tmp_path: Path, w: int = 540, h: int = 960, frames: int = 90) -> Path:
    """Create a synthetic bright-wall portrait speaker video for fast deterministic QA testing."""
    vid = tmp_path / "portrait_speaker.mp4"
    writer = cv2.VideoWriter(str(vid), cv2.VideoWriter_fourcc(*"mp4v"), 30.0, (w, h))
    # Bright marble-like light wall (RGB ~230,226,220) + dark shoulders/head in center
    base = np.full((h, w, 3), (220, 226, 232), dtype=np.uint8)
    cv2.ellipse(base, (w // 2, int(h * 0.72)), (int(w * 0.40), int(h * 0.28)), 0, 0, 360, (38, 42, 48), -1)
    cv2.ellipse(base, (w // 2, int(h * 0.50)), (int(w * 0.16), int(h * 0.12)), 0, 0, 360, (82, 118, 165), -1)
    cv2.ellipse(base, (w // 2, int(h * 0.42)), (int(w * 0.15), int(h * 0.05)), 0, 180, 360, (25, 25, 30), -1)
    for _ in range(frames):
        writer.write(base)
    writer.release()
    return vid


def test_diamond_label_never_chops_mid_word():
    lines = _format_diamond_lines("STEP-BY-STEP")
    assert lines == ["STEP BY", "STEP"]
    assert all("ST" != ln.split()[-1] for ln in lines)


def test_all_8_fixed_skills_render_cleanly():
    h, w = 960, 540
    frame = np.full((h, w, 3), (222, 226, 230), dtype=np.uint8)
    cv2.ellipse(frame, (w // 2, int(h * 0.50)), (85, 110), 0, 0, 360, (88, 124, 170), -1)

    ad_dict = {
        "theme_key": "business_finance",
        "visual_style_mode": "ai_all_combined",
        "accent_hex": "#d97706",
        "secondary_hex": "#1d4ed8",
        "backdrop_dark_hex": "#0f172a",
        "backdrop_light_hex": "#f8fafc",
        "text_on_light_hex": "#0f172a",
        "text_on_dark_hex": "#f8fafc",
        "bg_luma": 225.0,
        "is_light_bg": True,
        "orientation": "portrait",
        "rationale": "test",
    }
    ctx = EffectRenderContext(width=w, height=h, fps=30.0, duration_sec=3.0, adaptive_style=ad_dict)
    ctx.current_frame_bgr = frame

    evs = [
        (
            render_ec_behind_head_disc,
            CompositionEvent(
                event_id="e1",
                effect_id="ec_behind_head_disc",
                track="behind_subject",
                start_sec=0.0,
                end_sec=2.0,
                parameters={"small_line": "things go", "big_line": "behind"},
            ),
        ),
        (
            render_ag_behind_head_badges,
            CompositionEvent(
                event_id="e2",
                effect_id="ag_behind_head_badges",
                track="behind_subject",
                start_sec=0.0,
                end_sec=2.0,
                parameters={"left_label": "STEP-BY-STEP", "right_label": "GROWTH"},
            ),
        ),
        (
            render_ag_curved_halo_text,
            CompositionEvent(
                event_id="e3",
                effect_id="ag_curved_halo_text",
                track="behind_subject",
                start_sec=0.0,
                end_sec=2.0,
                parameters={"arc_text": "INCOME PROOF", "chest_word": "REVEALED"},
            ),
        ),
        (
            render_lb_behind_head_word_tiles,
            CompositionEvent(
                event_id="e4",
                effect_id="lb_behind_head_word_tiles",
                track="behind_subject",
                start_sec=0.0,
                end_sec=2.0,
                parameters={"word": "SHOW"},
            ),
        ),
        (
            render_am_behind_head_glass,
            CompositionEvent(
                event_id="e5",
                effect_id="am_behind_head_glass",
                track="behind_subject",
                start_sec=0.0,
                end_sec=2.0,
                parameters={"kicker": "built right", "display_word": "SHINE", "glass_object": "crystal"},
            ),
        ),
        (
            render_gy_clone_rise_split,
            CompositionEvent(
                event_id="e6",
                effect_id="gy_clone_rise_split",
                track="video_fx",
                start_sec=0.0,
                end_sec=2.0,
                parameters={},
            ),
        ),
        (
            render_vl_gold_place_title,
            CompositionEvent(
                event_id="e7",
                effect_id="vl_gold_place_title",
                track="behind_subject",
                start_sec=0.0,
                end_sec=2.0,
                parameters={"place_name": "SOLID FOUNDATION"},
            ),
        ),
    ]
    for fn, ev in evs:
        out = fn(frame.copy(), 0.45, 15, ev, ctx)
        assert out.shape == frame.shape
        assert out.dtype == np.uint8

    # Test social follow pill with empty/placeholder handle sits cleanly in upper half (never over chin!)
    cta_canvas = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    cta_ev = CompositionEvent(
        event_id="e8",
        effect_id="product_launch_cta",
        track="motion_graphics",
        start_sec=0.0,
        end_sec=2.0,
        position=EventPosition(anchor="top_band", x_norm=0.5, y_norm=0.14),
        parameters={"style_mode": "social_follow_pill", "handle": "@creator"},
    )
    draw_product_launch_cta_rgba(cta_canvas, 0.50, 15, cta_ev, ctx)
    bb = cta_canvas.getbbox()
    assert bb is not None
    assert bb[3] < int(h * 0.40), f"Follow CTA should stay in upper safe zone, got bbox={bb}"


def test_pre_render_visual_qa_gate_catches_and_auto_repairs(tmp_path: Path):
    vid = _make_portrait_video(tmp_path, frames=150)
    registry = get_effect_registry()
    comp = CompositionDocument(
        project_id="proj_qa_test",
        composition_version=1,
        master_cut_version=1,
        resolution=Resolution(width=540, height=960),
        fps=30,
        adaptive_style={
            "theme_id": "business_finance",
            "visual_style_mode": "ai_all_combined",
            "accent_hex": "#d97706",
        },
        events=[
            CompositionEvent(
                event_id="evt_diamond",
                effect_id="ag_behind_head_badges",
                track="behind_subject",
                start_sec=0.2,
                end_sec=2.2,
                parameters={"left_label": "STEP-BY-STEP", "right_label": "GROWTH"},
            ),
            CompositionEvent(
                event_id="evt_placeholder_cta",
                effect_id="product_launch_cta",
                track="motion_graphics",
                start_sec=2.5,
                end_sec=4.5,
                position=EventPosition(anchor="lower_third", x_norm=0.5, y_norm=0.62),
                parameters={"style_mode": "social_follow_pill", "handle": "@creator", "button_text": "Follow"},
            ),
        ],
    )

    repaired, report = run_pre_render_visual_qa(
        a_roll_path=vid,
        composition=comp,
        registry=registry,
        output_dir=tmp_path / "qa_sheets",
        max_rounds=2,
        use_ai_critic=True,
        provider=_StubVisionCriticProvider(),
    )

    assert report.ai_critic_used is True
    assert report.rounds_run == 2
    assert report.total_edits_checked == 2
    assert report.fixed_count >= 1
    assert report.before_sheet_path and Path(report.before_sheet_path).is_file()
    assert report.after_sheet_path and Path(report.after_sheet_path).is_file()

    # Verify AI text patch applied to evt_diamond AND placeholder @creator cleared on evt_placeholder_cta!
    by_id = {ev.event_id: ev for ev in repaired.events}
    assert by_id["evt_diamond"].parameters["left_label"] == "BLUEPRINT"
    assert by_id["evt_placeholder_cta"].parameters["handle"] == ""


def test_deduplicate_blocks_overlapping_behind_head_and_top_pill():
    events = [
        CompositionEvent(
            event_id="h1",
            effect_id="ag_curved_halo_text",
            track="behind_subject",
            start_sec=10.0,
            end_sec=12.5,
            parameters={"arc_text": "PROVEN", "chest_word": "SETUP"},
        ),
        CompositionEvent(
            event_id="h2_dup",
            effect_id="ag_curved_halo_text",
            track="behind_subject",
            start_sec=10.2,
            end_sec=12.4,
            parameters={"arc_text": "COMPLETE", "chest_word": "SYSTEM"},
        ),
        CompositionEvent(
            event_id="g1",
            effect_id="gy_slit_red_title",
            track="behind_subject",
            start_sec=20.0,
            end_sec=22.5,
            parameters={"word": "DON'T RUSH"},
        ),
        CompositionEvent(
            event_id="pill_clash",
            effect_id="warning_badge",
            track="motion_graphics",
            start_sec=20.1,
            end_sec=22.0,
            parameters={"text": "HIGH LOSS RISK"},
        ),
        CompositionEvent(
            event_id="evt_social_follow_cta",
            effect_id="product_launch_cta",
            track="motion_graphics",
            start_sec=20.5,
            end_sec=22.5,
            parameters={"style_mode": "social_follow_pill", "handle": ""},
        ),
    ]
    cleaned = deduplicate_overlapping_visual_events(events)
    ids = {e.event_id for e in cleaned}
    assert "h1" in ids
    assert "h2_dup" not in ids
    assert "g1" in ids
    assert "pill_clash" not in ids
    assert "evt_social_follow_cta" in ids


def test_commercial_audio_sfx_v3_and_color_polish(tmp_path: Path):
    import wave

    from app.core.agency_styles import apply_agency_color_grade, render_ag_hero_kinetic_text
    from app.core.auto_sfx_planner import auto_populate_composition_sfx, choose_auto_music_bed
    from app.services.audio_mixer import ensure_starter_sfx_library

    catalog = ensure_starter_sfx_library(tmp_path / "sfx_root")
    for key in ("agency_swoosh_cut", "agency_riser_hit", "agency_sub_drop", "agency_groove_bed"):
        assert key in catalog and catalog[key].is_file()
        with wave.open(str(catalog[key]), "rb") as wf:
            pcm = np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16).astype(np.float32) / 32768.0
            assert float(np.max(np.abs(pcm))) >= 0.65, f"{key} should be peak-normalized for audible commercial punch"

    evs = [
        CompositionEvent(
            event_id="e_br", effect_id="b_roll_overlay", track="b_roll", start_sec=1.0, end_sec=3.0, parameters={}
        ),
        CompositionEvent(
            event_id="e_kin",
            effect_id="ag_hero_kinetic_text",
            track="motion_graphics",
            start_sec=3.2,
            end_sec=5.2,
            parameters={"top_line": "Real", "hero_word": "PROFITS", "bottom_line": "Monthly"},
        ),
    ]
    sfx = auto_populate_composition_sfx(evs, [], get_effect_registry())
    assert len(sfx) == 2
    assert all(-13.5 <= s.gain_db <= -7.0 for s in sfx)
    bed = choose_auto_music_bed(evs, visual_style_mode="ai_all_combined", existing_track_id=None)
    assert bed == "agency_groove_bed"

    # Commercial color grade adds clean midtone warmth without crushing highlights
    raw = np.full((640, 360, 3), (120, 125, 122), dtype=np.uint8)
    graded = apply_agency_color_grade(raw, strength=0.80)
    assert float(np.mean(graded[:, :, 2].astype(float) - graded[:, :, 0].astype(float))) > 5.0

    # Kinetic hero typography stays cleanly in upper safe zone above portrait face
    c = Image.new("RGBA", (540, 960), (0, 0, 0, 0))
    ctx = EffectRenderContext(width=540, height=960, fps=30.0, duration_sec=6.0)
    ctx.current_frame_bgr = np.full((960, 540, 3), (222, 226, 230), dtype=np.uint8)
    render_ag_hero_kinetic_text(c, 0.50, 15, evs[1], ctx)
    bb = c.getbbox()
    assert bb is not None and bb[3] < int(960 * 0.42)


def test_temporal_matte_cache_and_edl_cut_continuity_qa():
    import time

    from app.schemas.transcript import ClipTranscript, WordTimestamp
    from app.services.edl_stitcher import _polish_edl_cut_continuity
    from app.services.visual_analysis import compute_foreground_mask

    # 1. Temporal matte cache returns instantly on consecutive nearly-identical frames
    frame = np.full((640, 360, 3), (220, 224, 228), dtype=np.uint8)
    cv2.ellipse(frame, (180, 300), (65, 85), 0, 0, 360, (80, 110, 155), -1)
    m0 = compute_foreground_mask(frame, face_box_norm=[0.32, 0.34, 0.36, 0.24])
    t0 = time.perf_counter()
    m1 = compute_foreground_mask(frame, face_box_norm=[0.32, 0.34, 0.36, 0.24])
    dt_ms = (time.perf_counter() - t0) * 1000.0
    assert m0.shape == m1.shape
    assert dt_ms < 15.0, f"Cached consecutive matte should be <15ms, got {dt_ms:.1f}ms"

    # 2. Pre-Stitch A-Roll Continuity QA snaps mid-word slices & drops duplicate false-start takes
    words = [
        WordTimestamp(id="w1", asset_id="a1", text="Welcome", start_sec=1.0, end_sec=1.4),
        WordTimestamp(id="w2", asset_id="a1", text="everyone", start_sec=1.45, end_sec=1.9),
        WordTimestamp(id="w3", asset_id="a1", text="today", start_sec=1.95, end_sec=2.3),
        WordTimestamp(id="w4", asset_id="a1", text="Welcome", start_sec=3.0, end_sec=3.4),
        WordTimestamp(id="w5", asset_id="a1", text="everyone", start_sec=3.45, end_sec=3.9),
        WordTimestamp(id="w6", asset_id="a1", text="today", start_sec=3.95, end_sec=4.35),
        WordTimestamp(id="w7", asset_id="a1", text="friends", start_sec=4.4, end_sec=4.9),
    ]
    clip = ClipTranscript(asset_id="a1", duration_sec=10.0, words=words)
    # Cut 1 slices mid-word ('Welcome' at 1.2s) AND is a duplicate false-start of Cut 2!
    raw = [("s1", "a1", 1.2, 2.3), ("s2", "a1", 3.0, 4.7)]
    polished = _polish_edl_cut_continuity(raw, clips_by_asset={"a1": clip}, asset_durations={"a1": 10.0})
    assert len(polished) == 1
    assert polished[0][0] == "s2"
    # End snapped cleanly past 'friends' (4.9s) instead of chopping at 4.7s!
    assert polished[0][3] >= 4.9


def test_visual_qa_skill_swap_and_delta_round2(tmp_path: Path):
    class _SwapStub(AIProvider):
        def upload_media(self, file_path: Path, mime_type: str = "image/jpeg") -> UploadedMediaHandle:
            return UploadedMediaHandle(uri=f"stub://{file_path.name}", mime_type=mime_type, provider_name="stub")

        def cleanup_media(self, handle: UploadedMediaHandle) -> None:
            return None

        def _complete_json(self, *, system_prompt, user_prompt, json_schema, model=None, media=None) -> str:
            return VisualQACriticResponse(
                overall_score=8.9,
                summary="Swapped clashing skill to clean behind-head word.",
                verdicts=[
                    VisualQATileVerdict(
                        tile_index=1,
                        event_id="evt_swap_me",
                        status="fix",
                        score=6.8,
                        issues=["awkward_layout"],
                        feedback="Swapped to clean behind-head word tile.",
                        patch=TilePatchSpec(swap_effect_id="lb_behind_head_word_tiles", text_override="CLARITY"),
                    )
                ],
            ).model_dump_json()

    vid = _make_portrait_video(tmp_path, frames=120)
    comp = CompositionDocument(
        project_id="proj_swap",
        composition_version=1,
        master_cut_version=1,
        resolution=Resolution(width=540, height=960),
        fps=30,
        events=[
            CompositionEvent(
                event_id="evt_swap_me",
                effect_id="ag_behind_head_badges",
                track="behind_subject",
                start_sec=0.3,
                end_sec=2.3,
                parameters={"left_label": "OLD", "right_label": "BADGE"},
            )
        ],
    )
    repaired, rep = run_pre_render_visual_qa(
        a_roll_path=vid,
        composition=comp,
        registry=get_effect_registry(),
        output_dir=tmp_path / "qa_swap",
        max_rounds=2,
        use_ai_critic=True,
        provider=_SwapStub(),
    )
    assert rep.rounds_run == 2
    assert repaired.events[0].effect_id == "lb_behind_head_word_tiles"
    assert repaired.events[0].parameters["word"] == "CLARITY"



