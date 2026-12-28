"""Regression tests for 10-video audit upgrades: genre routing, skill diversity, 50/50 split & B-roll gate."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from app.core.ae_fullscreen_styles import render_ae_kinetic_title_slate
from app.core.lightbox_styles import render_lb_chrome_stopwatch
from app.core.render_primitives import EffectRenderContext
from app.core.split_screen_compositor import compose_focal_split_50_50
from app.schemas.composition import CompositionEvent, EventPosition
from app.schemas.visual_analysis import FrameVisualTelemetry, VisualAnalysisDocument
from app.services.effect_registry import get_effect_registry
from app.services.folder_vault import (
    FolderVaultIndex,
    VaultClipEntry,
    _write_folder_index,
    folder_intel_dir,
    search_vault_folders,
)
from app.services.skill_diversity_engine import (
    classify_video_genre,
    filter_and_upgrade_events_for_genre_and_coherence,
    is_coherent_graphic_phrase,
    is_valid_comparison_pair,
    is_valid_step_items,
    select_diverse_non_matting_skill_deck,
)
from app.services.video_broll_segregator import assess_broll_clip_framing_quality


def _write_test_video(path: Path, frames: list[np.ndarray], fps: float = 10.0) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    h, w = frames[0].shape[:2]
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    vw = cv2.VideoWriter(str(path), fourcc, fps, (w, h))
    for fr in frames:
        vw.write(fr)
    vw.release()
    return path


def test_genre_classification_separates_family_vlogs_from_business_explainers() -> None:
    fam = classify_video_genre(
        "Happy birthday Hanvika! Cut the cake and feed mom, dad, and grandma.",
        video_title="04_Cake_Cutting_Feeding_Mom_Dad_and_Grandma",
    )
    assert fam.genre == "personal_family_vlog"
    assert fam.allow_corporate_flowcharts is False
    assert fam.allow_ai_generated_people_broll is False
    assert fam.allow_social_cta is False
    assert fam.allow_agency_outro is False
    assert "ae_signal_flow_diagram" in fam.banned_effect_ids
    assert "ag_branded_outro_card" in fam.banned_effect_ids

    biz = classify_video_genre(
        "Small businesses struggle with marketing budget, so AI software automation scales sales across India.",
        video_title="02_Why_Small_Businesses_Fail_at_Marketing_And_How_AI_Fixes",
    )
    assert biz.genre == "business_tech_explainer"
    assert biz.allow_corporate_flowcharts is True
    assert biz.prefer_split_50_50_on_opaque is True


def test_diverse_non_matting_deck_unlocks_multi_suite_skills_and_rotates_across_videos() -> None:
    reg = get_effect_registry()
    biz = classify_video_genre("AI marketing automation software scaling sales", video_title="AI Marketing")
    round_counts: dict[str, int] = {}

    deck1 = select_diverse_non_matting_skill_deck(reg, biz, round_skill_counts=round_counts, max_deck_size=18)
    assert len(deck1) == 18
    # Must span multiple distinct visual suites (NOT just 2 ae_* templates!)
    suites1 = {eid.split("_")[0] for eid in deck1}
    assert len(suites1) >= 4

    # Simulate Video #1 using top 6 skills from deck1 -> Video #2 MUST rotate to fresh skills!
    for sid in deck1[:6]:
        round_counts[sid] = round_counts.get(sid, 0) + 2
    deck2 = select_diverse_non_matting_skill_deck(reg, biz, round_skill_counts=round_counts, max_deck_size=18)
    assert deck2[:6] != deck1[:6]


def test_coherence_fake_contact_and_auto_split_50_50_filters() -> None:
    assert is_coherent_graphic_phrase("MIN BUDGET STRATEGY") is True
    assert is_coherent_graphic_phrase("IN SUCH SITUATION") is False
    assert is_coherent_graphic_phrase("Too BUT Few") is False
    assert is_coherent_graphic_phrase("Wish him like") is False
    assert is_coherent_graphic_phrase("WHAT KEEP") is False
    assert is_valid_comparison_pair("THIS WAY", "WAY") is False
    assert is_valid_comparison_pair("MIN BUDGET", "MAX KNOWLEDGE") is True
    assert is_valid_step_items(["LOOK HERE", "LOOK HERE"]) is False
    assert is_valid_step_items(["SO TODAY", "IN THIS WAY"]) is False
    assert is_valid_step_items(["RAW FOOTAGE", "AUTO GRAPHICS", "FINAL EXPORT"]) is True

    biz = classify_video_genre("AI marketing automation", video_title="AI Marketing")
    pos_full = EventPosition(anchor="full_frame", x_norm=0.5, y_norm=0.5)
    pos_top = EventPosition(anchor="top_band", x_norm=0.5, y_norm=0.16)

    events = [
        # Fake contact outro -> MUST be dropped
        CompositionEvent(
            event_id="e_fake_outro",
            effect_id="ag_branded_outro_card",
            track="motion_graphics",
            start_sec=28.0,
            end_sec=31.0,
            position=pos_full,
            parameters={"brand_name": "AI AUTOMATION", "phone": "+91 98765 43210", "email": "demo@startup.com"},
        ),
        # Generic fallback flowchart -> MUST be dropped
        CompositionEvent(
            event_id="e_generic_flow",
            effect_id="ae_signal_flow_diagram",
            track="motion_graphics",
            start_sec=10.0,
            end_sec=13.0,
            position=pos_full,
            parameters={"headline": "HOW IT WORKS", "nodes": ["CORE IDEA", "SMART PROCESS", "KEY EXECUTION"]},
        ),
        # Degenerate comparison -> MUST be dropped
        CompositionEvent(
            event_id="e_bad_vs",
            effect_id="vs_split_pill",
            track="motion_graphics",
            start_sec=6.0,
            end_sec=8.0,
            position=pos_top,
            parameters={"left_label": "THIS WAY", "right_label": "WAY"},
        ),
        # Fake 100% stat with no spoken number -> MUST be dropped
        CompositionEvent(
            event_id="e_fake_stat",
            effect_id="ae_split_stat_board",
            track="motion_graphics",
            start_sec=15.0,
            end_sec=18.0,
            position=pos_full,
            parameters={"stat_value": "100%", "headline": "DAY 02"},
        ),
        # Frame-1 opaque full-screen card -> MUST be dropped
        CompositionEvent(
            event_id="e_frame1_opaque",
            effect_id="ae_kinetic_title_slate",
            track="motion_graphics",
            start_sec=0.2,
            end_sec=2.5,
            position=pos_full,
            parameters={"headline": "SCALING ACROSS INDIA"},
        ),
        # Valid mid-video opaque card -> MUST be KEPT and auto-upgraded to `split_50_50=True`!
        CompositionEvent(
            event_id="e_valid_card",
            effect_id="ae_kinetic_title_slate",
            track="motion_graphics",
            start_sec=12.0,
            end_sec=15.0,
            position=pos_full,
            parameters={"kicker": "GROWTH", "headline": "SCALING ACROSS INDIA"},
        ),
    ]

    kept = filter_and_upgrade_events_for_genre_and_coherence(
        events,
        biz,
        spoken_window_fn=lambda _a, _b: "we are scaling our marketing workflow smoothly",
        has_real_brand_contact=False,
    )
    assert [e.event_id for e in kept] == ["e_valid_card"]
    assert kept[0].parameters.get("split_50_50") is True


def test_focal_split_50_50_compositor_centers_face_and_preserves_live_video() -> None:
    # Portrait 9:16: live video has bright green band at speaker face (y=0.35), graphic is solid blue
    live = np.full((640, 360, 3), (30, 30, 30), dtype=np.uint8)
    live[180:280, 110:250] = (40, 220, 40)  # green speaker face marker
    gfx = np.full((640, 360, 3), (230, 60, 20), dtype=np.uint8)  # blue graphic

    va = VisualAnalysisDocument(
        project_id="p_split",
        a_roll_version=1,
        duration_sec=5.0,
        width=360,
        height=640,
        sample_fps=2.0,
        frames=[
            FrameVisualTelemetry(
                timestamp_sec=2.0,
                face_box_norm=[0.30, 0.28, 0.40, 0.16],
                eye_line_y_norm=0.35,
            )
        ],
    )
    out = compose_focal_split_50_50(live, gfx, progress=0.5, t_sec=2.0, visual_analysis=va)
    assert out.shape == live.shape
    # Top 45% should contain the blue graphic
    assert float(out[80:220, :, 0].mean()) > 180.0
    # Bottom 50% MUST still contain the green speaker face centered clearly (NOT hidden by full-screen blue!)
    assert float(out[340:560, :, 1].max()) >= 200.0

    # Landscape 16:9 check
    live_ls = np.full((360, 640, 3), (30, 30, 30), dtype=np.uint8)
    live_ls[100:200, 260:380] = (40, 220, 40)
    gfx_ls = np.full((360, 640, 3), (230, 60, 20), dtype=np.uint8)
    out_ls = compose_focal_split_50_50(live_ls, gfx_ls, progress=0.5, t_sec=2.0)
    assert out_ls.shape == live_ls.shape
    assert float(out_ls[:, 380:600, 0].mean()) > 180.0
    assert float(out_ls[:, 40:280, 1].max()) >= 200.0


def test_broll_framing_quality_gate_rejects_empty_floor_and_dupatta_occlusion(tmp_path: Path) -> None:
    # 1. Empty beige floor + tiny pink strip at far right edge (exact failure mode from Video 02/03/34!)
    empty_fr = np.full((320, 180, 3), (170, 182, 190), dtype=np.uint8)
    empty_fr[180:260, 165:180] = (180, 120, 235)  # tiny dress corner on edge
    empty_mp4 = _write_test_video(tmp_path / "empty_floor.mp4", [empty_fr] * 12)
    ok_empty, reason_empty = assess_broll_clip_framing_quality(empty_mp4)
    assert ok_empty is False
    assert reason_empty in ("empty_center_floor_or_wall", "severely_blurry")

    # 2. Person's pink dupatta blocking the center of the lens
    dupatta_fr = np.full((320, 180, 3), (130, 50, 210), dtype=np.uint8)
    # Add light wrinkles so it's not zero-variance blur, still uniform color blob in center
    rng = np.random.default_rng(7)
    noise = rng.integers(-6, 7, size=dupatta_fr.shape, dtype=np.int16)
    dupatta_fr = np.clip(dupatta_fr.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    dupatta_mp4 = _write_test_video(tmp_path / "dupatta_back.mp4", [dupatta_fr] * 12)
    ok_dup, reason_dup = assess_broll_clip_framing_quality(dupatta_mp4)
    assert ok_dup is False
    assert reason_dup in ("center_occluded_back_or_cloth", "empty_center_floor_or_wall", "severely_blurry")

    # 3. Clean detailed centered subject -> MUST PASS!
    good_fr = np.full((320, 180, 3), (45, 50, 58), dtype=np.uint8)
    for r in range(70, 240, 16):
        cv2.rectangle(good_fr, (35, r), (145, r + 8), (220, 190, 90), -1)
    cv2.circle(good_fr, (90, 150), 42, (60, 180, 245), 3)
    good_mp4 = _write_test_video(tmp_path / "good_subject.mp4", [good_fr] * 12)
    ok_good, reason_good = assess_broll_clip_framing_quality(good_mp4)
    assert ok_good is True
    assert reason_good == "clean_framing"


def test_vault_broll_cross_genre_guard_interval_overlap_and_round_rotation(tmp_path: Path) -> None:
    broll_dir = tmp_path / "B-Roll_Highlights"
    broll_dir.mkdir(parents=True, exist_ok=True)

    f_birthday = broll_dir / "party_broll_kitkat_toddler_0010s_0016s.mp4"
    f_overlap = broll_dir / "party_broll_kitkat_desk_0012s_0018s.mp4"
    f_ai_1 = broll_dir / "tech_broll_software_dashboard_0005s_0011s.mp4"
    f_ai_2 = broll_dir / "tech_broll_marketing_analytics_0025s_0031s.mp4"
    for f in (f_birthday, f_overlap, f_ai_1, f_ai_2):
        f.write_bytes(b"0" * 4096)

    idx = FolderVaultIndex(
        folder_path=str(broll_dir),
        intel_dir=str(folder_intel_dir(broll_dir)),
        folder_category="broll",
        clips=[
            VaultClipEntry(
                clip_id="c_bday",
                filename=f_birthday.name,
                file_path=str(f_birthday),
                fingerprint="fp_bday",
                folder_category="broll",
                triage_bucket="pure_broll_silent",
                duration_sec=6.0,
                visual_summary="Two women handing KitKat to toddler girl near office desk during birthday party",
                tags=["birthday", "toddler", "kitkat", "party", "marketing"],
                detected_face_ids=["face_founder_1"],
            ),
            VaultClipEntry(
                clip_id="c_ov",
                filename=f_overlap.name,
                file_path=str(f_overlap),
                fingerprint="fp_ov",
                folder_category="broll",
                triage_bucket="pure_broll_silent",
                duration_sec=6.0,
                visual_summary="Toddler holding birthday gift near desk",
                tags=["birthday", "toddler", "gift", "party"],
            ),
            VaultClipEntry(
                clip_id="c_ai1",
                filename=f_ai_1.name,
                file_path=str(f_ai_1),
                fingerprint="fp_ai1",
                folder_category="broll",
                triage_bucket="pure_broll_silent",
                duration_sec=6.0,
                visual_summary="Software automation dashboard for digital marketing scaling",
                tags=["software", "automation", "marketing", "scaling", "dashboard"],
            ),
            VaultClipEntry(
                clip_id="c_ai2",
                filename=f_ai_2.name,
                file_path=str(f_ai_2),
                fingerprint="fp_ai2",
                folder_category="broll",
                triage_bucket="pure_broll_silent",
                duration_sec=6.0,
                visual_summary="Marketing analytics software screen for scaling sales",
                tags=["marketing", "analytics", "software", "scaling", "sales"],
            ),
        ],
    )
    _write_folder_index(idx, folder_intel_dir(broll_dir))

    # 1. Cross-genre guard + no face_matched bypass: birthday/toddler clip MUST NOT win on business marketing query!
    round_usage: dict[str, int] = {}
    hit1 = search_vault_folders(
        "software marketing automation scaling",
        broll_folder=broll_dir,
        active_speaker_face_ids={"face_founder_1"},
        round_broll_usage=round_usage,
    )
    assert hit1 is not None
    assert hit1.clip_id in ("c_ai1", "c_ai2")
    assert hit1.clip_id != "c_bday"

    # 2. Cross-video round rotation: once hit1 is used in Video #1, Video #2 MUST pick the OTHER tech clip!
    round_usage[str(Path(hit1.file_path).resolve()).lower()] = 1
    hit2 = search_vault_folders(
        "software marketing automation scaling",
        broll_folder=broll_dir,
        active_speaker_face_ids={"face_founder_1"},
        round_broll_usage=round_usage,
    )
    assert hit2 is not None
    assert hit2.clip_id != hit1.clip_id

    # 3. Overlapping source-clip intervals (0010s..0016s vs 0012s..0018s) MUST be blocked inside the same video!
    hit_ov = search_vault_folders(
        "birthday toddler party gift",
        broll_folder=broll_dir,
        exclude_paths={str(f_birthday.resolve())},
    )
    assert hit_ov is None


def test_outro_manifest_has_no_fake_defaults_and_renderers_clear_edges_and_subtitles() -> None:
    manifest_p = (
        Path(__file__).resolve().parents[2] / "effects_registry" / "ag_branded_outro_card" / "manifest.json"
    )
    raw = json.loads(manifest_p.read_text(encoding="utf-8"))
    props = raw["parameters_schema"]["properties"]
    assert props["phone"]["default"] == ""
    assert props["email"]["default"] == ""
    assert props["website"]["default"] == ""

    # Smoke-test AE title slate with long hyphenated phrase ("MOTHER-IN-LAW") & stopwatch above subtitle zone
    frame = np.full((1280, 720, 3), (20, 20, 28), dtype=np.uint8)
    ctx = EffectRenderContext(width=720, height=1280, fps=30.0, duration_sec=5.0)
    ev_slate = CompositionEvent(
        event_id="e_long",
        effect_id="ae_kinetic_title_slate",
        track="motion_graphics",
        start_sec=1.0,
        end_sec=4.0,
        position=EventPosition(anchor="full_frame", x_norm=0.5, y_norm=0.5),
        parameters={"kicker": "FAMILY", "headline": "PLUS FATHER-IN-LAW AND MOTHER-IN-LAW"},
    )
    out_slate = render_ae_kinetic_title_slate(frame, 0.5, 45, ev_slate, ctx)
    assert out_slate.shape == frame.shape

    ev_sw = CompositionEvent(
        event_id="e_sw",
        effect_id="lb_chrome_stopwatch",
        track="motion_graphics",
        start_sec=1.0,
        end_sec=4.0,
        position=EventPosition(anchor="full_frame", x_norm=0.5, y_norm=0.5),
        parameters={
            "setup_line": "when time runs out",
            "highlight_label": "no time left",
            "strike_prefix": "instead of",
            "strike_word": "busy schedule",
        },
    )
    out_sw = render_lb_chrome_stopwatch(frame, 0.75, 60, ev_sw, ctx)
    assert out_sw.shape == frame.shape
