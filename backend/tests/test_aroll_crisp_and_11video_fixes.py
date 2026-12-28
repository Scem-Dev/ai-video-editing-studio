"""Regression tests for crisp A-roll cleaning with visual show-and-tell guard & 11-video audit fixes."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from app.schemas.composition import CompositionEvent, EventPosition
from app.schemas.script import ApprovedScriptDocument, ScriptSegment, TakeOption
from app.schemas.transcript import ClipTranscript, TranscriptDocument, WordTimestamp
from app.schemas.visual_analysis import FrameVisualTelemetry, VisualAnalysisDocument
from app.services.aroll_crisp_cleaner import (
    detect_disfluent_word_ids_deterministic,
    detect_show_and_tell_windows_from_visual_analysis,
    detect_visual_protected_intervals,
    is_crisp_filler_token,
)
from app.services.edl_stitcher import build_master_cut_edl
from app.services.effect_registry import get_effect_registry
from app.services.folder_vault import (
    FolderVaultIndex,
    VaultClipEntry,
    _write_folder_index,
    folder_intel_dir,
    search_vault_folders,
)
from app.services.skill_diversity_engine import (
    build_params_for_diverse_skill,
    classify_video_genre,
    filter_and_upgrade_events_for_genre_and_coherence,
)


def _mk_words(pairs: list[tuple[str, float, float]]) -> list[WordTimestamp]:
    return [
        WordTimestamp(id=f"w{i + 1:03d}", text=txt, start_sec=s, end_sec=e, confidence=0.96)
        for i, (txt, s, e) in enumerate(pairs)
    ]


def test_crisp_filler_detector_catches_multilingual_thinking_words_safely() -> None:
    for tok in ("ahh", "ammm", "umm", "uhh", "ஆ", "வந்துட்டு", "ஹ்ம்", "அம்ம்", "उम्म", "vandhuttu"):
        assert is_crisp_filler_token(tok) is True
    # Must NOT drop valid English "I am going"
    assert is_crisp_filler_token("am", prev_text="I", next_text="going") is False
    assert is_crisp_filler_token("video") is False


def test_deterministic_disfluency_catches_fillers_stutters_corrections_and_repeats() -> None:
    words = _mk_words(
        [
            ("It", 0.0, 0.2),
            ("gave", 0.22, 0.45),
            ("ammm", 0.48, 0.85),  # filler -> DROP
            ("36...", 0.90, 1.35),  # number self-correction -> DROP
            ("34", 1.50, 1.80),
            ("variations", 1.82, 2.35),
            ("within", 2.50, 2.75),
            ("a", 2.76, 2.85),
            ("second", 2.86, 3.20),
            ("that", 3.22, 3.40),
            ("is", 3.42, 3.55),
            ("within", 3.60, 3.85),
            ("a", 3.86, 3.95),
            ("minute", 3.96, 4.35),
            ("the", 4.50, 4.65),  # stutter -> DROP
            ("the", 4.70, 4.88),
            ("cost", 4.90, 5.20),
            ("I", 5.40, 5.52),
            ("took", 5.54, 5.74),
            ("many", 5.76, 6.00),
            ("videos", 6.02, 6.35),
            ("I", 6.50, 6.62),
            ("took", 6.64, 6.84),
            ("many", 6.86, 7.10),
            ("videos", 7.12, 7.45),
            ("yesterday", 7.48, 7.95),
        ]
    )
    dropped = detect_disfluent_word_ids_deterministic(words)
    assert "w003" in dropped  # ammm
    assert "w004" in dropped  # 36...
    assert "w005" not in dropped  # 34 kept!
    assert "w007" in dropped and "w009" in dropped and "w010" in dropped  # within a second that is
    assert "w012" not in dropped and "w014" not in dropped  # within a minute kept!
    assert "w015" in dropped and "w016" not in dropped  # first 'the' dropped, second kept!
    assert "w018" in dropped and "w021" in dropped  # first repeated phrase dropped
    assert "w022" not in dropped and "w026" not in dropped  # complete second delivery kept!


def test_visual_action_guard_protects_fillers_during_showing_or_background_motion(tmp_path: Path) -> None:
    vid = tmp_path / "show_and_tell.mp4"
    fps = 10.0
    w, h = 320, 480
    vw = cv2.VideoWriter(str(vid), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    # 0.0s - 3.0s: completely static talking-head background (safe to cut filler!)
    static_frame = np.full((h, w, 3), (45, 50, 55), dtype=np.uint8)
    for _ in range(30):
        vw.write(static_frame)
    # 3.0s - 6.0s: strong showing/background action (bright sliding object / screen demo moving across frame!)
    for i in range(30):
        fr = np.full((h, w, 3), (45, 50, 55), dtype=np.uint8)
        x_pos = int((i * 18) % (w - 90))
        cv2.rectangle(fr, (x_pos, 80), (x_pos + 90, 360), (240, 235, 220), -1)
        vw.write(fr)
    vw.release()

    prot = detect_visual_protected_intervals(vid, [(1.0, 1.5), (4.0, 4.6)])
    prot_starts = [round(a, 1) for a, _, _ in prot]
    assert 1.0 not in prot_starts  # static face moment -> NOT protected (cut cleanly!)
    assert 4.0 in prot_starts  # showing/background motion -> PROTECTED!

    # End-to-end EDL check: filler at 1.0-1.5s IS snipped out; filler at 4.0-4.6s IS KEPT!
    words = _mk_words(
        [
            ("Hello", 0.2, 0.9),
            ("ammm", 1.0, 1.5),  # static -> MUST BE REMOVED!
            ("today", 1.6, 2.5),
            ("look", 3.1, 3.8),
            ("ahh", 4.0, 4.6),  # showing motion -> MUST BE KEPT!
            ("screen", 4.7, 5.6),
        ]
    )
    tr = TranscriptDocument(
        project_id="p_crisp",
        clips=[ClipTranscript(asset_id="a1", duration_sec=6.0, language="en", words=words, silences=[])],
    )
    approved = ApprovedScriptDocument(
        project_id="p_crisp",
        transcript_version=1,
        remove_filler_words=True,
        remove_pauses_over_sec=0.40,
        segments=[
            ScriptSegment(
                segment_id="seg1",
                order=0,
                take_group_id="tg1",
                selected_take_id="t1",
                text="Hello ammm today look ahh screen",
                takes=[TakeOption(take_id="t1", asset_id="a1", start_sec=0.2, end_sec=5.6, rank=1, quality_score=0.9)],
            )
        ],
    )
    edl = build_master_cut_edl(
        approved,
        approved_script_version=1,
        asset_durations={"a1": 6.0},
        transcript=tr,
        asset_paths={"a1": vid},
    )
    # Static filler [1.0, 1.5] must have split the EDL around it, while [4.0, 4.6] stays covered!
    assert len(edl.clips) >= 2
    covers_static_filler = any(c.source_in_sec <= 1.25 <= c.source_out_sec for c in edl.clips)
    covers_action_filler = any(c.source_in_sec <= 4.30 <= c.source_out_sec for c in edl.clips)
    assert covers_static_filler is False
    assert covers_action_filler is True


def test_11video_fixes_boilerplate_double_face_demo_windows_and_toy_car_broll(tmp_path: Path) -> None:
    reg = get_effect_registry()
    biz = classify_video_genre("Gemini API cost software editing workflow", video_title="API Cost")

    # 1. `build_params_for_diverse_skill` must populate all text slots with ZERO leaked defaults!
    p_violet = build_params_for_diverse_skill(
        "am_violet_stage",
        reg,
        headline="GEMINI API COST",
        kicker="TRANSPARENCY",
        subtitle="FORTY THREE RUPEES",
        items=[],
        split_50_50=True,
    )
    assert "IT WAS|ALL DONE|INSIDE" not in str(p_violet)
    assert p_violet.get("stage_word") != "STUDIO"

    p_news = build_params_for_diverse_skill(
        "ge_caption_news",
        reg,
        headline="GEMINI API COST",
        kicker="COST CHECK",
        subtitle="REAL DATA",
        items=[],
        split_50_50=True,
    )
    assert "SOURCE: VERIFIED DATA" not in str(p_news)
    assert "EVERYTHING" not in str(p_news)

    # 2. Show-and-tell laptop demo windows detected from face-absent span
    va = VisualAnalysisDocument(
        project_id="p_demo",
        a_roll_version=1,
        sample_fps=2.0,
        width=720,
        height=1280,
        duration_sec=20.0,
        frames=[
            FrameVisualTelemetry(
                timestamp_sec=float(t),
                face_box_norm=None if 10 <= t <= 14 else [0.3, 0.25, 0.4, 0.25],
            )
            for t in range(20)
        ],
    )
    demo_wins = detect_show_and_tell_windows_from_visual_analysis(va)
    assert len(demo_wins) == 1
    assert demo_wins[0][0] <= 10.0 and demo_wins[0][1] >= 14.0

    # 3. Filter drops boilerplate leaks, unspoken 85%, frame-1 ge_clean_os, demo-overlapping split,
    #    strips split_50_50 from top_card B-roll (preventing double face!), and keeps clean mid-video card!
    pos_full = EventPosition(anchor="full_frame", x_norm=0.5, y_norm=0.5)
    pos_top = EventPosition(anchor="top_band", x_norm=0.5, y_norm=0.16)
    evs = [
        CompositionEvent(
            event_id="e_boiler",
            effect_id="ge_clean_os",
            track="motion_graphics",
            start_sec=4.0,
            end_sec=6.0,
            position=pos_full,
            parameters={"message": "one simple shift"},
        ),
        CompositionEvent(
            event_id="e_fake_85",
            effect_id="colorful_meter_bar",
            track="motion_graphics",
            start_sec=6.0,
            end_sec=8.0,
            position=pos_top,
            parameters={"label": "BASIC EDITING", "percentage": 85},
        ),
        CompositionEvent(
            event_id="e_frame1_ge",
            effect_id="ge_clean_os",
            track="motion_graphics",
            start_sec=0.4,
            end_sec=2.0,
            position=pos_full,
            parameters={"message": "REAL WORKFLOW"},
        ),
        CompositionEvent(
            event_id="e_demo_blocked",
            effect_id="ae_kinetic_title_slate",
            track="motion_graphics",
            start_sec=11.0,
            end_sec=13.5,
            position=pos_full,
            parameters={"headline": "LAPTOP SCREEN DEMO", "split_50_50": True},
        ),
        CompositionEvent(
            event_id="e_car_flow_leak",
            effect_id="ae_signal_flow_diagram",
            track="motion_graphics",
            start_sec=15.0,
            end_sec=17.0,
            position=pos_top,
            parameters={"headline": "AUDIO SCRIPT", "nodes": ["VOICE MIC", "AI ENGINE", "CAR SYSTEM", "ACTION ON"]},
        ),
        CompositionEvent(
            event_id="e_pip_broll",
            effect_id="b_roll_overlay",
            track="b_roll",
            start_sec=16.0,
            end_sec=18.5,
            position=pos_top,
            parameters={"layout": "top_card", "split_50_50": True, "search_keywords": "editing timeline"},
        ),
    ]
    kept = filter_and_upgrade_events_for_genre_and_coherence(
        evs,
        biz,
        spoken_window_fn=lambda _a, _b: "this software edits videos cleanly without delays",
        protected_demo_windows=demo_wins,
    )
    assert [e.event_id for e in kept] == ["e_pip_broll"]
    assert "split_50_50" not in kept[0].parameters

    # 4. Toy-car toddler B-roll MUST NOT match a real vehicle/brand advertisement query!
    broll_dir = tmp_path / "broll_toy"
    broll_dir.mkdir(parents=True, exist_ok=True)
    f_toy = broll_dir / "toddler_toy_car_balloons_0001s_0005s.mp4"
    f_toy.write_bytes(b"0" * 4096)
    idx = FolderVaultIndex(
        folder_path=str(broll_dir),
        intel_dir=str(folder_intel_dir(broll_dir)),
        folder_category="broll",
        clips=[
            VaultClipEntry(
                clip_id="c_toy",
                filename=f_toy.name,
                file_path=str(f_toy),
                fingerprint="fp_toy",
                folder_category="broll",
                triage_bucket="pure_broll_silent",
                duration_sec=4.0,
                visual_summary="Toddler girl sitting in black toy kiddie car with birthday balloons",
                tags=["toddler", "toy", "car", "balloons", "birthday"],
            )
        ],
    )
    _write_folder_index(idx, folder_intel_dir(broll_dir))
    hit = search_vault_folders("vehicle model car advertisement brand", broll_folder=broll_dir)
    assert hit is None


def test_autopilot_broll_fallback_guards_block_substring_and_cross_genre_leaks(tmp_path: Path) -> None:
    from app.services.broll_engine import (
        _match_user_broll_pool,
        compute_broll_reuse_score,
        search_local_stock,
    )

    # 1. Substring false positive ("ai" inside "chair", "video" stopword) MUST NEVER match in user_b_roll!
    f_chair = tmp_path / "birthday_chair_party_video.mp4"
    f_chair.write_bytes(b"0" * 4096)
    f_tech1 = tmp_path / "software_analytics_dashboard.mp4"
    f_tech1.write_bytes(b"0" * 4096)
    f_tech2 = tmp_path / "software_analytics_laptop.mp4"
    f_tech2.write_bytes(b"0" * 4096)

    pool = [
        {"role": "user_b_roll", "file_path": str(f_chair), "filename": f_chair.name, "description": "chair birthday"},
        {"role": "user_b_roll", "file_path": str(f_tech1), "filename": f_tech1.name, "description": "software data"},
        {"role": "user_b_roll", "file_path": str(f_tech2), "filename": f_tech2.name, "description": "software data"},
    ]
    # Must NOT match chair/birthday on "ai video editing"!
    assert _match_user_broll_pool("ai video editing", pool, width=720, height=1280) is None
    assert search_local_stock("ai video editing", stock_dir=tmp_path) == []

    # Valid 2-token match works AND rotates across `round_broll_usage`!
    usage: dict[str, int] = {}
    hit1 = _match_user_broll_pool(
        "software analytics dashboard", pool, width=720, height=1280, round_broll_usage=usage
    )
    assert hit1 is not None and hit1.path == f_tech1
    usage[str(hit1.path.resolve()).lower()] = 2
    hit2 = _match_user_broll_pool(
        "software analytics dashboard", pool, width=720, height=1280, round_broll_usage=usage
    )
    assert hit2 is not None and hit2.path == f_tech2

    # 2. Cross-genre AI image/video library reuse guard blocks birthday vs vehicle/business!
    sc, shared, reason = compute_broll_reuse_score(
        "electric car showroom vehicle advertisement",
        "toddler birthday party cake celebration car toy",
    )
    assert sc == 0.0 and shared == 0 and reason == "cross_genre_blocked"
