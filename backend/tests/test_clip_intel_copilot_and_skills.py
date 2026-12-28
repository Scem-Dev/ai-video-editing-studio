"""Tests for Speech-Synced Subtitles, Per-Clip Intelligence, AI Stage Co-Pilots, Intensity/Style & 60-Day Skill TTL."""

from __future__ import annotations

import json
import subprocess
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image

from app.ai.mock_provider import MockAIProvider
from app.core.caption_curator import get_locked_subtitle_page_at
from app.core.render_primitives import EffectRenderContext
from app.core.storage import StorageManager
from app.schemas.composition import CompositionEvent, EventPosition
from app.schemas.script import ScriptSegment, TakeOption
from app.schemas.shorts import PlannedShortVideo, ShortsPlanDocument
from app.schemas.transcript import ClipTranscript, TranscriptDocument, TranslatedSegmentSpan, WordTimestamp
from app.services.ai_stage_copilot import apply_script_ai_prompt, apply_storyboard_ai_prompt
from app.services.clip_intelligence import (
    analyze_single_clip_intelligence,
    query_and_enrich_clip_intelligence,
)
from app.services.effect_registry import EffectRegistry, get_effect_registry
from app.services.skill_evolution import (
    prune_unused_skills_and_memories,
    record_learned_preference,
    synthesize_learned_graphic_skill,
)
from app.services.storyboard_agent import generate_storyboard


def _make_tiny_mp4(path: Path, duration_sec: float = 2.5) -> None:
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            f"testsrc=size=320x568:rate=15:duration={duration_sec}",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            str(path),
        ],
        check=True,
    )


def test_non_english_clause_locked_and_spoken_thanglish_subtitles_match_speech():
    tr = TranscriptDocument(
        project_id="proj_sub_sync",
        clips=[
            ClipTranscript(
                asset_id="a_roll",
                duration_sec=5.0,
                language="ta",
                english_translation="Today let us explore networking. Think about whom to ask.",
                translated_segments=[
                    TranslatedSegmentSpan(
                        start_sec=0.2,
                        end_sec=1.8,
                        text="இன்று நாம் நெட்வொர்க்கிங் பார்ப்போம்",
                        english_text="Today let us explore networking.",
                    ),
                    TranslatedSegmentSpan(
                        start_sec=2.6,
                        end_sec=4.3,
                        text="யாரை கேட்கணும் யோசியுங்கள்",
                        english_text="Think about whom to ask.",
                    ),
                ],
                words=[
                    WordTimestamp(id="w1", text="இன்று", start_sec=0.2, end_sec=0.6),
                    WordTimestamp(id="w2", text="நாம்", start_sec=0.62, end_sec=0.95),
                    WordTimestamp(id="w3", text="நெட்வொர்க்கிங்", start_sec=1.0, end_sec=1.45),
                    WordTimestamp(id="w4", text="பார்ப்போம்", start_sec=1.48, end_sec=1.8),
                    WordTimestamp(id="w5", text="யாரை", start_sec=2.6, end_sec=3.1),
                    WordTimestamp(id="w6", text="கேட்கணும்", start_sec=3.15, end_sec=3.7),
                    WordTimestamp(id="w7", text="யோசியுங்கள்", start_sec=3.75, end_sec=4.3),
                ],
            )
        ],
    )

    # 1. Clause-synced English mode: Clause 1 at 1.0s, empty during 2.2s pause, Clause 2 at 3.2s!
    en_c1 = get_locked_subtitle_page_at(tr, 1.0, subtitle_mode="english_clause")
    assert "networking." in [w["text"].lower() for w in en_c1]
    assert all("ask" not in w["text"].lower() for w in en_c1)

    en_gap = get_locked_subtitle_page_at(tr, 2.2, subtitle_mode="english_clause")
    assert en_gap == []

    en_c2 = get_locked_subtitle_page_at(tr, 3.2, subtitle_mode="english_clause")
    assert any("whom" in w["text"].lower() or "ask" in w["text"].lower() for w in en_c2)

    # 2. Spoken Thanglish phonetic mode: matches exact Tamil spoken words & highlights active word at 3.3s!
    ph_c2 = get_locked_subtitle_page_at(tr, 3.3, subtitle_mode="spoken_phonetic")
    joined_ph = " ".join(w["text"].lower() for w in ph_c2)
    assert "yaarai" in joined_ph
    active_words = [w["text"].lower() for w in ph_c2 if w["active"]]
    assert len(active_words) == 1
    assert "kaetkanum" in active_words[0]


def test_per_clip_intelligence_saves_txt_jsonl_and_self_updates_on_query(tmp_path: Path):
    mp4 = tmp_path / "cam_yuvaraj.mp4"
    _make_tiny_mp4(mp4, duration_sec=2.0)

    clip_tr = ClipTranscript(
        asset_id="asset_1",
        duration_sec=2.0,
        language="en",
        english_translation="Let us ask Yuvaraj about BNI referrals.",
        words=[
            WordTimestamp(id="w1", text="Ask", start_sec=0.1, end_sec=0.5),
            WordTimestamp(id="w2", text="Yuvaraj", start_sec=0.55, end_sec=1.1),
            WordTimestamp(id="w3", text="now", start_sec=1.15, end_sec=1.7),
        ],
    )
    intel_root = tmp_path / "storage" / "projects" / "proj_intel" / "clip_intel"
    doc = analyze_single_clip_intelligence(
        project_id="proj_intel",
        asset_id="asset_1",
        filename="cam_yuvaraj.mp4",
        video_path=mp4,
        clip_transcript=clip_tr,
        intel_root=intel_root,
        provider=MockAIProvider(),
    )
    assert doc.total_frames_sampled >= 4
    assert Path(doc.report_txt_path).is_file()
    assert Path(doc.telemetry_jsonl_path).is_file()
    assert "Eye-Line Track Center" in Path(doc.report_txt_path).read_text(encoding="utf-8")

    # Query & verify permanent self-updating fact is persisted into `clip_report.txt`!
    store = StorageManager(root=tmp_path / "storage")
    fake_asset = SimpleNamespace(
        id="asset_1",
        role="raw_video",
        filename="cam_yuvaraj.mp4",
        original_path=str(mp4),
        proxy_path=str(mp4),
        synced_path=None,
        duration_sec=2.0,
    )
    tr_doc = TranscriptDocument(project_id="proj_intel", clips=[clip_tr])
    q_res = query_and_enrich_clip_intelligence(
        project_id="proj_intel",
        query="when the speaker asks for Yuvaraj include that clip",
        assets=[fake_asset],
        transcript=tr_doc,
        storage=store,
        provider=MockAIProvider(),
    )
    assert len(q_res["matches"]) >= 1
    assert len(q_res["newly_learned_facts"]) >= 1
    assert "LEARNED EDITING FACTS" in Path(doc.report_txt_path).read_text(encoding="utf-8")


def test_script_ai_copilot_inserts_missing_networking_clip_cuts_tamil_repeat_and_caps_1_min(tmp_path: Path):
    mp4_a = tmp_path / "clip_a.mp4"
    mp4_b = tmp_path / "clip_b.mp4"
    _make_tiny_mp4(mp4_a, duration_sec=2.0)
    _make_tiny_mp4(mp4_b, duration_sec=2.0)

    tr = TranscriptDocument(
        project_id="proj_cop",
        clips=[
            ClipTranscript(
                asset_id="asset_a",
                duration_sec=70.0,
                language="ta",
                english_translation="Hook intro. Whom to ask whom to ask. Filler story.",
                words=[
                    WordTimestamp(id="w1", text="வணக்கம்", start_sec=0.5, end_sec=2.0),
                    WordTimestamp(id="w2", text="யாரை", start_sec=10.0, end_sec=10.6),
                    WordTimestamp(id="w3", text="கேட்கணும்", start_sec=10.65, end_sec=11.3),
                    WordTimestamp(id="w4", text="யாரை", start_sec=11.5, end_sec=12.1),
                    WordTimestamp(id="w5", text="கேட்கணும்", start_sec=12.15, end_sec=12.8),
                    WordTimestamp(id="w6", text="முடிவு", start_sec=50.0, end_sec=55.0),
                ],
            ),
            ClipTranscript(
                asset_id="asset_b",
                duration_sec=20.0,
                language="en",
                english_translation="Networking builds strong business referrals every week.",
                words=[
                    WordTimestamp(id="nb1", text="Networking", start_sec=1.0, end_sec=2.0),
                    WordTimestamp(id="nb2", text="builds", start_sec=2.1, end_sec=3.0),
                    WordTimestamp(id="nb3", text="referrals", start_sec=3.1, end_sec=8.0),
                ],
            ),
        ],
    )
    assets = [
        SimpleNamespace(
            id="asset_a",
            role="raw_video",
            filename="clip_a.mp4",
            original_path=str(mp4_a),
            proxy_path=str(mp4_a),
            duration_sec=70.0,
        ),
        SimpleNamespace(
            id="asset_b",
            role="raw_video",
            filename="clip_b.mp4",
            original_path=str(mp4_b),
            proxy_path=str(mp4_b),
            duration_sec=20.0,
        ),
    ]
    plan = ShortsPlanDocument(
        project_id="proj_cop",
        transcript_version=1,
        shorts=[
            PlannedShortVideo(
                short_id="short_01",
                title="Business Growth",
                hook_line="Welcome",
                estimated_duration_sec=66.0,
                segments=[
                    ScriptSegment(
                        segment_id="s1",
                        order=0,
                        take_group_id="g1",
                        selected_take_id="t1",
                        text="Opening + repeated Tamil line",
                        takes=[
                            TakeOption(
                                take_id="t1", asset_id="asset_a", start_sec=0.5, end_sec=25.0, rank=1, quality_score=0.9
                            )
                        ],
                    ),
                    ScriptSegment(
                        segment_id="s2_fluff",
                        order=1,
                        take_group_id="g2",
                        selected_take_id="t2",
                        text="Extra tangent",
                        takes=[
                            TakeOption(
                                take_id="t2",
                                asset_id="asset_a",
                                start_sec=26.0,
                                end_sec=49.0,
                                rank=1,
                                quality_score=0.7,
                            )
                        ],
                    ),
                    ScriptSegment(
                        segment_id="s3_end",
                        order=2,
                        take_group_id="g3",
                        selected_take_id="t3",
                        text="Closing",
                        takes=[
                            TakeOption(
                                take_id="t3",
                                asset_id="asset_a",
                                start_sec=50.0,
                                end_sec=68.0,
                                rank=1,
                                quality_score=0.9,
                            )
                        ],
                    ),
                ],
            )
        ],
    )

    store = StorageManager(root=tmp_path / "storage")
    res = apply_script_ai_prompt(
        project_id="proj_cop",
        prompt=(
            "there is a point where he talks about networking, add that in this first video, "
            "remove the space where the speaker repeats 'yaare kekanum yaare kekanum' in tamil one time is enough, "
            "and bring it under 1 min"
        ),
        transcript=tr,
        assets=assets,
        shorts_plan=plan,
        storage=store,
        provider=MockAIProvider(),
    )

    assert "w4" in res["excluded_word_ids"] and "w5" in res["excluded_word_ids"]
    assert "w2" not in res["excluded_word_ids"]
    updated_sh = res["updated_shorts_plan"].shorts[0]
    assert updated_sh.estimated_duration_sec <= 60.0
    included_assets = {
        tk.asset_id for sg in updated_sh.segments if sg.included for tk in sg.takes if tk.take_id == sg.selected_take_id
    }
    assert "asset_b" in included_assets


def test_editing_intensity_low_vs_high_and_storyboard_copilot(tmp_path: Path):
    mp4 = tmp_path / "aroll.mp4"
    _make_tiny_mp4(mp4, duration_sec=8.0)
    words = [
        WordTimestamp(id=f"w{i}", text=w, start_sec=i * 0.45, end_sec=i * 0.45 + 0.4)
        for i, w in enumerate(
            [
                "First",
                "big",
                "growth",
                "idea.",
                "Second",
                "300",
                "percent",
                "jump.",
                "Third",
                "smart",
                "team",
                "system.",
                "Fourth",
                "clear",
                "win",
                "today.",
            ]
        )
    ]
    st_tr = TranscriptDocument(
        project_id="proj_int",
        clips=[ClipTranscript(asset_id="a_roll", duration_sec=8.0, language="en", words=words)],
    )
    reg = get_effect_registry()

    sb_low = generate_storyboard(
        project_id="proj_int",
        master_cut_version=1,
        a_roll_path=mp4,
        stitched_transcript=st_tr,
        registry=reg,
        keyframes_dir=tmp_path / "kf_low",
        editing_intensity="low",
        visual_style_mode="simple_clean",
        provider=MockAIProvider(),
    )
    sb_high = generate_storyboard(
        project_id="proj_int",
        master_cut_version=1,
        a_roll_path=mp4,
        stitched_transcript=st_tr,
        registry=reg,
        keyframes_dir=tmp_path / "kf_high",
        editing_intensity="high",
        visual_style_mode="fancy_colorful",
        provider=MockAIProvider(),
    )
    low_fx = sum(len(b.planned_effects) for b in sb_low.beats)
    high_fx = sum(len(b.planned_effects) for b in sb_high.beats)
    assert high_fx >= low_fx
    assert len(sb_high.beats) >= len(sb_low.beats)


def test_self_evolving_skill_synthesis_from_reference_image_and_60_day_auto_cleanup(tmp_path: Path):
    # Create an isolated temporary effects_registry copy containing 1 dummy core plugin
    reg_dir = tmp_path / "effects_registry"
    core_dir = reg_dir / "core_dummy"
    core_dir.mkdir(parents=True)
    (core_dir / "manifest.json").write_text(
        json.dumps(
            {
                "id": "core_dummy",
                "version": "1.0.0",
                "name": "Core Dummy",
                "category": "ui_graphic",
                "engine": "ffmpeg_cv",
                "default_track": "motion_graphics",
                "ai_summary": "Protected built-in plugin.",
                "ai_usage_guidelines": "Never pruned.",
                "tags": ["core"],
                "visual_requirements": {},
                "recommended_sfx": [],
                "constraints": {"min_duration_sec": 0.5, "max_duration_sec": 10.0, "mutually_exclusive_categories": []},
                "parameters_schema": {"type": "object", "properties": {}},
                "preview_metadata": {"accent_color": "#ffffff", "icon": "box"},
            }
        ),
        encoding="utf-8",
    )
    temp_reg = EffectRegistry(registry_dir=reg_dir)
    storage_root = tmp_path / "storage"

    # Create a vibrant yellow/magenta reference image
    ref_png = tmp_path / "references" / "ref_style.png"
    ref_png.parent.mkdir(parents=True)
    arr = np.zeros((80, 80, 3), dtype=np.uint8)
    arr[:, :] = (20, 24, 34)
    arr[20:60, 20:60] = (250, 210, 20)
    Image.fromarray(arr, mode="RGB").save(ref_png)

    skill_stale = synthesize_learned_graphic_skill(
        prompt="Glowing cyber HUD frame like my reference image",
        reference_paths=[ref_png],
        registry=temp_reg,
        storage_root=storage_root,
        provider=MockAIProvider(),
    )
    skill_active = synthesize_learned_graphic_skill(
        prompt="Frosted glass editorial quote card",
        registry=temp_reg,
        storage_root=storage_root,
        provider=MockAIProvider(),
    )
    record_learned_preference("Never repeat Tamil phrases twice", stage="script", storage_root=storage_root)

    # Verify newly synthesized skill is live in EffectRegistry & renders RGBA pixels cleanly!
    eid_stale = skill_stale["effect_id"]
    eid_active = skill_active["effect_id"]
    assert temp_reg.get(eid_stale) is not None
    mod = temp_reg.load_python_renderer(eid_stale)
    canvas = Image.new("RGBA", (540, 960), (0, 0, 0, 0))
    ctx = EffectRenderContext(width=540, height=960, fps=30.0, duration_sec=4.0)
    ev = CompositionEvent(
        event_id="e1",
        effect_id=eid_stale,
        track="motion_graphics",
        start_sec=0.0,
        end_sec=2.0,
        position=EventPosition(anchor="top_band", x_norm=0.5, y_norm=0.2),
        parameters={"headline": "AI LEARNED CARD"},
    )
    mod.draw_overlay_rgba(canvas, 0.5, 15, ev, ctx)
    assert np.array(canvas)[:, :, 3].max() > 0

    # Backdate `skill_stale` to 65 days ago (> 60 days = 2 months) while keeping `skill_active` recent (3 days ago)
    ledger_path = storage_root / "learned_skills" / "usage_ledger.json"
    ledger = json.loads(ledger_path.read_text(encoding="utf-8"))
    now = datetime.now(UTC)
    ledger["skills"][eid_stale]["last_used_at"] = (now - timedelta(days=65)).isoformat()
    ledger["skills"][eid_active]["last_used_at"] = (now - timedelta(days=3)).isoformat()
    ledger_path.write_text(json.dumps(ledger), encoding="utf-8")

    prune_res = prune_unused_skills_and_memories(
        max_idle_days=60.0,
        storage_root=storage_root,
        registry=temp_reg,
        now_override=now,
    )
    assert eid_stale in prune_res["removed_skills"]
    assert not (reg_dir / eid_stale).exists()
    assert (reg_dir / eid_active).is_dir()
    assert (reg_dir / "core_dummy").is_dir()
    assert temp_reg.get(eid_stale) is None
    assert temp_reg.get(eid_active) is not None

    # Also verify Storyboard AI Co-Pilot applies a reference-synthesized skill cleanly
    sb_base = generate_storyboard(
        project_id="proj_sb_cop",
        master_cut_version=1,
        a_roll_path=ref_png,  # fallback safe even without video frames
        stitched_transcript=TranscriptDocument(
            project_id="proj_sb_cop",
            clips=[
                ClipTranscript(
                    asset_id="a_roll",
                    duration_sec=3.0,
                    words=[WordTimestamp(id="w1", text="Growth", start_sec=0.1, end_sec=2.5)],
                )
            ],
        ),
        registry=temp_reg,
        provider=MockAIProvider(),
    )
    cop_sb = apply_storyboard_ai_prompt(
        project_id="proj_sb_cop",
        prompt="Use a neon badge card style on beat 1",
        storyboard=sb_base,
        stitched_transcript=None,
        visual_analysis=None,
        registry=temp_reg,
        create_reusable_skill=True,
        provider=MockAIProvider(),
    )
    assert cop_sb["created_skill"] is not None
    assert any(pe.effect_id.startswith("learned_") for pe in cop_sb["storyboard"].beats[0].planned_effects)


def test_section_a_auto_clip_intel_in_planners_and_short_proxy_guard(tmp_path: Path):
    from app.core.ffmpeg_utils import probe_media
    from app.services.clip_intelligence import load_compact_clip_intel_for_prompt
    from app.services.script_director import generate_script_proposal
    from app.services.shorts_planner import generate_shorts_plan

    # Make a 1080x1920 synthetic Full-HD master MP4 and verify `ensure_short_ai_proxy` builds <=720p proxy!
    hd_mp4 = tmp_path / "hd_master.mp4"
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            "testsrc=size=1080x1920:rate=15:duration=1.5",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            str(hd_mp4),
        ],
        check=True,
    )
    store = StorageManager(root=tmp_path / "storage")
    ai_proxy = store.ensure_short_ai_proxy("proj_sec_a", None, hd_mp4, "a_roll_v1")
    assert ai_proxy.is_file()
    p_info = probe_media(ai_proxy)
    assert min(p_info.width or 0, p_info.height or 0) <= 720

    fake_asset = SimpleNamespace(
        id="asset_1",
        role="raw_video",
        filename="hd_master.mp4",
        original_path=str(hd_mp4),
        proxy_path=None,
        synced_path=None,
        duration_sec=1.5,
    )
    tr = TranscriptDocument(
        project_id="proj_sec_a",
        clips=[
            ClipTranscript(
                asset_id="asset_1",
                duration_sec=1.5,
                words=[
                    WordTimestamp(id="w1", text="Welcome", start_sec=0.1, end_sec=0.6),
                    WordTimestamp(id="w2", text="everyone", start_sec=0.7, end_sec=1.3),
                ],
            )
        ],
    )
    compact_intel = load_compact_clip_intel_for_prompt(
        project_id="proj_sec_a",
        assets=[fake_asset],
        transcript=tr,
        storage=store,
        provider=MockAIProvider(),
    )
    assert len(compact_intel) == 1
    assert compact_intel[0]["asset_id"] == "asset_1"

    prop = generate_script_proposal(
        tr,
        transcript_version=1,
        clip_visual_intel=compact_intel,
        provider=MockAIProvider(),
    )
    assert len(prop.segments) >= 1

    s_plan = generate_shorts_plan(
        tr,
        transcript_version=1,
        clip_visual_intel=compact_intel,
        provider=MockAIProvider(),
    )
    assert len(s_plan.shorts) >= 1
