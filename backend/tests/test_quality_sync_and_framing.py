"""Regression tests for drift-free chunked STT, real-silence A-roll cuts, strict B-roll match, and auto-reframe."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from app.schemas.script import ApprovedScriptDocument, ScriptSegment, TakeOption
from app.schemas.transcript import ClipTranscript, SilenceSpan, TranscriptDocument, WordTimestamp
from app.schemas.visual_analysis import FrameVisualTelemetry, VisualAnalysisDocument
from app.services.edl_stitcher import build_master_cut_edl
from app.services.folder_vault import (
    FolderVaultIndex,
    VaultClipEntry,
    _write_folder_index,
    folder_intel_dir,
    search_vault_folders,
)
from app.services.render_engine import _apply_eye_track_punchin
from app.services.shorts_planner import _extend_final_segment_to_sentence_end
from app.services.transcription import _plan_silence_chunks


def test_long_audio_chunks_split_cleanly_at_real_silences() -> None:
    silences = [
        SilenceSpan(start_sec=44.2, end_sec=45.6, duration_sec=1.4),
        SilenceSpan(start_sec=91.0, end_sec=92.4, duration_sec=1.4),
        SilenceSpan(start_sec=137.5, end_sec=139.0, duration_sec=1.5),
    ]
    chunks = _plan_silence_chunks(180.0, silences, target_chunk_sec=45.0, max_chunk_sec=55.0)
    assert len(chunks) == 4
    # Every chunk <= 55s and splits snapped cleanly onto silence midpoints!
    assert abs(chunks[0][1] - 44.9) < 0.05
    assert abs(chunks[1][1] - 91.7) < 0.05
    assert abs(chunks[2][1] - 138.25) < 0.05
    assert chunks[-1][1] == 180.0
    assert all((e - s) <= 55.5 for s, e in chunks)


def test_edl_stitcher_does_not_microchop_without_real_ffmpeg_silence() -> None:
    """Ensure AI-guessed 0.7s word gaps do NOT create choppy 0.5s micro-cuts when real FFmpeg silence isn't there."""
    words = [
        WordTimestamp(id="w1", text="Phones", start_sec=1.0, end_sec=1.4),
        WordTimestamp(id="w2", text="laptops", start_sec=2.1, end_sec=2.5),  # 0.7s gap, NO real silence!
        WordTimestamp(id="w3", text="and", start_sec=3.2, end_sec=3.5),  # 0.7s gap, NO real silence!
        WordTimestamp(id="w4", text="TV.", start_sec=3.55, end_sec=4.0),
    ]
    clip = ClipTranscript(asset_id="a1", duration_sec=10.0, language="en", words=words, silences=[])
    tr = TranscriptDocument(project_id="p1", clips=[clip])
    approved = ApprovedScriptDocument(
        project_id="p1",
        transcript_version=1,
        cut_padding_ms=100,
        remove_pauses_over_sec=0.55,
        remove_filler_words=True,
        segments=[
            ScriptSegment(
                segment_id="seg1",
                order=0,
                take_group_id="tg1",
                text="Phones laptops and TV.",
                takes=[
                    TakeOption(
                        take_id="t1",
                        asset_id="a1",
                        start_sec=1.0,
                        end_sec=4.0,
                        text="Phones laptops and TV.",
                        rank=1,
                        quality_score=0.95,
                    )
                ],
                selected_take_id="t1",
                included=True,
            )
        ],
    )
    edl = build_master_cut_edl(approved, 1, {"a1": 10.0}, transcript=tr)
    # Without real silence, must stay 1 clean uninterrupted clip (NOT 3 choppy 0.5s micro-cuts!)
    assert len(edl.clips) == 1


def test_vault_search_rejects_zero_relevance_conference_hall_for_highway_query(tmp_path: Path) -> None:
    broll = tmp_path / "broll"
    broll.mkdir()
    hall_clip = broll / "bni_chairs.mp4"
    hall_clip.write_bytes(b"fake_mp4")
    intel = folder_intel_dir(broll)
    _write_folder_index(
        FolderVaultIndex(
            folder_path=str(broll),
            folder_category="broll",
            intel_dir=str(intel),
            total_clips=1,
            clips=[
                VaultClipEntry(
                    clip_id="bro_hall",
                    fingerprint="fp1",
                    filename=hall_clip.name,
                    file_path=str(hall_clip),
                    folder_category="broll",
                    usable_as_broll=True,
                    visual_summary="Empty plastic chairs inside conference hall with banner",
                    tags=["conference", "hall", "chairs"],
                )
            ],
        ),
        intel,
    )
    # Must return None (NOT force unrelated conference hall chairs into a night highway driving story!)
    hit = search_vault_folders("night highway driving oncoming car lights", broll_folder=broll)
    assert hit is None


def test_shorts_planner_extends_mid_sentence_ending_to_punctuation() -> None:
    words = [
        WordTimestamp(id="w1", text="So,", start_sec=18.7, end_sec=18.9),
        WordTimestamp(id="w2", text="this", start_sec=18.9, end_sec=19.05),
        WordTimestamp(id="w3", text="glare", start_sec=19.05, end_sec=19.2),
        WordTimestamp(id="w4", text="is", start_sec=19.22, end_sec=19.4),
        WordTimestamp(id="w5", text="completely", start_sec=19.4, end_sec=19.8),
        WordTimestamp(id="w6", text="solved.", start_sec=19.8, end_sec=20.3),
    ]
    clip = ClipTranscript(asset_id="a1", duration_sec=25.0, language="en", words=words, silences=[])
    seg = ScriptSegment(
        segment_id="s1",
        order=0,
        take_group_id="tg1",
        text="So, this glare",
        takes=[
            TakeOption(
                take_id="t1",
                asset_id="a1",
                start_sec=18.7,
                end_sec=19.2,
                text="So, this glare",
                rank=1,
                quality_score=0.95,
            )
        ],
        selected_take_id="t1",
        included=True,
    )
    extended = _extend_final_segment_to_sentence_end([seg], {"a1": clip})
    assert extended[0].takes[0].end_sec >= 20.3
    assert extended[0].text.endswith("solved.")


def test_distant_wide_hall_speaker_triggers_smooth_auto_reframe() -> None:
    # Create a distinctive checkerboard frame so zoomed crop differs clearly from unzoomed
    frame = np.zeros((320, 180, 3), dtype=np.uint8)
    frame[100:180, 20:60] = (0, 255, 0)  # Green marker on distant left speaker
    va = VisualAnalysisDocument(
        project_id="p1",
        a_roll_version=1,
        sample_fps=2.0,
        width=180,
        height=320,
        duration_sec=5.0,
        frames=[
            FrameVisualTelemetry(
                timestamp_sec=float(i),
                face_box_norm=[0.18, 0.35, 0.10, 0.12],  # Tiny distant face (<0.16 width)
                eye_line_y_norm=0.39,
            )
            for i in range(6)
        ],
    )
    out = _apply_eye_track_punchin(frame, 1.0, va, has_active_broll=False)
    assert out.shape == frame.shape
    # Because of 1.42x auto-reframe centered near x=0.23, green speaker region becomes visibly larger!
    assert int((out[:, :, 1] > 200).sum()) > int((frame[:, :, 1] > 200).sum()) * 1.4


def test_paid_ai_broll_defaults_non_lite_and_triggers_when_vault_misses(monkeypatch, tmp_path: Path) -> None:
    from app.config import Settings
    from app.services import broll_engine

    s = Settings()
    assert s.allow_paid_ai_broll is True
    assert "-lite" not in s.gemini_model_image.lower()

    called: dict[str, str] = {}
    fake_mp4 = tmp_path / "ai_broll.mp4"
    fake_mp4.write_bytes(b"mp4")

    def _fake_gen(prompt: str, **kwargs):
        called["prompt"] = prompt
        return broll_engine.BRollAsset(
            source="ai_generated",
            title="AI B-Roll",
            path=fake_mp4,
            duration_sec=2.8,
            width=1080,
            height=1920,
            orientation="portrait",
        )

    monkeypatch.setattr(broll_engine, "generate_ai_broll_clip", _fake_gen)
    hit = broll_engine.resolve_broll_clip(
        "glowing blue light smartphone eye strain",
        ai_prompt="Close-up of smartphone screen glow at night",
        working_folder=tmp_path,
        broll_folder=tmp_path,
        cache_dir=tmp_path,
        width=1080,
        height=1920,
        allow_ai_generation=True,
        allow_procedural_fallback=False,
    )
    assert hit is not None
    assert hit.source == "ai_generated"
    assert "smartphone" in called["prompt"].lower()


def test_caption_curator_splits_sentences_and_fixes_mid_sentence_caps() -> None:
    from app.core.caption_curator import build_english_subtitle_pages
    from app.schemas.transcript import TranslatedSegmentSpan

    tr = TranscriptDocument(
        project_id="p_cap",
        clips=[
            ClipTranscript(
                asset_id="a_roll",
                duration_sec=12.0,
                language="ta",
                translated_segments=[
                    TranslatedSegmentSpan(start_sec=0.0, end_sec=1.2, text="t1", english_text="Hours."),
                    TranslatedSegmentSpan(start_sec=1.25, end_sec=2.5, text="t2", english_text="Go home and"),
                    TranslatedSegmentSpan(start_sec=3.0, end_sec=4.2, text="t3", english_text="Our eyes directly"),
                    TranslatedSegmentSpan(start_sec=4.25, end_sec=5.5, text="t4", english_text="Get damaged."),
                ],
                words=[],
            )
        ],
    )
    pages = build_english_subtitle_pages(tr, min_words=3, max_words=7)
    page_texts = [" ".join(w["text"] for w in pg["words"]) for pg in pages]
    # Must NEVER glue "Hours." onto "Go home and"!
    assert not any("Hours. Go home" in t for t in page_texts)
    # Must lowercase mid-sentence continuation "Get" -> "get"!
    assert any("get damaged." in t for t in page_texts)


def test_primary_speaker_face_ignores_foreground_audience_heads() -> None:
    from app.services.visual_analysis import _pick_primary_speaker_face

    # Two faces: small standing presenter at upper-middle (y=0.35), huge foreground audience head at bottom (y=0.82)
    faces = [
        (480, 620, 90, 90),  # standing presenter: cy=0.346
        (150, 1480, 220, 220),  # foreground audience head: cy=0.828
    ]
    picked = _pick_primary_speaker_face(faces, 1080, 1920)
    assert picked == (480, 620, 90, 90)


def test_edl_pacing_speed_scales_duration_and_remapped_words() -> None:
    from app.services.edl_stitcher import remap_transcript_to_edl

    words = [
        WordTimestamp(id="w1", text="Hello", start_sec=0.0, end_sec=1.0),
        WordTimestamp(id="w2", text="world.", start_sec=1.0, end_sec=2.0),
    ]
    clip = ClipTranscript(asset_id="a1", duration_sec=5.0, language="en", words=words, silences=[])
    tr = TranscriptDocument(project_id="p_spd", clips=[clip])
    approved = ApprovedScriptDocument(
        project_id="p_spd",
        transcript_version=1,
        cut_padding_ms=0,
        remove_pauses_over_sec=None,
        remove_filler_words=False,
        pacing_speed=1.10,
        segments=[
            ScriptSegment(
                segment_id="seg1",
                order=0,
                take_group_id="tg1",
                text="Hello world.",
                takes=[
                    TakeOption(take_id="t1", asset_id="a1", start_sec=0.0, end_sec=2.2, rank=1, quality_score=0.95)
                ],
                selected_take_id="t1",
                included=True,
            )
        ],
    )
    edl = build_master_cut_edl(approved, 1, {"a1": 5.0}, transcript=tr)
    assert abs(edl.total_duration_sec - 2.0) < 0.02
    remapped = remap_transcript_to_edl(tr, edl)
    assert remapped.clips[0].words[-1].end_sec <= 2.0


def test_vault_blocks_cross_project_car_and_other_speaker_broll_leaks(tmp_path: Path) -> None:
    broll = tmp_path / "broll"
    broll.mkdir()
    car_clip = broll / "vinfast_suv_price.mp4"
    other_speaker = broll / "bni_other_speaker_mic.mp4"
    car_clip.write_bytes(b"mp4")
    other_speaker.write_bytes(b"mp4")
    intel = folder_intel_dir(broll)
    _write_folder_index(
        FolderVaultIndex(
            folder_path=str(broll),
            folder_category="broll",
            intel_dir=str(intel),
            total_clips=2,
            clips=[
                VaultClipEntry(
                    clip_id="bro_car",
                    fingerprint="fp_car",
                    filename=car_clip.name,
                    file_path=str(car_clip),
                    folder_category="broll",
                    usable_as_broll=True,
                    visual_summary="Black VinFast electric SUV parked outside showroom business price",
                    tags=["car", "suv", "vinfast", "price", "business"],
                ),
                VaultClipEntry(
                    clip_id="bro_spk",
                    fingerprint="fp_spk",
                    filename=other_speaker.name,
                    file_path=str(other_speaker),
                    folder_category="broll",
                    usable_as_broll=True,
                    visual_summary="Man in navy suit holding a mic speaking about real estate water filters",
                    tags=["water", "filter", "real", "estate", "microphone"],
                ),
            ],
        ),
        intel,
    )
    # Neither the VinFast car NOR another speaker holding a mic may hijack water-filter or real-estate videos!
    assert search_vault_folders("water filter carbon purifier price business", broll_folder=broll) is None
    assert search_vault_folders("passive income real estate building business", broll_folder=broll) is None


def test_shorts_planner_merges_near_adjacent_jumpcuts_and_adds_ending_tail() -> None:
    words = [
        WordTimestamp(id="w1", text="Follow", start_sec=1.0, end_sec=1.4),
        WordTimestamp(id="w2", text="NPC.", start_sec=1.45, end_sec=2.0),
        WordTimestamp(id="w3", text="Grow", start_sec=3.2, end_sec=3.6),
        WordTimestamp(id="w4", text="three", start_sec=3.65, end_sec=4.0),
        WordTimestamp(id="w5", text="times.", start_sec=4.05, end_sec=4.5),
    ]
    clip = ClipTranscript(asset_id="a1", duration_sec=10.0, language="en", words=words, silences=[])
    s1 = ScriptSegment(
        segment_id="s1",
        order=0,
        take_group_id="tg1",
        text="Follow NPC.",
        takes=[TakeOption(take_id="t1", asset_id="a1", start_sec=1.0, end_sec=2.0, rank=1, quality_score=0.95)],
        selected_take_id="t1",
        included=True,
    )
    s2 = ScriptSegment(
        segment_id="s2",
        order=1,
        take_group_id="tg2",
        text="Grow three times.",
        takes=[TakeOption(take_id="t2", asset_id="a1", start_sec=3.2, end_sec=4.5, rank=1, quality_score=0.95)],
        selected_take_id="t2",
        included=True,
    )
    polished = _extend_final_segment_to_sentence_end([s1, s2], {"a1": clip})
    # 1.2s gap on same clip merged cleanly into 1 continuous run + 0.45s ending tail cushion!
    assert len(polished) == 1
    assert polished[0].takes[0].end_sec >= 4.90


def test_ghost_editor_cards_stay_clear_of_portrait_subtitle_band() -> None:
    from PIL import Image

    from app.core.ghost_editor_styles import render_ghost_editor_style
    from app.core.render_primitives import EffectRenderContext
    from app.schemas.composition import CompositionEvent

    ctx = EffectRenderContext(width=1080, height=1920, fps=30.0, duration_sec=10.0)
    for style_id in ("ge_clean_os", "ge_caption_news", "ge_step_deck", "ge_swiss_grid", "ge_result_card"):
        canvas = Image.new("RGBA", (1080, 1920), (0, 0, 0, 0))
        ev = CompositionEvent(
            event_id="e1",
            effect_id=style_id,
            track="motion_graphics",
            start_sec=0.0,
            end_sec=3.0,
            parameters={"headline": "NETWORKING ESSENTIAL", "keyword": "ESSENTIAL", "lead": "NETWORKING IS"},
        )
        render_ghost_editor_style(style_id, canvas, 0.5, 15, ev, ctx)
        alpha = np.array(canvas)[:, :, 3]
        # Subtitle safe band (y = 0.68..0.84 -> rows 1305..1612) MUST have ZERO colliding pixels!
        subtitle_band_pixels = int((alpha[1305:1612, :] > 20).sum())
        assert subtitle_band_pixels == 0, f"{style_id} collided with portrait subtitle band ({subtitle_band_pixels} px)"


def test_zero_drift_multi_cut_stitch_at_106_speed(tmp_path: Path) -> None:
    from app.core.ffmpeg_utils import probe_media, run_ffmpeg
    from app.services.edl_stitcher import render_a_roll

    src = tmp_path / "src_phone.mp4"
    run_ffmpeg(
        [
            "-y",
            "-f",
            "lavfi",
            "-i",
            "testsrc=duration=10.0:size=360x640:rate=30",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:duration=10.0",
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            str(src),
        ]
    )
    approved = ApprovedScriptDocument(
        project_id="p_sync",
        transcript_version=1,
        cut_padding_ms=0,
        remove_pauses_over_sec=None,
        remove_filler_words=False,
        pacing_speed=1.06,
        segments=[
            ScriptSegment(
                segment_id=f"seg{i}",
                order=i,
                take_group_id=f"tg{i}",
                text=f"part {i}",
                takes=[
                    TakeOption(
                        take_id=f"t{i}",
                        asset_id="a1",
                        start_sec=float(i * 3),
                        end_sec=float(i * 3 + 2.12),
                        rank=1,
                        quality_score=0.95,
                    )
                ],
                selected_take_id=f"t{i}",
                included=True,
            )
            for i in range(3)
        ],
    )
    edl = build_master_cut_edl(approved, 1, {"a1": 10.0})
    out_mp4 = tmp_path / "a_roll_sync.mp4"
    render_a_roll(edl, {"a1": src}, out_mp4, audio_enhance_preset="off")
    pr = probe_media(out_mp4)
    assert pr.has_video and pr.has_audio
    # Exact 6.00s (3 * 2.12 / 1.06) with ZERO cumulative drift!
    assert abs(pr.duration_sec - edl.total_duration_sec) <= 0.18


def test_tail_cushion_never_grabs_next_sentence_opener() -> None:
    words = [
        WordTimestamp(id="w1", text="Business", start_sec=1.0, end_sec=1.5),
        WordTimestamp(id="w2", text="grows.", start_sec=1.55, end_sec=2.0),
        WordTimestamp(id="w3", text="Next,", start_sec=2.22, end_sec=2.55),
    ]
    clip = ClipTranscript(asset_id="a1", duration_sec=6.0, language="en", words=words, silences=[])
    seg = ScriptSegment(
        segment_id="s1",
        order=0,
        take_group_id="tg1",
        text="Business grows.",
        takes=[TakeOption(take_id="t1", asset_id="a1", start_sec=1.0, end_sec=2.0, rank=1, quality_score=0.95)],
        selected_take_id="t1",
        included=True,
    )
    polished = _extend_final_segment_to_sentence_end([seg], {"a1": clip})
    # Must add safe breath room without crossing into `Next,` at 2.22s!
    assert 2.05 <= polished[0].takes[0].end_sec <= 2.17


def test_caption_curator_drops_trailing_next_sentence_orphan() -> None:
    from app.core.caption_curator import build_english_subtitle_pages
    from app.schemas.transcript import TranslatedSegmentSpan

    clip = ClipTranscript(
        asset_id="a1",
        duration_sec=5.0,
        language="ta",
        words=[
            WordTimestamp(id="w1", text="vanakkam", start_sec=0.2, end_sec=1.2),
            WordTimestamp(id="w2", text="so", start_sec=4.6, end_sec=4.9),
        ],
        silences=[],
        translated_segments=[
            TranslatedSegmentSpan(
                start_sec=0.2,
                end_sec=4.2,
                text="a",
                english_text="Business moves to the next stage.",
            ),
            TranslatedSegmentSpan(start_sec=4.6, end_sec=4.9, text="b", english_text="So,"),
        ],
    )
    pages = build_english_subtitle_pages(TranscriptDocument(project_id="p_orph", clips=[clip]))
    flat_words = [wd["text"] for pg in pages for wd in pg["words"]]
    assert "So," not in flat_words


def test_eye_track_punchin_stays_full_frame_when_no_face_detected() -> None:
    from app.schemas.visual_analysis import FrameVisualTelemetry, VisualAnalysisDocument
    from app.services.render_engine import _apply_eye_track_punchin

    frame = np.zeros((1920, 1080, 3), dtype=np.uint8)
    frame[100:200, 50:150] = (0, 255, 0)
    vis = VisualAnalysisDocument(
        project_id="p_nf",
        a_roll_version=1,
        sample_fps=2.0,
        width=1080,
        height=1920,
        duration_sec=5.0,
        frames=[
            FrameVisualTelemetry(
                timestamp_sec=1.0,
                face_box_norm=None,
                subject_box_norm=[0.6, 0.2, 0.2, 0.4],
            )
        ],
    )
    out = _apply_eye_track_punchin(frame, 1.0, vis, has_active_broll=False)
    # Without a face box, MUST return uncropped full frame so a pacing speaker is never cut off!
    assert np.array_equal(out, frame)


def test_official_ai_studio_image_pricing_matches_docs() -> None:
    from app.core.cost_tracker import compute_call_cost_usd

    # gemini-3.1-flash-image: $60/1M image out = $0.0672 per 1K image (1120 tok) + text/thinking
    c_31 = compute_call_cost_usd("gemini-3.1-flash-image", input_tokens=80, output_tokens=400, images_generated=1)
    # gemini-nano-banana-2.1: $30/1M image out = $0.0336 per 1K image (half the image cost!)
    c_nb21 = compute_call_cost_usd("gemini-nano-banana-2.1", input_tokens=80, output_tokens=400, images_generated=1)
    assert 0.067 <= c_31 <= 0.072
    assert 0.035 <= c_nb21 <= 0.040
    assert c_31 > c_nb21 * 1.7


def test_max_multi_tier_story_targets_include_1m_2m_and_3m() -> None:
    from app.services.shorts_planner import _compute_tier_targets, _resolve_tier_and_cap

    targets = _compute_tier_targets(total_speech_sec=600.0, clip_count=5)
    assert targets["1_min"] >= 10
    assert targets["2_min"] >= 5
    assert targets["3_min"] >= 2
    assert _resolve_tier_and_cap("1_min", 48.0, multi_tier_auto=True, fallback_max_sec=180) == ("1_min", 60)
    assert _resolve_tier_and_cap("2_min", 105.0, multi_tier_auto=True, fallback_max_sec=180) == ("2_min", 120)
    assert _resolve_tier_and_cap("3_min", 162.0, multi_tier_auto=True, fallback_max_sec=180) == ("3_min", 180)


def test_shared_ai_image_library_saves_prompts_and_reuses_similar_images(tmp_path: Path) -> None:
    from PIL import Image

    from app.services.broll_engine import (
        find_similar_ai_image_in_library,
        resolve_ai_image_library_dir,
        save_ai_image_prompt_metadata,
    )

    broll_dir = tmp_path / "Shared_BRoll"
    broll_dir.mkdir()
    lib_dir = resolve_ai_image_library_dir(broll_folder=broll_dir)
    assert lib_dir is not None and lib_dir.name == "AI_Generated_Images"

    img_file = lib_dir / "executives_handshake_glass_office_abcd1234.png"
    Image.new("RGB", (540, 960), (24, 48, 84)).save(img_file)
    save_ai_image_prompt_metadata(
        lib_dir,
        image_path=img_file,
        prompt="Two smiling Indian business executives shaking hands inside a modern glass office",
        enriched_prompt="Photorealistic two smiling executives shaking hands in glass office",
        aspect="9:16",
        art_style="photorealistic",
        model="gemini-nano-banana-2.1",
    )
    assert (lib_dir / "_ai_image_prompts.json").is_file()

    # Very similar prompt (same aspect & style) -> MUST reuse existing image at ₹0 cost!
    hit = find_similar_ai_image_in_library(
        "Cinematic shot of business executives handshake in a sleek glass office",
        library_dir=lib_dir,
        aspect="9:16",
        art_style="photorealistic",
    )
    assert hit is not None
    matched_path, score, meta = hit
    assert matched_path == img_file
    assert score >= 0.52
    assert meta["reuse_count"] == 1

    # Unrelated prompt -> MUST NOT reuse!
    miss = find_similar_ai_image_in_library(
        "Reverse osmosis water purifier filter cartridge macro",
        library_dir=lib_dir,
        aspect="9:16",
        art_style="photorealistic",
    )
    assert miss is None

    # Wrong aspect ratio (16:9 vs 9:16) -> MUST NOT stretch/reuse!
    wrong_aspect = find_similar_ai_image_in_library(
        "Two smiling Indian business executives shaking hands inside a modern glass office",
        library_dir=lib_dir,
        aspect="16:9",
        art_style="photorealistic",
    )
    assert wrong_aspect is None

    # Deleting the PNG manually -> gracefully skips & prunes missing file!
    img_file.unlink()
    after_delete = find_similar_ai_image_in_library(
        "Two smiling Indian business executives shaking hands inside a modern glass office",
        library_dir=lib_dir,
        aspect="9:16",
        art_style="photorealistic",
    )
    assert after_delete is None


def test_registry_sanitizes_bad_enum_and_type_params_before_validation() -> None:
    from app.schemas.composition import CompositionEvent
    from app.services.effect_registry import get_effect_registry

    reg = get_effect_registry()
    if reg.get("digital_zoom"):
        clean_dz = reg.sanitize_event_parameters("digital_zoom", {"steps": []})
        ev_dz = CompositionEvent(
            event_id="e_dz",
            effect_id="digital_zoom",
            track="video_fx",
            start_sec=0.0,
            end_sec=2.0,
            parameters=clean_dz,
        )
        assert reg.validate_event(ev_dz, total_duration_sec=10.0) == []

    if reg.get("tegaki_handwriting_note"):
        clean_tg = reg.sanitize_event_parameters(
            "tegaki_handwriting_note",
            {"headline": "BNI EXPO", "palette": "scene_adaptive"},
        )
        ev_tg = CompositionEvent(
            event_id="e_tg",
            effect_id="tegaki_handwriting_note",
            track="motion_graphics",
            start_sec=0.0,
            end_sec=2.5,
            parameters=clean_tg,
        )
        assert reg.validate_event(ev_tg, total_duration_sec=10.0) == []



