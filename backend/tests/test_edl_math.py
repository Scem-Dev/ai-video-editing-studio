"""Unit tests for Stage 3 EDL math, pause/filler sub-splitting, transcript remapping, and Shorts planner."""

from __future__ import annotations

import pytest

from app.ai.mock_provider import MockAIProvider
from app.schemas.script import ApprovedScriptDocument, ScriptSegment, TakeOption
from app.schemas.transcript import ClipTranscript, TranscriptDocument, WordTimestamp
from app.services.edl_stitcher import build_master_cut_edl, remap_transcript_to_edl
from app.services.shorts_planner import generate_shorts_plan


def _sample_approved_script(padding_ms: int = 100, crossfade_ms: int = 20) -> ApprovedScriptDocument:
    return ApprovedScriptDocument(
        project_id="proj_edl",
        transcript_version=1,
        cut_padding_preset="custom",
        cut_padding_ms=padding_ms,
        crossfade_ms=crossfade_ms,
        segments=[
            ScriptSegment(
                segment_id="seg_2",
                order=1,
                take_group_id="tg_2",
                selected_take_id="t_2",
                text="Second line.",
                takes=[
                    TakeOption(
                        take_id="t_2",
                        asset_id="asset_1",
                        start_sec=6.0,
                        end_sec=8.0,
                        rank=1,
                        quality_score=0.95,
                    )
                ],
                included=True,
            ),
            ScriptSegment(
                segment_id="seg_1",
                order=0,
                take_group_id="tg_1",
                selected_take_id="t_1b",
                text="First line clean.",
                takes=[
                    TakeOption(
                        take_id="t_1a",
                        asset_id="asset_1",
                        start_sec=0.2,
                        end_sec=1.8,
                        rank=2,
                        quality_score=0.55,
                    ),
                    TakeOption(
                        take_id="t_1b",
                        asset_id="asset_1",
                        start_sec=2.5,
                        end_sec=4.5,
                        rank=1,
                        quality_score=0.96,
                    ),
                ],
                included=True,
            ),
            ScriptSegment(
                segment_id="seg_excluded",
                order=2,
                take_group_id="tg_3",
                selected_take_id="t_3",
                text="Dropped tangent.",
                takes=[
                    TakeOption(
                        take_id="t_3",
                        asset_id="asset_1",
                        start_sec=8.5,
                        end_sec=9.5,
                        rank=1,
                        quality_score=0.8,
                    )
                ],
                included=False,
            ),
        ],
    )


def test_edl_respects_order_padding_exclusion_and_sequential_concat():
    approved = _sample_approved_script(padding_ms=100, crossfade_ms=20)
    edl = build_master_cut_edl(approved, approved_script_version=1, asset_durations={"asset_1": 10.0})

    assert len(edl.clips) == 2
    # seg_1 (order=0) must come first, padded by 0.1s on each side -> [2.4, 4.6] = 2.2s
    assert edl.clips[0].segment_id == "seg_1"
    assert edl.clips[0].source_in_sec == pytest.approx(2.4)
    assert edl.clips[0].source_out_sec == pytest.approx(4.6)
    assert edl.clips[0].timeline_in_sec == pytest.approx(0.0)
    assert edl.clips[0].timeline_out_sec == pytest.approx(2.2)

    # seg_2 (order=1) padded [5.9, 8.1] = 2.2s; concatenated sequentially -> starts at 2.2s
    assert edl.clips[1].segment_id == "seg_2"
    assert edl.clips[1].timeline_in_sec == pytest.approx(2.2)
    assert edl.clips[1].timeline_out_sec == pytest.approx(4.4)
    assert edl.total_duration_sec == pytest.approx(4.4)


def test_edl_clamps_padding_to_source_bounds_and_short_crossfade():
    approved = ApprovedScriptDocument(
        project_id="proj_clamp",
        transcript_version=1,
        cut_padding_preset="custom",
        cut_padding_ms=500,
        crossfade_ms=100,
        segments=[
            ScriptSegment(
                segment_id="s1",
                order=0,
                take_group_id="tg1",
                selected_take_id="t1",
                text="Short",
                takes=[TakeOption(take_id="t1", asset_id="a1", start_sec=0.05, end_sec=0.2, rank=1, quality_score=0.9)],
            )
        ],
    )
    edl = build_master_cut_edl(approved, approved_script_version=1, asset_durations={"a1": 0.4})
    assert edl.clips[0].source_in_sec == 0.0
    assert edl.clips[0].source_out_sec == 0.4
    assert edl.total_duration_sec == pytest.approx(0.4)


def test_transcript_remapping_aligns_words_to_stitched_timeline():
    approved = _sample_approved_script(padding_ms=100, crossfade_ms=20)
    edl = build_master_cut_edl(approved, approved_script_version=1, asset_durations={"asset_1": 10.0})

    raw_transcript = TranscriptDocument(
        project_id="proj_edl",
        clips=[
            ClipTranscript(
                asset_id="asset_1",
                duration_sec=10.0,
                words=[
                    WordTimestamp(id="w0", text="Discarded", start_sec=0.5, end_sec=1.0),
                    WordTimestamp(id="w1", text="First", start_sec=2.5, end_sec=2.9),
                    WordTimestamp(id="w2", text="line", start_sec=3.0, end_sec=3.5),
                    WordTimestamp(id="w3", text="Second", start_sec=6.0, end_sec=6.5),
                    WordTimestamp(id="w4", text="Excluded", start_sec=8.8, end_sec=9.2),
                ],
            )
        ],
    )

    remapped = remap_transcript_to_edl(raw_transcript, edl)
    words = remapped.clips[0].words
    assert [w.text for w in words] == ["First", "line", "Second"]
    # Original word IDs are preserved for Stage 3 direct word strike-out editing
    assert [w.id for w in words] == ["w1", "w2", "w3"]
    # w1 was at 2.5 in cut starting at source_in=2.4, timeline_in=0.0 -> 0.1
    assert words[0].start_sec == pytest.approx(0.1)
    assert words[0].end_sec == pytest.approx(0.5)
    # w3 was at 6.0 in cut starting at source_in=5.9, timeline_in=2.2 -> 2.3
    assert words[2].start_sec == pytest.approx(2.3)
    assert words[2].end_sec == pytest.approx(2.8)


def test_edl_subsplits_internal_pauses_fillers_and_excluded_words():
    raw_transcript = TranscriptDocument(
        project_id="proj_tight",
        clips=[
            ClipTranscript(
                asset_id="asset_1",
                duration_sec=10.0,
                words=[
                    WordTimestamp(id="w1", text="Welcome", start_sec=0.5, end_sec=1.0),
                    WordTimestamp(id="w2", text="um", start_sec=1.1, end_sec=1.4),
                    WordTimestamp(id="w3", text="everyone", start_sec=1.5, end_sec=2.0),
                    # 1.2s dead-air pause between 2.0 and 3.2
                    WordTimestamp(id="w4", text="today", start_sec=3.2, end_sec=3.6),
                    WordTimestamp(id="w5", text="oops", start_sec=3.7, end_sec=4.0),
                    WordTimestamp(id="w6", text="works", start_sec=4.1, end_sec=4.5),
                ],
            )
        ],
    )
    approved = ApprovedScriptDocument(
        project_id="proj_tight",
        transcript_version=1,
        cut_padding_preset="tight",
        cut_padding_ms=40,
        remove_pauses_over_sec=0.45,
        remove_filler_words=True,
        excluded_word_ids=["w5"],
        segments=[
            ScriptSegment(
                segment_id="seg_1",
                order=0,
                take_group_id="tg_1",
                selected_take_id="t_1",
                text="Welcome um everyone today oops works",
                takes=[
                    TakeOption(take_id="t_1", asset_id="asset_1", start_sec=0.5, end_sec=4.5, rank=1, quality_score=0.9)
                ],
            )
        ],
    )
    edl = build_master_cut_edl(
        approved,
        approved_script_version=1,
        asset_durations={"asset_1": 10.0},
        transcript=raw_transcript,
    )
    # The single 4.0s take must split around filler ("um"), 1.2s pause, and excluded word ("oops")
    assert len(edl.clips) == 4
    assert edl.total_duration_sec < 2.6
    remapped = remap_transcript_to_edl(raw_transcript, edl)
    kept_texts = [w.text for w in remapped.clips[0].words]
    assert kept_texts == ["Welcome", "everyone", "today", "works"]


def test_shorts_planner_splits_shoot_into_multiple_standalone_shorts():
    clips: list[ClipTranscript] = []
    for c_idx in range(3):
        clip_words: list[WordTimestamp] = []
        for s_idx in range(2):
            base_t = s_idx * 10.0
            sentence = [f"Topic{c_idx}", f"point{s_idx}", "explained", "clearly."]
            for w_idx, token in enumerate(sentence):
                t0 = round(base_t + w_idx * 1.5, 2)
                clip_words.append(
                    WordTimestamp(
                        id=f"c{c_idx}_s{s_idx}_w{w_idx}", text=token, start_sec=t0, end_sec=round(t0 + 1.2, 2)
                    )
                )
        clips.append(ClipTranscript(asset_id=f"clip_{c_idx + 1:02d}", duration_sec=22.0, words=clip_words))

    transcript = TranscriptDocument(project_id="proj_shorts", clips=clips)
    plan = generate_shorts_plan(
        transcript,
        transcript_version=1,
        num_shorts=3,
        max_duration_sec=55,
        provider=MockAIProvider(),
    )
    assert len(plan.shorts) == 3
    for short in plan.shorts:
        assert short.estimated_duration_sec <= 55.0
        assert len(short.segments) >= 1
        assert short.title
        assert short.hook_line
