"""Schema validation tests covering all pipeline stage Pydantic contracts."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from app.schemas import (
    ApprovedScriptDocument,
    CompositionDocument,
    CompositionEvent,
    EDLClip,
    EffectManifest,
    MasterCutEDL,
    QACritiqueReport,
    QAPatchProposal,
    RubricScores,
    ScriptSegment,
    StoryboardBeat,
    StoryboardDocument,
    TakeOption,
    TranscriptDocument,
    VisualAnalysisDocument,
    WordTimestamp,
)


def test_transcript_word_bounds_validation():
    w = WordTimestamp(id="w1", text="Hello", start_sec=0.5, end_sec=0.9, confidence=0.95)
    doc = TranscriptDocument(project_id="proj_1", clips=[])
    assert w.end_sec > w.start_sec
    assert doc.schema_version == "1.0"

    with pytest.raises(ValidationError):
        WordTimestamp(id="w_bad", text="Oops", start_sec=2.0, end_sec=1.0)


def test_script_segment_requires_valid_selected_take():
    t1 = TakeOption(take_id="t1", asset_id="a1", start_sec=0.0, end_sec=2.0, rank=1, quality_score=0.9)
    seg = ScriptSegment(
        segment_id="s1",
        order=0,
        take_group_id="tg1",
        selected_take_id="t1",
        text="Hello world",
        takes=[t1],
    )
    approved = ApprovedScriptDocument(project_id="proj_1", transcript_version=1, segments=[seg])
    assert approved.approved_by_user is True

    with pytest.raises(ValidationError):
        ScriptSegment(
            segment_id="s2",
            order=1,
            take_group_id="tg1",
            selected_take_id="missing_take",
            text="Bad",
            takes=[t1],
        )


def test_master_cut_edl_validation():
    edl = MasterCutEDL(
        project_id="proj_1",
        approved_script_version=1,
        clips=[
            EDLClip(
                cut_id="c1",
                segment_id="s1",
                source_asset_id="a1",
                source_in_sec=1.0,
                source_out_sec=4.0,
                timeline_in_sec=0.0,
                timeline_out_sec=3.0,
            )
        ],
        total_duration_sec=3.0,
    )
    assert edl.audio_settings.target_lufs == -14.0

    with pytest.raises(ValidationError):
        EDLClip(
            cut_id="c_bad",
            segment_id="s1",
            source_asset_id="a1",
            source_in_sec=5.0,
            source_out_sec=4.0,
            timeline_in_sec=0.0,
            timeline_out_sec=1.0,
        )


def test_effect_manifest_storyboard_composition_and_qa_schemas():
    manifest = EffectManifest(
        id="backdrop_word",
        name="Backdrop Word",
        category="matting_depth",
        engine="ffmpeg_cv",
        default_track="behind_subject",
        ai_summary="Large typography placed behind the matted speaker.",
        ai_usage_guidelines="Use on high-impact hook words when speaker mask is clean.",
    )
    assert manifest.id == "backdrop_word"

    with pytest.raises(ValidationError):
        EffectManifest(
            id="Invalid-ID!",
            name="Bad",
            category="camera",
            engine="ffmpeg_cv",
            default_track="video_fx",
            ai_summary="x",
            ai_usage_guidelines="y",
        )

    va = VisualAnalysisDocument(
        project_id="proj_1",
        a_roll_version=1,
        sample_fps=2.0,
        width=1920,
        height=1080,
        duration_sec=10.0,
    )
    assert va.sample_fps == 2.0

    sb = StoryboardDocument(
        project_id="proj_1",
        master_cut_version=1,
        beats=[
            StoryboardBeat(
                beat_id="b1",
                start_sec=0.0,
                end_sec=3.5,
                spoken_text="Welcome to the studio.",
                creative_intent="Hook visual behind speaker.",
            )
        ],
    )
    assert len(sb.beats) == 1

    comp = CompositionDocument(
        project_id="proj_1",
        composition_version=1,
        master_cut_version=1,
        events=[
            CompositionEvent(
                event_id="e1",
                effect_id="backdrop_word",
                track="behind_subject",
                start_sec=0.5,
                end_sec=2.5,
                parameters={"text": "STUDIO"},
            )
        ],
    )
    assert comp.events[0].effect_id == "backdrop_word"

    qa = QACritiqueReport(
        project_id="proj_1",
        composition_version_reviewed=1,
        iteration=1,
        scores=RubricScores(
            visual_obstruction=8.5,
            timing_sync=9.0,
            pacing_fatigue=8.0,
            audio_balance=9.5,
            overall=8.75,
        ),
        patches=[
            QAPatchProposal(
                patch_id="p1",
                issue_id="i1",
                reason="Nudge start time earlier",
                operations=[{"op": "replace", "path": "/events/0/start_sec", "value": 0.4}],
            )
        ],
    )
    assert qa.patches[0].operations[0].path == "/events/0/start_sec"
