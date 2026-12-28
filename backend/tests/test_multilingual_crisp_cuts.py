"""Tests for multilingual (Tamil/Tanglish/Hindi) translation detection, Point 1-2-3 retention, & deduplication."""

from __future__ import annotations

from app.ai.mock_provider import MockAIProvider
from app.schemas.script import ScriptSegment, TakeOption
from app.schemas.transcript import ClipTranscript, TranscriptDocument, WordTimestamp
from app.services.multilingual_understanding import (
    clip_needs_bilingual_translation,
    deduplicate_repetitive_segments,
)
from app.services.script_director import generate_script_proposal


def test_detects_tamil_hindi_and_romanized_tanglish_hinglish() -> None:
    pure_en = ClipTranscript(
        asset_id="en_1",
        duration_sec=4.0,
        language="en",
        words=[
            WordTimestamp(id="w1", text="Today", start_sec=0.1, end_sec=0.5),
            WordTimestamp(id="w2", text="we", start_sec=0.5, end_sec=0.8),
            WordTimestamp(id="w3", text="build", start_sec=0.8, end_sec=1.2),
            WordTimestamp(id="w4", text="software.", start_sec=1.2, end_sec=1.9),
        ],
    )
    assert clip_needs_bilingual_translation(pure_en) is False

    # Romanized Tanglish even when mislabeled as "en"
    tanglish = ClipTranscript(
        asset_id="ta_rom",
        duration_sec=5.0,
        language="en",
        words=[
            WordTimestamp(id="w1", text="ippa", start_sec=0.1, end_sec=0.4),
            WordTimestamp(id="w2", text="pathingana", start_sec=0.4, end_sec=0.9),
            WordTimestamp(id="w3", text="ungaluku", start_sec=0.9, end_sec=1.4),
            WordTimestamp(id="w4", text="vandhu", start_sec=1.4, end_sec=1.8),
        ],
    )
    assert clip_needs_bilingual_translation(tanglish) is True

    # Devanagari Hindi
    hindi = ClipTranscript(
        asset_id="hi_1",
        duration_sec=5.0,
        language="hi",
        words=[
            WordTimestamp(id="w1", text="तीन", start_sec=0.1, end_sec=0.5),
            WordTimestamp(id="w2", text="बैटरी", start_sec=0.5, end_sec=1.0),
        ],
    )
    assert clip_needs_bilingual_translation(hindi) is True


def test_deduplicate_merges_repetitive_dialogue_but_keeps_all_3_points() -> None:
    segs = [
        ScriptSegment(
            segment_id="s_intro",
            order=0,
            take_group_id="tg0",
            selected_take_id="t0",
            point_label="Setup",
            text="இந்தியால மூணு வகையான பேட்டரி பயன்படுத்துறாங்க.",
            english_translation="In India three types of EV batteries are used.",
            takes=[TakeOption(take_id="t0", asset_id="a1", start_sec=0.2, end_sec=3.5, rank=1, quality_score=0.95)],
        ),
        # Point 1 (spoken WITHOUT saying the word 'First'!)
        ScriptSegment(
            segment_id="s_p1",
            order=1,
            take_group_id="tg1",
            selected_take_id="t1",
            point_label="Point 1",
            text="லெட் ஆசிட் பேட்டரி கம்மி பட்ஜெட்டுக்கு ரொம்ப யூஸ்ஃபுல்லா இருக்கும்.",
            english_translation="Lead acid battery is useful for low budget daily commuters.",
            takes=[TakeOption(take_id="t1", asset_id="a1", start_sec=4.0, end_sec=8.2, rank=1, quality_score=0.94)],
        ),
        # Repetitive retake of Point 1 from another clip -> MUST merge into s_p1 as alternate take!
        ScriptSegment(
            segment_id="s_p1_dup",
            order=2,
            take_group_id="tg1b",
            selected_take_id="t1b",
            point_label="Point 1",
            text="Price kammiya low budget la pakuranga na lead acid battery useful a irukkum.",
            english_translation="Lead acid battery is very useful for low budget commuters.",
            takes=[TakeOption(take_id="t1b", asset_id="a2", start_sec=1.0, end_sec=5.0, rank=1, quality_score=0.82)],
        ),
        # Point 2
        ScriptSegment(
            segment_id="s_p2",
            order=3,
            take_group_id="tg2",
            selected_take_id="t2",
            point_label="Point 2",
            text="ரெண்டாவது லித்தியம் அயன் NMC பேட்டரி அதிக ரேஞ்ச் கொடுக்கும்.",
            english_translation="Second, Lithium ion NMC battery gives higher driving range.",
            takes=[TakeOption(take_id="t2", asset_id="a2", start_sec=6.0, end_sec=10.5, rank=1, quality_score=0.93)],
        ),
        # Point 3
        ScriptSegment(
            segment_id="s_p3",
            order=4,
            take_group_id="tg3",
            selected_take_id="t3",
            point_label="Point 3",
            text="மூணாவது LFP பேட்டரி வெயிலுக்கு ரொம்ப சேஃப் மற்றும் நீண்ட லைஃப் வரும்.",
            english_translation="Third, LFP battery is safest in Indian heat and lasts longest.",
            takes=[TakeOption(take_id="t3", asset_id="a2", start_sec=11.0, end_sec=16.0, rank=1, quality_score=0.96)],
        ),
    ]

    cleaned = deduplicate_repetitive_segments(segs)
    assert len(cleaned) == 4, "Duplicate Point 1 take must merge, leaving Intro + Point 1 + Point 2 + Point 3"
    assert [s.segment_id for s in cleaned] == ["s_intro", "s_p1", "s_p2", "s_p3"]
    assert len(cleaned[1].takes) == 2, "Merged duplicate take preserved as alternate take on Point 1"


def test_unicode_tamil_and_hindi_not_dropped_in_script_proposal() -> None:
    tr = TranscriptDocument(
        project_id="proj_ta_hi",
        clips=[
            ClipTranscript(
                asset_id="c_ta",
                duration_sec=15.0,
                language="ta",
                words=[
                    WordTimestamp(id="w1", text="லெட்", start_sec=0.5, end_sec=1.0),
                    WordTimestamp(id="w2", text="ஆசிட்", start_sec=1.0, end_sec=1.6),
                    WordTimestamp(id="w3", text="பேட்டரி.", start_sec=1.6, end_sec=2.4),
                    WordTimestamp(id="w4", text="ரெண்டாவது", start_sec=3.2, end_sec=4.0),
                    WordTimestamp(id="w5", text="லித்தியம்", start_sec=4.0, end_sec=4.7),
                    WordTimestamp(id="w6", text="பேட்டரி.", start_sec=4.7, end_sec=5.5),
                    WordTimestamp(id="w7", text="மூணாவது", start_sec=6.3, end_sec=7.0),
                    WordTimestamp(id="w8", text="எல்எஃப்பி.", start_sec=7.0, end_sec=8.0),
                ],
            )
        ],
    )

    prop = generate_script_proposal(tr, transcript_version=1, provider=MockAIProvider())
    assert len(prop.segments) == 3, "All 3 Tamil sentences (including implicit Point 1) must be preserved!"
    assert prop.key_points_covered
