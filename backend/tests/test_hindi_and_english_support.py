"""Regression tests verifying full Hindi (Devanagari & Hinglish) and pure English pipeline support."""

from __future__ import annotations

from app.core.caption_curator import (
    build_english_subtitle_pages,
    build_spoken_phonetic_subtitle_pages,
    transliterate_word_to_phonetic_latin,
)
from app.schemas.script import ScriptSegment, TakeOption
from app.schemas.transcript import ClipTranscript, TranscriptDocument, WordTimestamp
from app.services.aroll_crisp_cleaner import (
    detect_disfluent_word_ids_deterministic,
    is_crisp_filler_token,
)
from app.services.multilingual_understanding import clip_needs_bilingual_translation
from app.services.shorts_planner import _extend_segment_to_sentence_end
from app.services.skill_diversity_engine import classify_video_genre


def _mk_words(pairs: list[tuple[str, float, float]]) -> list[WordTimestamp]:
    return [
        WordTimestamp(id=f"w{i + 1:03d}", text=txt, start_sec=s, end_sec=e, confidence=0.96)
        for i, (txt, s, e) in enumerate(pairs)
    ]


def test_pure_english_crisp_aroll_subtitles_and_zero_wasted_translation() -> None:
    words = _mk_words(
        [
            ("I", 0.0, 0.15),
            ("am", 0.16, 0.30),  # valid "I am going" -> MUST KEEP
            ("going", 0.32, 0.60),
            ("ammm", 0.65, 1.00),  # filler -> DROP
            ("in", 1.05, 1.20),
            ("a", 1.21, 1.30),
            ("week", 1.31, 1.65),
            ("or", 1.70, 1.85),
            ("rather", 1.86, 2.15),
            ("in", 2.20, 2.35),
            ("a", 2.36, 2.45),
            ("day.", 2.46, 2.85),
            ("Wait", 3.00, 3.25),
            ("5", 3.30, 3.45),
            ("to", 3.46, 3.60),  # valid range "5 to 10" -> MUST KEEP
            ("10", 3.62, 3.85),
            ("minutes.", 3.88, 4.35),
        ]
    )
    dropped = detect_disfluent_word_ids_deterministic(words)
    assert "w002" not in dropped  # "am" in "I am going" preserved!
    assert "w004" in dropped  # "ammm" removed!
    assert "w005" in dropped and "w007" in dropped and "w009" in dropped  # "in a week or rather" dropped
    assert "w010" not in dropped and "w012" not in dropped  # "in a day." preserved!
    assert "w014" not in dropped and "w016" not in dropped  # "5 to 10" preserved!

    clip = ClipTranscript(asset_id="en_1", duration_sec=5.0, language="en", words=words, silences=[])
    # Pure English clip must NOT trigger paid bilingual translation!
    assert clip_needs_bilingual_translation(clip) is False

    # Pure English clip with empty `translated_segments` MUST still render crisp English subtitle pages!
    tr_doc = TranscriptDocument(project_id="p_en", clips=[clip])
    pages = build_english_subtitle_pages(tr_doc)
    assert len(pages) >= 1
    rendered_txt = " ".join(wd["text"] for pg in pages for wd in pg["words"]).lower()
    assert "going" in rendered_txt and "minutes" in rendered_txt
    assert "ammm" not in rendered_txt


def test_hindi_devanagari_and_hinglish_fillers_self_corrections_and_sentence_bounds() -> None:
    # 1. Devanagari fillers & Hinglish fillers caught cleanly (combining matras preserved!)
    for tok in ("अं", "अम्म", "उम्म", "हम्म", "आह", "ओह", "एह", "ह्म"):
        assert is_crisp_filler_token(tok) is True
    assert is_crisp_filler_token("है।") is False
    assert is_crisp_filler_token("परिवार") is False

    # 2. Hindi Devanagari self-correction + range preservation ("5 से 10" kept; "पांच मिनट मेरा मतलब दस मिनट" cleaned!)
    hi_words = _mk_words(
        [
            ("दोस्तों", 0.0, 0.45),
            ("अम्म", 0.50, 0.85),  # filler -> DROP
            ("ये", 0.90, 1.05),
            ("काम", 1.06, 1.35),
            ("सिर्फ", 1.40, 1.70),
            ("पांच", 1.72, 2.00),
            ("मिनट", 2.02, 2.35),
            ("मेरा", 2.40, 2.65),
            ("मतलब", 2.66, 2.95),
            ("सिर्फ", 3.00, 3.25),
            ("दस", 3.26, 3.50),
            ("मिनट", 3.52, 3.85),
            ("में", 3.86, 4.00),
            ("होता", 4.02, 4.30),
            ("है।", 4.32, 4.65),
            ("करीब", 4.90, 5.20),
            ("5", 5.22, 5.40),
            ("से", 5.42, 5.55),
            ("10", 5.58, 5.80),
            ("दिन", 5.82, 6.10),
            ("लगते", 6.12, 6.45),
            ("हैं।", 6.48, 6.80),
        ]
    )
    hi_dropped = detect_disfluent_word_ids_deterministic(hi_words)
    assert "w002" in hi_dropped  # अम्म dropped
    assert "w005" in hi_dropped and "w008" in hi_dropped and "w009" in hi_dropped  # सिर्फ पांच मिनट मेरा मतलब dropped
    assert "w010" not in hi_dropped and "w011" not in hi_dropped  # सिर्फ दस मिनट kept!
    assert "w017" not in hi_dropped and "w019" not in hi_dropped  # 5 से 10 range preserved!

    # 3. Hindi Danda (`।`) respected as clean sentence boundary by `_extend_segment_to_sentence_end`
    hi_clip = ClipTranscript(asset_id="hi_1", duration_sec=7.2, language="hi", words=hi_words, silences=[])
    assert clip_needs_bilingual_translation(hi_clip) is True
    seg = ScriptSegment(
        segment_id="s1",
        order=0,
        take_group_id="tg1",
        selected_take_id="t1",
        text="दोस्तों ये काम सिर्फ दस मिनट में होता",
        takes=[TakeOption(take_id="t1", asset_id="hi_1", start_sec=0.0, end_sec=4.30, rank=1, quality_score=0.9)],
    )
    extended = _extend_segment_to_sentence_end(seg, {"hi_1": hi_clip})
    # Should extend through "है।" (4.65s) and STOP cleanly at Hindi Danda before "करीब" (4.90s)!
    sel = extended.takes[0]
    assert 4.65 <= sel.end_sec <= 4.89

    # 4. Romanized Hinglish clip detected as bilingual automatically
    hinglish_clip = ClipTranscript(
        asset_id="hg_1",
        duration_sec=4.0,
        language="en",
        words=_mk_words(
            [
                ("Dosto", 0.0, 0.4),
                ("aaj", 0.45, 0.7),
                ("samajh", 0.75, 1.1),
                ("lete", 1.15, 1.4),
                ("hain", 1.45, 1.7),
                ("zyada", 1.75, 2.1),
                ("fayda", 2.15, 2.5),
            ]
        ),
        silences=[],
    )
    assert clip_needs_bilingual_translation(hinglish_clip) is True


def test_hindi_transliteration_subtitles_and_genre_classification() -> None:
    # Nukta, Hindi Danda & common Hinglish overrides produce crisp Latin text
    assert transliterate_word_to_phonetic_latin("फ़ायदा") == "fayda"
    assert transliterate_word_to_phonetic_latin("ज़्यादा") == "zyada"
    assert transliterate_word_to_phonetic_latin("है।") == "hai."
    assert transliterate_word_to_phonetic_latin("परिवार") == "parivaar"

    # Offline fallback English/phonetic subtitle pages never return blank on Hindi Devanagari clips!
    hi_tr = TranscriptDocument(
        project_id="p_hi",
        clips=[
            ClipTranscript(
                asset_id="hi_2",
                duration_sec=4.0,
                language="hi",
                words=_mk_words(
                    [
                        ("मैं", 0.1, 0.35),
                        ("अम्म", 0.4, 0.7),
                        ("बिज़नेस", 0.8, 1.25),
                        ("मार्केटिंग", 1.3, 1.85),
                        ("का", 1.9, 2.05),
                        ("फ़ायदा", 2.1, 2.6),
                        ("बताता", 2.65, 3.1),
                        ("हूँ।", 3.15, 3.5),
                    ]
                ),
                silences=[],
            )
        ],
    )
    en_pages = build_english_subtitle_pages(hi_tr)
    phon_pages = build_spoken_phonetic_subtitle_pages(hi_tr)
    assert len(en_pages) >= 1 and len(phon_pages) >= 1
    phon_txt = " ".join(wd["text"] for pg in phon_pages for wd in pg["words"]).lower()
    assert "business" in phon_txt and "fayda" in phon_txt
    assert "amma" not in phon_txt  # Devanagari filler stripped from subtitles!

    # Hindi Devanagari + Hinglish genre routing
    fam_hi = classify_video_genre(
        "आज मेरी बेटी का जन्मदिन है और पूरा परिवार केक और पार्टी मना रहा है।",
        video_title="बेटी का जन्मदिन व्लॉग",
    )
    assert fam_hi.genre == "personal_family_vlog"
    assert fam_hi.allow_corporate_flowcharts is False

    biz_hi = classify_video_genre(
        "छोटे बिज़नेस के लिए मार्केटिंग सॉफ्टवेयर और मुनाफा बढ़ाने का तरीका।",
        video_title="बिज़नेस मार्केटिंग टिप्स",
    )
    assert biz_hi.genre == "business_tech_explainer"

    car_hi = classify_video_genre(
        "नई इलेक्ट्रिक गाड़ी की बैटरी रेंज, माइलेज और शोरूम रिव्यू।",
        video_title="नई गाड़ी रिव्यू",
    )
    assert car_hi.genre == "product_showroom_demo"
