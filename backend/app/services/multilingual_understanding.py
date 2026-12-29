"""Multilingual (Tamil/Tanglish/Hindi/Hinglish/Indic) semantic translation enrichment & anti-repetition guard."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

from pydantic import BaseModel, Field

from app.ai import AIProvider, get_ai_provider
from app.config import get_settings
from app.core.cost_tracker import api_cost_context
from app.core.storage import StorageManager
from app.schemas.script import ScriptSegment
from app.schemas.transcript import ClipTranscript, TranscriptDocument, TranslatedSegmentSpan

# Common Romanized Tanglish & Hinglish markers (catches non-English clips even when ASR wrote Latin characters!)
_ROMAN_INDIC_MARKERS = {
    # Tamil / Tanglish
    "pathingana",
    "paathingana",
    "ungaluku",
    "ungalukku",
    "vandhu",
    "vanthu",
    "irukkum",
    "iruku",
    "irukanga",
    "apdi",
    "apadingra",
    "enna",
    "indha",
    "intha",
    "andha",
    "antha",
    "namakku",
    "namma",
    "romba",
    "konjam",
    "mudhalla",
    "rendavadhu",
    "moonavadhu",
    "solluvanga",
    "sollunga",
    "pannunga",
    "pannalam",
    "panna",
    "yaare",
    "yaarai",
    "yaaru",
    "kekanum",
    "kekkanum",
    "neraya",
    "mukkiyam",
    "theriyum",
    "mudiyum",
    "eppadi",
    "enga",
    "illa",
    "illai",
    "seri",
    "pakkalam",
    # Hindi / Hinglish
    "dosto",
    "aapko",
    "dekhiye",
    "matlab",
    "kya",
    "nahi",
    "mein",
    "aur",
    "iske",
    "isliye",
    "pehla",
    "doosra",
    "teesra",
    "bahut",
    "acha",
    "chaliye",
    "karte",
    "karna",
    "karein",
    "hota",
    "hai",
    "hain",
    "kaise",
    "kyun",
    "abhi",
    "zaroor",
    "bilkul",
    "samajh",
    "batata",
    "bataunga",
    "dikhata",
    "sabse",
    "pehle",
    "doosri",
    "teesri",
    "zyada",
    "paisa",
    "paise",
    "rupaye",
    "dost",
    "bhai",
    "yaar",
    "apna",
    "apne",
    "hamara",
    "aaj",
    "kal",
    "yahan",
    "wahan",
    "lekin",
    "kyunki",
    "isiliye",
    "waise",
    "chalo",
    "suno",
    "yaani",
    "parivaar",
    "janmadin",
    "gaadi",
    "dukan",
}

_EN_STOPWORDS = {
    "the",
    "a",
    "an",
    "is",
    "are",
    "was",
    "were",
    "to",
    "of",
    "in",
    "for",
    "on",
    "with",
    "and",
    "or",
    "that",
    "this",
    "it",
    "you",
    "we",
    "they",
    "be",
    "as",
    "at",
    "by",
    "from",
    "if",
    "so",
    "very",
    "really",
    "basically",
    "actually",
    "see",
    "look",
}


class _ClipTranslationItem(BaseModel):
    asset_id: str
    detected_language: str = "en"
    english_translation: str
    phrases: list[TranslatedSegmentSpan] = Field(default_factory=list)


class _BatchTranslationResponse(BaseModel):
    clips: list[_ClipTranslationItem] = Field(default_factory=list)


def clip_needs_bilingual_translation(clip: ClipTranscript) -> bool:
    """Return True if `clip` contains non-English or Romanized Tanglish/Hinglish speech without English translation."""
    if not clip.words:
        return False
    if clip.english_translation.strip() and clip.translated_segments:
        return False

    lang = (clip.language or "en").lower().strip()
    if not lang.startswith("en"):
        return True

    joined = " ".join(w.text for w in clip.words)
    # Any non-ASCII Indic/Unicode script characters (Tamil \u0B80-\u0BFF, Devanagari \u0900-\u097F, etc.)
    if any(ord(ch) > 127 and ch.isalpha() for ch in joined):
        return True

    lower_tokens = {re.sub(r"[^a-z]", "", w.text.lower()) for w in clip.words}
    hits = lower_tokens & _ROMAN_INDIC_MARKERS
    return len(hits) >= 2


def _group_words_into_phrases(
    clip: ClipTranscript,
    *,
    max_words: int = 8,
    gap_threshold: float = 0.40,
    max_span_sec: float = 3.2,
) -> list[dict]:
    phrases: list[dict] = []
    buf = []
    for idx, w in enumerate(clip.words):
        if buf:
            gap = w.start_sec - buf[-1].end_sec
            span = w.end_sec - buf[0].start_sec
            ends_p = buf[-1].text.rstrip().endswith((".", "!", "?", ",", "।", "॥"))
            if gap >= gap_threshold or len(buf) >= max_words or span >= max_span_sec or (ends_p and len(buf) >= 3):
                phrases.append(
                    {
                        "start_sec": round(buf[0].start_sec, 3),
                        "end_sec": round(buf[-1].end_sec, 3),
                        "text": " ".join(x.text for x in buf),
                    }
                )
                buf = []
        buf.append(w)
        if idx == len(clip.words) - 1 and buf:
            phrases.append(
                {
                    "start_sec": round(buf[0].start_sec, 3),
                    "end_sec": round(buf[-1].end_sec, 3),
                    "text": " ".join(x.text for x in buf),
                }
            )
    return phrases


def _clip_has_non_english_speech(clip: ClipTranscript) -> bool:
    """Return True if `clip` contains Tamil/Hindi/Indic script or Romanized Tanglish/Hinglish speech."""
    if not clip.words:
        return False
    lang = (clip.language or "en").lower().strip()
    if not lang.startswith("en"):
        return True
    joined = " ".join(w.text for w in clip.words)
    if any(ord(ch) > 127 and ch.isalpha() for ch in joined):
        return True
    lower_tokens = {re.sub(r"[^a-z]", "", w.text.lower()) for w in clip.words}
    return len(lower_tokens & _ROMAN_INDIC_MARKERS) >= 2


def _offline_clause_gloss(raw_text: str) -> str:
    """Deterministic fallback gloss so non-English clauses never drop to empty strings when offline/mock."""
    from app.core.caption_curator import transliterate_word_to_latin

    toks = [transliterate_word_to_latin(t) for t in raw_text.split() if t.strip()]
    cleaned = [t for t in toks if t]
    return " ".join(cleaned) if cleaned else raw_text.strip()


def ensure_stitched_clause_translations(
    stitched_transcript: TranscriptDocument,
    *,
    provider: AIProvider | None = None,
    storage_root: Path | None = None,
) -> TranscriptDocument:
    """Translate the final stitched A-roll timeline into tight 1–2s micro-clauses so subtitles match 1-to-1."""
    if not stitched_transcript or not stitched_transcript.clips:
        return stitched_transcript

    clip = stitched_transcript.clips[0]
    if not _clip_has_non_english_speech(clip):
        return stitched_transcript

    tight_clauses = _group_words_into_phrases(clip, max_words=5, gap_threshold=0.28, max_span_sec=2.0)
    if not tight_clauses:
        return stitched_transcript

    # Check if `translated_segments` are already tight micro-clauses aligned to this stitched timeline
    existing = clip.translated_segments or []
    if existing and len(existing) >= max(1, int(len(tight_clauses) * 0.75)):
        avg_dur = sum(max(0.05, s.end_sec - s.start_sec) for s in existing) / len(existing)
        if avg_dur <= 2.35 and all((s.english_text or "").strip() for s in existing):
            return stitched_transcript

    settings = get_settings()
    ai = provider or get_ai_provider()
    if ai.__class__.__name__ == "MockAIProvider" or settings.ai_provider.lower() == "mock":
        spans = [
            TranslatedSegmentSpan(
                start_sec=c_item["start_sec"],
                end_sec=c_item["end_sec"],
                text=c_item["text"],
                english_text=_offline_clause_gloss(c_item["text"]),
            )
            for c_item in tight_clauses
        ]
        full_en = " ".join(s.english_text for s in spans)
        return stitched_transcript.model_copy(
            update={"clips": [clip.model_copy(update={"english_translation": full_en, "translated_segments": spans})]}
        )

    storage = StorageManager(root=storage_root)
    tr_dir = storage.transcripts_dir(stitched_transcript.project_id)
    fp_src = json.dumps(tight_clauses, ensure_ascii=False)
    fingerprint = hashlib.md5(fp_src.encode("utf-8")).hexdigest()[:12]
    cache_file = tr_dir / f"stitched_clauses_{fingerprint}.json"

    if cache_file.is_file():
        try:
            cached_data = json.loads(cache_file.read_text(encoding="utf-8"))
            parsed = _ClipTranslationItem.model_validate(cached_data)
            if parsed.phrases:
                return stitched_transcript.model_copy(
                    update={
                        "clips": [
                            clip.model_copy(
                                update={
                                    "language": parsed.detected_language or clip.language,
                                    "english_translation": parsed.english_translation,
                                    "translated_segments": parsed.phrases,
                                }
                            )
                        ]
                    }
                )
        except Exception:  # noqa: BLE001
            pass

    sys_prompt = (
        "You are a precision broadcast subtitle translator for Tamil, Tanglish, Hindi, Hinglish, Telugu, "
        "Malayalam, Kannada, and Indian English short-form Reels/Shorts.\n"
        "CRITICAL SUBTITLE TIMING & QUALITY RULES:\n"
        "- Every item in `phrases` is a short 1-to-2-second spoken micro-clause from an edited video.\n"
        "- Translate EACH micro-clause individually into natural, idiomatic, punchy English (3-to-6 words) "
        "matching ONLY what the speaker says inside THAT exact `[start_sec, end_sec]` window!\n"
        "- Use natural conversational English (e.g. 'What makes ours special', 'It shows real-time range', "
        "'Count all of these together.', 'Suppose a trusted contact sends a lead', 'Total tenure is 45 months.'), "
        "NEVER awkward literal calques ('With us what is special with us', 'It will give as data', "
        "'gives you a lead, suppose.', 'So, this itself, a...').\n"
        "- Fix obvious ASR phonetic mishearings using full-clip domain context (e.g., for EVs/vehicles, "
        "'spacious model' or 'flagship model' rather than literal 'precious model'; keep brand names accurate).\n"
        "- Never leave a dangling article ('a...', 'the...') at the end of a clause, "
        "and never drop key units like 'months', 'years', 'lakhs', or '%'.\n"
        "- Use proper sentence casing: ONLY capitalize the start of a new sentence (after `.`, `!`, `?`), "
        "NOT mid-sentence continuations (write 'get damaged.' not 'Get damaged.').\n"
        "- NEVER shift words from earlier or later clauses into a different timestamp window.\n"
        "- Preserve names (e.g., Manoj, Yuvaraj, BNI, Instagram), numbers, and technical terms accurately.\n"
        "- Keep the exact `start_sec` and `end_sec` of every input phrase unchanged."
    )
    clauses_json = json.dumps(
        {"clips": [{"asset_id": clip.asset_id, "phrases": tight_clauses}]}, ensure_ascii=False, indent=2
    )
    user_prompt = (
        "Translate each short spoken micro-clause into an exact time-locked English subtitle:\n\n"
        f"```json\n{clauses_json}\n```"
    )
    try:
        with api_cost_context(stitched_transcript.project_id, "transcribe"):
            res = ai.generate_structured(
                system_prompt=sys_prompt,
                user_prompt=user_prompt,
                response_model=_BatchTranslationResponse,
                model=settings.gemini_model_transcribe,
                max_retries=2,
            )
        if res.clips and res.clips[0].phrases:
            item0 = res.clips[0]
            # Guarantee exact input timestamps are preserved 1:1 if counts match
            aligned_spans: list[TranslatedSegmentSpan] = []
            if len(item0.phrases) == len(tight_clauses):
                for orig_c, tr_sp in zip(tight_clauses, item0.phrases, strict=False):
                    en_val = (tr_sp.english_text or "").strip() or _offline_clause_gloss(orig_c["text"])
                    aligned_spans.append(
                        TranslatedSegmentSpan(
                            start_sec=orig_c["start_sec"],
                            end_sec=orig_c["end_sec"],
                            text=orig_c["text"],
                            english_text=en_val,
                        )
                    )
            else:
                aligned_spans = item0.phrases
            saved_item = item0.model_copy(update={"phrases": aligned_spans})
            cache_file.write_text(
                json.dumps(saved_item.model_dump(mode="json"), ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            return stitched_transcript.model_copy(
                update={
                    "clips": [
                        clip.model_copy(
                            update={
                                "language": saved_item.detected_language or clip.language,
                                "english_translation": saved_item.english_translation,
                                "translated_segments": aligned_spans,
                            }
                        )
                    ]
                }
            )
    except Exception:  # noqa: BLE001
        pass

    # Deterministic fallback if live API call encountered an error
    fallback_spans = [
        TranslatedSegmentSpan(
            start_sec=c_item["start_sec"],
            end_sec=c_item["end_sec"],
            text=c_item["text"],
            english_text=_offline_clause_gloss(c_item["text"]),
        )
        for c_item in tight_clauses
    ]
    return stitched_transcript.model_copy(
        update={
            "clips": [
                clip.model_copy(
                    update={
                        "english_translation": " ".join(s.english_text for s in fallback_spans),
                        "translated_segments": fallback_spans,
                    }
                )
            ]
        }
    )


def ensure_bilingual_transcript(
    transcript: TranscriptDocument,
    *,
    provider: AIProvider | None = None,
    storage_root: Path | None = None,
) -> TranscriptDocument:
    """Ensure every Tamil/Hindi/Tanglish/Hinglish clip has accurate timestamp-aligned English translations (cached)."""
    settings = get_settings()
    needs = [c for c in transcript.clips if clip_needs_bilingual_translation(c)]
    if not needs:
        return transcript

    ai = provider or get_ai_provider()
    # In Mock mode, attach deterministic English glosses at zero cost
    if ai.__class__.__name__ == "MockAIProvider" or settings.ai_provider.lower() == "mock":
        updated_clips: list[ClipTranscript] = []
        for c in transcript.clips:
            if clip_needs_bilingual_translation(c):
                raw_phrases = _group_words_into_phrases(c)
                spans = [
                    TranslatedSegmentSpan(
                        start_sec=p["start_sec"],
                        end_sec=p["end_sec"],
                        text=p["text"],
                        english_text=p["text"],
                    )
                    for p in raw_phrases
                ]
                full_en = " ".join(p["text"] for p in raw_phrases)
                updated_clips.append(
                    c.model_copy(update={"english_translation": full_en, "translated_segments": spans})
                )
            else:
                updated_clips.append(c)
        return transcript.model_copy(update={"clips": updated_clips})

    storage = StorageManager(root=storage_root)
    tr_dir = storage.transcripts_dir(transcript.project_id)
    fingerprint = hashlib.md5(
        json.dumps([(c.asset_id, len(c.words), c.duration_sec) for c in needs]).encode("utf-8")
    ).hexdigest()[:12]
    cache_file = tr_dir / f"bilingual_enrichment_{fingerprint}.json"

    if cache_file.is_file():
        try:
            cached_data = json.loads(cache_file.read_text(encoding="utf-8"))
            parsed = _BatchTranslationResponse.model_validate(cached_data)
            by_id = {item.asset_id: item for item in parsed.clips}
            merged = [
                c.model_copy(
                    update={
                        "language": by_id[c.asset_id].detected_language or c.language,
                        "english_translation": by_id[c.asset_id].english_translation,
                        "translated_segments": by_id[c.asset_id].phrases,
                    }
                )
                if c.asset_id in by_id
                else c
                for c in transcript.clips
            ]
            return transcript.model_copy(update={"clips": merged})
        except Exception:  # noqa: BLE001
            pass

    batch_input = [
        {
            "asset_id": c.asset_id,
            "current_language_tag": c.language,
            "phrases": _group_words_into_phrases(c),
        }
        for c in needs
    ]

    sys_prompt = (
        "You are an expert bilingual Indian-language & English script translator for video editing "
        "(fluent in Tamil, Tanglish, Hindi, Hinglish, Telugu, Malayalam, Kannada, and English). "
        "Translate every timestamped phrase accurately into clear, natural English (`english_text`) while preserving:\n"
        "1. Every numbered or implicit list item (e.g., when 3 points/types are discussed and Point 1 omits 'first'),\n"
        "2. Technical terms, numbers, prices, distances, and comparisons,\n"
        "3. Exact `start_sec` and `end_sec` timestamps.\n"
        "Mark conversational filler/throat-clearing phrases clearly so the editor separates fluff from core content."
    )
    user_prompt = (
        "Translate each clip's timestamped phrases into accurate English (`english_text` + `english_translation`):\n\n"
        f"```json\n{json.dumps({'clips': batch_input}, ensure_ascii=False, indent=2)}\n```"
    )

    try:
        with api_cost_context(transcript.project_id, "transcribe"):
            res = ai.generate_structured(
                system_prompt=sys_prompt,
                user_prompt=user_prompt,
                response_model=_BatchTranslationResponse,
                model=settings.gemini_model_transcribe,
                max_retries=2,
            )
        cache_file.write_text(
            json.dumps(res.model_dump(mode="json"), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        by_id = {item.asset_id: item for item in res.clips}
        merged = [
            c.model_copy(
                update={
                    "language": by_id[c.asset_id].detected_language or c.language,
                    "english_translation": by_id[c.asset_id].english_translation,
                    "translated_segments": by_id[c.asset_id].phrases,
                }
            )
            if c.asset_id in by_id
            else c
            for c in transcript.clips
        ]
        return transcript.model_copy(update={"clips": merged})
    except Exception:  # noqa: BLE001
        return transcript


def _content_tokens(seg: ScriptSegment) -> set[str]:
    source = (seg.english_translation or seg.text or "").lower()
    raw = [
        re.sub(r"[.,!?;:\"'()\[\]{}…–—।॥/\\]+", "", t)
        for t in source.split()
        if t.strip()
    ]
    cleaned = {t for t in raw if len(t) >= 3 and t not in _EN_STOPWORDS}
    return cleaned


def deduplicate_repetitive_segments(segments: list[ScriptSegment]) -> list[ScriptSegment]:
    """Merge near-identical repetitive segments so an A-roll cut never repeats the exact same point twice."""
    if len(segments) <= 1:
        return segments

    kept: list[ScriptSegment] = []
    for seg in segments:
        if not seg.included:
            kept.append(seg)
            continue

        toks = _content_tokens(seg)
        merged_into_idx: int | None = None
        if len(toks) >= 4:
            for prev_idx, prev in enumerate(kept):
                if not prev.included:
                    continue
                prev_toks = _content_tokens(prev)
                if len(prev_toks) < 4:
                    continue
                union = toks | prev_toks
                if not union:
                    continue
                jaccard = len(toks & prev_toks) / float(len(union))
                smaller_overlap = len(toks & prev_toks) / float(min(len(toks), len(prev_toks)))
                # Distinguish true semantic repetition from distinct numbered points (e.g. Point 1 vs Point 2)
                nums_curr = set(re.findall(r"\d+", f"{seg.text} {seg.english_translation}"))
                nums_prev = set(re.findall(r"\d+", f"{prev.text} {prev.english_translation}"))
                if nums_curr != nums_prev and (nums_curr or nums_prev):
                    continue
                if jaccard >= 0.75 or smaller_overlap >= 0.88:
                    merged_into_idx = prev_idx
                    break

        if merged_into_idx is not None:
            target = kept[merged_into_idx]
            existing_take_ids = {t.take_id for t in target.takes}
            extra_takes = []
            for t in seg.takes:
                tid = t.take_id if t.take_id not in existing_take_ids else f"{t.take_id}_dup"
                extra_takes.append(
                    t.model_copy(
                        update={
                            "take_id": tid,
                            "rank": len(target.takes) + len(extra_takes) + 1,
                            "reason": t.reason or "Merged repetitive take of the same point",
                        }
                    )
                )
            kept[merged_into_idx] = target.model_copy(update={"takes": [*target.takes, *extra_takes]})
        else:
            kept.append(seg)

    return [s.model_copy(update={"order": idx}) for idx, s in enumerate(kept)]
