"""Smart Thanglish / English Keyword-Only Subtitle & On-Screen Text Curator.

Ensures subtitles and motion-graphic cards ONLY display clean, important English or Thanglish words—
stripping repetitive crutch words (`pathingana`, `vandhu`, `ungaluku`, `matlab`, `um`, `uh`, etc.)
and cleanly transliterating Tamil/Devanagari script into readable Latin Thanglish/Hinglish when needed.
"""

from __future__ import annotations

import re
from typing import Any

from app.schemas.transcript import TranscriptDocument

# Conversational filler, hesitation sounds, and low-value crutch words to strip from subtitles
SUBTITLE_SKIP_WORDS = {
    # Vocal noises & fillers
    "um",
    "uh",
    "uhh",
    "umm",
    "erm",
    "er",
    "hmm",
    "hm",
    "ah",
    "ahh",
    "mm",
    "mmm",
    "oh",
    # English conversational fluff
    "basically",
    "actually",
    "literally",
    "honestly",
    # Thanglish / Tamil conversational crutch words (don't add visual meaning on screen!)
    "pathingana",
    "paathingana",
    "pathengana",
    "pathi",
    "ungaluku",
    "ungalukku",
    "ungalukkum",
    "vandhu",
    "vanthu",
    "apdi",
    "apdina",
    "apadingra",
    "apadingreengalukkum",
    "appadina",
    "adhavadhu",
    "athavathu",
    "ippa",
    "ippo",
    "indha",
    "intha",
    "andha",
    "antha",
    "namma",
    "namakku",
    "nammalukku",
    "namaluku",
    "saringala",
    "okva",
    "la",
    "na",
    "nu",
    # Hinglish / Hindi conversational crutch words
    "matlab",
    "dekhiye",
    "dekho",
    "dosto",
    "toh",
    "aur",
    "bhi",
    "wala",
    "wali",
}

_ENGLISH_LIGHT_STOPWORDS = {
    "the",
    "a",
    "an",
    "is",
    "are",
    "was",
    "were",
    "am",
    "be",
    "been",
    "being",
    "that",
    "which",
    "there",
    "their",
    "they",
    "them",
    "you",
    "your",
    "our",
    "just",
    "very",
    "really",
    "also",
    "of",
    "in",
    "to",
    "for",
    "with",
    "on",
    "at",
    "by",
    "from",
    "into",
    "as",
}

# Tamil Unicode (\u0B80-\u0BFF) -> Clean Readable Thanglish Phonetic Map
_TAMIL_INDEPENDENT_VOWELS = {
    "அ": "a",
    "ஆ": "aa",
    "இ": "i",
    "ஈ": "ee",
    "உ": "u",
    "ஊ": "oo",
    "எ": "e",
    "ஏ": "ae",
    "ஐ": "ai",
    "ஒ": "o",
    "ஓ": "oh",
    "ஔ": "au",
    "ஃ": "k",
}

_TAMIL_CONSONANTS = {
    "க": "k",
    "ங": "ng",
    "ச": "s",
    "ஞ": "nj",
    "ட": "t",
    "ண": "n",
    "த": "th",
    "ந": "n",
    "ப": "p",
    "ம": "m",
    "ய": "y",
    "ர": "r",
    "ல": "l",
    "வ": "v",
    "ழ": "zh",
    "ள": "l",
    "ற": "r",
    "ன": "n",
    "ஜ": "j",
    "ஷ": "sh",
    "ஸ": "s",
    "ஹ": "h",
}

_TAMIL_VOWEL_SIGNS = {
    "ா": "aa",
    "ி": "i",
    "ீ": "ee",
    "ு": "u",
    "ூ": "oo",
    "ெ": "e",
    "ே": "ae",
    "ை": "ai",
    "ொ": "o",
    "ோ": "o",
    "ௌ": "au",
}
_TAMIL_PULLI = "்"

# Common Tamil loanword / frequent-word overrides for ultra-clean natural Thanglish spelling
_COMMON_TAMIL_WORD_OVERRIDES = {
    "பேட்டரி": "Battery",
    "எலக்ட்ரிக்கல்": "EV",
    "எலக்ட்ரிக்": "Electric",
    "லெட்": "Lead",
    "ஆசிட்": "Acid",
    "டியூப்லர்": "Tubular",
    "லித்தியம்": "Lithium",
    "அயன்": "Ion",
    "இந்தியால": "India",
    "இந்தியா": "India",
    "மூணு": "3",
    "ரெண்டு": "2",
    "ரெண்டாவது": "2nd",
    "மூணாவது": "3rd",
    "முதல்": "1st",
    "முதல்ல": "1st",
    "சைக்கிள்": "Cycles",
    "பட்ஜெட்": "Budget",
    "விலை": "Price",
    "கம்மி": "Low",
    "அதிகம்": "High",
    "வெயில்": "Heat",
    "லைஃப்": "Life",
    "இயர்ஸ்": "Years",
    "கிலோமீட்டர்ஸ்": "KM",
    "கிலோமீட்டர்": "KM",
    "ஸ்கூல்": "School",
    "பெட்ரோல்": "Petrol",
    "வீடியோ": "Video",
    "சேனலை": "Channel",
    "சப்ஸ்கிரைப்": "Subscribe",
    "ஃபாலோ": "Follow",
}

# Basic Devanagari (\u0900-\u097F) -> Clean Hinglish Phonetic Map (including nukta & Hindi Danda)
_DEVANAGARI_CONSONANTS = {
    "क": "k",
    "ख": "kh",
    "ग": "g",
    "घ": "gh",
    "च": "ch",
    "छ": "chh",
    "ज": "j",
    "झ": "jh",
    "ट": "t",
    "ठ": "th",
    "ड": "d",
    "ढ": "dh",
    "ड़": "r",
    "ढ़": "rh",
    "ण": "n",
    "त": "t",
    "थ": "th",
    "द": "d",
    "ध": "dh",
    "न": "n",
    "प": "p",
    "फ": "f",
    "ब": "b",
    "भ": "bh",
    "म": "m",
    "य": "y",
    "र": "r",
    "ल": "l",
    "व": "v",
    "श": "sh",
    "ष": "sh",
    "स": "s",
    "ह": "h",
}
_DEVANAGARI_NUKTA_MAP = {
    "क": "q",
    "ख": "kh",
    "ग": "gh",
    "ज": "z",
    "ड": "r",
    "ढ": "rh",
    "फ": "f",
}
_DEVANAGARI_NUKTA = "़"
_DEVANAGARI_VOWELS = {
    "अ": "a",
    "आ": "aa",
    "इ": "i",
    "ई": "ee",
    "उ": "u",
    "ऊ": "oo",
    "ऋ": "ri",
    "ए": "e",
    "ऐ": "ai",
    "ओ": "o",
    "औ": "au",
}
_DEVANAGARI_SIGNS = {
    "ा": "aa",
    "ि": "i",
    "ी": "ee",
    "ु": "u",
    "ू": "oo",
    "ृ": "ri",
    "ॅ": "e",
    "ॉ": "o",
    "े": "e",
    "ै": "ai",
    "ो": "o",
    "ौ": "au",
    "ं": "n",
    "ँ": "n",
    "ः": "h",
}
_DEVANAGARI_HALANT = "्"

# Common Hindi word overrides for natural, crisp Hinglish spelling
_COMMON_HINDI_WORD_OVERRIDES = {
    "मैं": "main",
    "है": "hai",
    "हैं": "hain",
    "नहीं": "nahi",
    "क्या": "kya",
    "और": "aur",
    "भी": "bhi",
    "लिए": "liye",
    "बहुत": "bahut",
    "अच्छा": "achha",
    "दोस्तों": "dosto",
    "वीडियो": "video",
    "प्रोडक्ट": "product",
    "मार्केटिंग": "marketing",
    "बिजनेस": "business",
    "बिज़नेस": "business",
    "कंपनी": "company",
    "तरीका": "tareeka",
    "समझ": "samajh",
    "ज़्यादा": "zyada",
    "ज्यादा": "zyada",
    "फ़ायदा": "fayda",
    "फायदा": "fayda",
    "पैसा": "paisa",
    "पैसे": "paise",
    "रुपये": "rupaye",
    "परिवार": "parivaar",
    "जन्मदिन": "janmadin",
    "बर्थडे": "birthday",
    "गाड़ी": "gaadi",
}


def transliterate_word_to_phonetic_latin(word: str) -> str:
    """Convert any Tamil or Hindi Unicode token into pure phonetic Latin (Thanglish / Hinglish) matching speech."""
    stripped = re.sub(
        r"^[^\w\u0900-\u097F\u0B80-\u0BFF]+|[^\w\u0900-\u097F\u0B80-\u0BFF]+$",
        "",
        word,
        flags=re.UNICODE,
    )
    if not stripped:
        return ""
    punct_suffix = ""
    raw_rstrip = word.rstrip()
    if raw_rstrip.endswith(("।", "॥")):
        punct_suffix = "."
    elif raw_rstrip.endswith((".", "!", "?", ",")):
        punct_suffix = raw_rstrip[-1]

    stripped = stripped.rstrip("।॥")
    if not stripped:
        return ""
    if stripped in _COMMON_HINDI_WORD_OVERRIDES:
        return _COMMON_HINDI_WORD_OVERRIDES[stripped] + punct_suffix

    if all(ord(ch) < 128 for ch in stripped):
        return stripped + punct_suffix

    out: list[str] = []
    i = 0
    n = len(stripped)
    while i < n:
        ch = stripped[i]
        if ord(ch) < 128:
            out.append(ch)
            i += 1
            continue
        if ch in _TAMIL_INDEPENDENT_VOWELS:
            out.append(_TAMIL_INDEPENDENT_VOWELS[ch])
            i += 1
            continue
        if ch in _TAMIL_CONSONANTS:
            base = _TAMIL_CONSONANTS[ch]
            if i + 1 < n and stripped[i + 1] == _TAMIL_PULLI:
                out.append(base)
                i += 2
            elif i + 1 < n and stripped[i + 1] in _TAMIL_VOWEL_SIGNS:
                out.append(base + _TAMIL_VOWEL_SIGNS[stripped[i + 1]])
                i += 2
            else:
                out.append(base + "a")
                i += 1
            continue
        if ch in _DEVANAGARI_VOWELS:
            out.append(_DEVANAGARI_VOWELS[ch])
            i += 1
            continue
        if ch in _DEVANAGARI_CONSONANTS:
            base = _DEVANAGARI_CONSONANTS[ch]
            nxt_idx = i + 1
            if nxt_idx < n and stripped[nxt_idx] == _DEVANAGARI_NUKTA:
                base = _DEVANAGARI_NUKTA_MAP.get(ch, base)
                nxt_idx += 1
            if nxt_idx < n and stripped[nxt_idx] == _DEVANAGARI_HALANT:
                out.append(base)
                i = nxt_idx + 1
            elif nxt_idx < n and stripped[nxt_idx] in _DEVANAGARI_SIGNS:
                out.append(base + _DEVANAGARI_SIGNS[stripped[nxt_idx]])
                i = nxt_idx + 1
            else:
                out.append(base + ("a" if nxt_idx < n else ""))
                i = nxt_idx
            continue
        if ch in _DEVANAGARI_SIGNS:
            out.append(_DEVANAGARI_SIGNS[ch])
        i += 1

    res = "".join(out).strip()
    res = res.replace("ngk", "ng").replace("thth", "th").replace("njs", "nj")
    return (res + punct_suffix) if res else word.strip()


def transliterate_word_to_latin(word: str) -> str:
    """Convert any Tamil or Hindi Unicode token into clean readable Thanglish / English."""
    stripped = re.sub(
        r"^[^\w\u0900-\u097F\u0B80-\u0BFF]+|[^\w\u0900-\u097F\u0B80-\u0BFF]+$",
        "",
        word,
        flags=re.UNICODE,
    )
    if not stripped:
        return ""
    stripped = stripped.rstrip("।॥")
    if not stripped:
        return ""
    if stripped in _COMMON_HINDI_WORD_OVERRIDES:
        return _COMMON_HINDI_WORD_OVERRIDES[stripped]
    if stripped in _COMMON_TAMIL_WORD_OVERRIDES:
        return _COMMON_TAMIL_WORD_OVERRIDES[stripped]
    for k, v in _COMMON_TAMIL_WORD_OVERRIDES.items():
        if stripped.startswith(k) and len(stripped) <= len(k) + 4:
            return v

    # Fast path if already pure ASCII
    if all(ord(ch) < 128 for ch in stripped):
        return word.strip()

    out: list[str] = []
    i = 0
    n = len(stripped)
    while i < n:
        ch = stripped[i]
        if ord(ch) < 128:
            out.append(ch)
            i += 1
            continue
        # Tamil block
        if ch in _TAMIL_INDEPENDENT_VOWELS:
            out.append(_TAMIL_INDEPENDENT_VOWELS[ch])
            i += 1
            continue
        if ch in _TAMIL_CONSONANTS:
            base = _TAMIL_CONSONANTS[ch]
            if i + 1 < n and stripped[i + 1] == _TAMIL_PULLI:
                out.append(base)
                i += 2
            elif i + 1 < n and stripped[i + 1] in _TAMIL_VOWEL_SIGNS:
                out.append(base + _TAMIL_VOWEL_SIGNS[stripped[i + 1]])
                i += 2
            else:
                out.append(base + "a")
                i += 1
            continue
        # Devanagari block
        if ch in _DEVANAGARI_VOWELS:
            out.append(_DEVANAGARI_VOWELS[ch])
            i += 1
            continue
        if ch in _DEVANAGARI_CONSONANTS:
            base = _DEVANAGARI_CONSONANTS[ch]
            nxt_idx = i + 1
            if nxt_idx < n and stripped[nxt_idx] == _DEVANAGARI_NUKTA:
                base = _DEVANAGARI_NUKTA_MAP.get(ch, base)
                nxt_idx += 1
            if nxt_idx < n and stripped[nxt_idx] == _DEVANAGARI_HALANT:
                out.append(base)
                i = nxt_idx + 1
            elif nxt_idx < n and stripped[nxt_idx] in _DEVANAGARI_SIGNS:
                out.append(base + _DEVANAGARI_SIGNS[stripped[nxt_idx]])
                i = nxt_idx + 1
            else:
                out.append(base + ("a" if nxt_idx < n else ""))
                i = nxt_idx
            continue
        if ch in _DEVANAGARI_SIGNS:
            out.append(_DEVANAGARI_SIGNS[ch])
        i += 1

    res = "".join(out).strip()
    res = res.replace("ngk", "ng").replace("thth", "th").replace("njs", "nj")
    return res or word.strip()


def _canonical_crutch_key(norm: str) -> str:
    s = norm.replace("aa", "a").replace("ee", "i").replace("oo", "u")
    return re.sub(r"([a-z])\1+", r"\1", s)


_CANONICAL_SKIP_KEYS = {_canonical_crutch_key(w) for w in SUBTITLE_SKIP_WORDS if len(w) >= 5}


def is_skip_or_crutch_word(latin_token: str) -> bool:
    norm = re.sub(r"[^a-z0-9]", "", latin_token.lower())
    if not norm:
        return True
    if norm.isdigit() or norm in ("i", "a"):
        return False
    if len(norm) <= 1:
        return True
    if norm in SUBTITLE_SKIP_WORDS:
        return True
    from app.services.aroll_crisp_cleaner import is_crisp_filler_token

    if norm != "am" and is_crisp_filler_token(norm):
        return True
    if len(norm) >= 5 and _canonical_crutch_key(norm) in _CANONICAL_SKIP_KEYS:
        return True
    return False


def sanitize_onscreen_text(text: str, *, max_words: int = 7) -> str:
    """Ensure any motion-graphic title, checklist item, or callout is crisp English/Thanglish without filler."""
    if not text:
        return ""
    raw_tokens = text.split()
    kept: list[str] = []
    prev_norm = ""
    for tok in raw_tokens:
        lat = transliterate_word_to_latin(tok)
        norm = re.sub(r"[^a-z0-9]", "", lat.lower())
        if not norm:
            continue
        if is_skip_or_crutch_word(lat) or norm == prev_norm:
            continue
        kept.append(lat)
        prev_norm = norm
        if len(kept) >= max_words:
            break
    return " ".join(kept)


def extract_important_english_words(phrase: str, *, max_words: int = 4) -> list[str]:
    """Distill an English translated phrase down to its 2–4 punchiest content keywords/numbers."""
    tokens = [re.sub(r"^[^\w$₹%+.-]+|[^\w%+.-]+$", "", t) for t in phrase.split()]
    tokens = [t for t in tokens if t]
    important: list[str] = []
    prev_low = ""
    for tok in tokens:
        low = tok.lower()
        if low in SUBTITLE_SKIP_WORDS or low in _ENGLISH_LIGHT_STOPWORDS or low == prev_low:
            continue
        if len(low) <= 2 and not any(c.isdigit() for c in low) and low not in ("ev", "ai", "3d", "km", "ac", "dc"):
            continue
        important.append(tok)
        prev_low = low
    if not important and tokens:
        important = tokens[:3]
    return important[:max_words]


_COMMON_ENGLISH_SPELLING_FIXES = {
    "i": "I",
    "im": "I'm",
    "ive": "I've",
    "id": "I'd",
    "ill": "I'll",
    "dont": "don't",
    "cant": "can't",
    "wont": "won't",
    "isnt": "isn't",
    "arent": "aren't",
    "wasnt": "wasn't",
    "doesnt": "doesn't",
    "didnt": "didn't",
    "thats": "that's",
    "whats": "what's",
    "heres": "here's",
    "theres": "there's",
    "youre": "you're",
    "theyre": "they're",
    "weve": "we've",
    "gonna": "going to",
    "wanna": "want to",
    "gotta": "got to",
    "kinda": "kind of",
    "sorta": "sort of",
    "cuz": "because",
    "cos": "because",
    "thru": "through",
    "u": "you",
    "ur": "your",
    "pls": "please",
    "plz": "please",
    "yr": "year",
    "yrs": "years",
    "mins": "minutes",
    "secs": "seconds",
}

_SIMPLE_WORD_REPLACEMENTS = {
    "utilization": "use",
    "utilize": "use",
    "approximately": "about",
    "economical": "low cost",
    "affordable": "low cost",
    "longevity": "long life",
    "durability": "strong",
    "maintenance": "care",
    "temperature": "heat",
    "thermal": "heat",
    "performance": "power",
    "efficiency": "smart power",
    "comparison": "vs",
    "advantage": "win",
    "disadvantage": "problem",
    "expensive": "high cost",
    "categories": "types",
    "variants": "types",
}


def clean_english_word_spelling(token: str) -> str:
    """Fix common ASR spelling/apostrophe mistakes and strip stray symbols while keeping punctuation."""
    raw = token.strip()
    if not raw:
        return ""
    lead_m = re.match(r"^(['\"($₹+-]*)(.*?)([.,!?:;'\")%+-]*)$", raw)
    if not lead_m:
        return raw
    prefix, core, suffix = lead_m.group(1), lead_m.group(2), lead_m.group(3)
    if not core:
        return ""
    low = core.lower()
    if low in _COMMON_ENGLISH_SPELLING_FIXES:
        fixed = _COMMON_ENGLISH_SPELLING_FIXES[low]
        if core[0].isupper() and fixed[0].islower():
            fixed = fixed[0].upper() + fixed[1:]
        return f"{prefix}{fixed}{suffix}"
    return f"{prefix}{core}{suffix}"


def simplify_for_five_year_old(text: str, *, max_words: int = 3) -> str:
    """Distill any graphic headline down to 1–3 crystal-clear, everyday English words a 5-year-old understands."""
    if not text:
        return ""
    cleaned = sanitize_onscreen_text(text, max_words=max_words + 4)
    tokens: list[str] = []
    for raw_tok in cleaned.split():
        core = re.sub(r"[^\w%$₹+#-]", "", raw_tok)
        if not core:
            continue
        low = core.lower()
        if low in _ENGLISH_LIGHT_STOPWORDS or is_skip_or_crutch_word(low):
            continue
        mapped = _SIMPLE_WORD_REPLACEMENTS.get(low, core)
        for sub in mapped.split():
            if len(tokens) < max_words:
                tokens.append(sub)
        if len(tokens) >= max_words:
            break
    if not tokens and cleaned:
        tokens = cleaned.split()[:max_words]
    return " ".join(tokens).upper()


def _rebalance_pages(raw_pages: list[list[dict[str, Any]]], min_words: int, max_words: int) -> list[dict[str, Any]]:
    """Merge tiny orphan pages across tight (<0.42s) gaps, NEVER crossing terminal punctuation (. ! ?)."""
    merged_pages: list[list[dict[str, Any]]] = []
    for pg in raw_pages:
        if not pg:
            continue
        prev_ends_sent = bool(
            merged_pages and merged_pages[-1][-1]["text"].rstrip().endswith((".", "!", "?", "।", "॥"))
        )
        if (
            merged_pages
            and not prev_ends_sent
            and len(pg) < min_words
            and (pg[0]["start_sec"] - merged_pages[-1][-1]["end_sec"]) <= 0.42
        ):
            combined = merged_pages[-1] + pg
            if len(combined) <= max_words:
                merged_pages[-1] = combined
                continue
            if len(combined) >= min_words * 2:
                mid = len(combined) // 2
                merged_pages[-1] = combined[:mid]
                merged_pages.append(combined[mid:])
                continue
        merged_pages.append(pg)

    first_ends_sent = bool(merged_pages and merged_pages[0][-1]["text"].rstrip().endswith((".", "!", "?", "।", "॥")))
    if (
        len(merged_pages) >= 2
        and not first_ends_sent
        and len(merged_pages[0]) < min_words
        and (merged_pages[1][0]["start_sec"] - merged_pages[0][-1]["end_sec"]) <= 0.42
    ):
        comb0 = merged_pages[0] + merged_pages[1]
        if len(comb0) <= max_words:
            merged_pages[1] = comb0
            merged_pages.pop(0)
        elif len(comb0) >= min_words * 2:
            mid = len(comb0) // 2
            merged_pages[0] = comb0[:mid]
            merged_pages[1] = comb0[mid:]

    return [
        {
            "start_sec": pg[0]["start_sec"],
            "end_sec": pg[-1]["end_sec"],
            "words": pg,
        }
        for pg in merged_pages
        if pg
    ]


def build_spoken_phonetic_subtitle_pages(
    stitched_transcript: TranscriptDocument | None,
    *,
    min_words: int = 3,
    max_words: int = 7,
) -> list[dict[str, Any]]:
    """Build stationary 3–7 word Thanglish / Hinglish / spoken-word pages synced 1:1 to exact word timestamps."""
    if not stitched_transcript or not stitched_transcript.clips:
        return []
    clip = stitched_transcript.clips[0]
    from app.services.aroll_crisp_cleaner import is_crisp_filler_token

    word_stream: list[dict[str, Any]] = []
    for w_idx, w in enumerate(clip.words):
        raw_w = w.text.strip()
        if not raw_w:
            continue
        prev_raw = clip.words[w_idx - 1].text if w_idx > 0 else ""
        next_raw = clip.words[w_idx + 1].text if w_idx + 1 < len(clip.words) else ""
        if is_crisp_filler_token(raw_w, prev_text=prev_raw, next_text=next_raw):
            continue
        phon = transliterate_word_to_phonetic_latin(raw_w)
        norm = re.sub(r"[^a-z0-9]", "", phon.lower())
        if not norm or is_crisp_filler_token(phon, prev_text=prev_raw, next_text=next_raw):
            continue
        if all(ord(c) < 128 for c in raw_w):
            phon = clean_english_word_spelling(phon)
        word_stream.append(
            {
                "text": phon,
                "start_sec": round(float(w.start_sec), 3),
                "end_sec": round(max(float(w.start_sec) + 0.04, float(w.end_sec)), 3),
            }
        )

    if not word_stream:
        return []

    for idx, item in enumerate(word_stream):
        if idx == 0 or word_stream[idx - 1]["text"].endswith((".", "!", "?")):
            txt = item["text"]
            if txt and txt[0].islower():
                item["text"] = txt[0].upper() + txt[1:]

    raw_pages: list[list[dict[str, Any]]] = []
    buf: list[dict[str, Any]] = []
    for idx, wd in enumerate(word_stream):
        buf.append(wd)
        if idx == len(word_stream) - 1:
            raw_pages.append(buf)
            break
        nxt = word_stream[idx + 1]
        gap = nxt["start_sec"] - wd["end_sec"]
        page_dur = wd["end_sec"] - buf[0]["start_sec"]
        ends_clause = wd["text"].endswith((".", "!", "?", ",", ";", ":", "—"))
        if len(buf) >= max_words:
            raw_pages.append(buf)
            buf = []
        elif len(buf) >= min_words and (gap >= 0.34 or ends_clause or page_dur >= 2.3):
            raw_pages.append(buf)
            buf = []

    return _rebalance_pages(raw_pages, min_words=min_words, max_words=max_words)


def build_english_subtitle_pages(
    stitched_transcript: TranscriptDocument | None,
    *,
    min_words: int = 3,
    max_words: int = 7,
) -> list[dict[str, Any]]:
    """Group transcript into locked, stable 3-to-7-word pure-English broadcast subtitle pages.

    - Locks every translated spoken micro-clause strictly inside its `[sp.start_sec, sp.end_sec]` speech window
      so non-English (Tamil/Hindi/Tanglish) subtitles never drift ahead of or behind the speaker.
    - Never outputs phonetic Indic letter-soup (`paatheenganna`) in English mode.
    """
    if not stitched_transcript or not stitched_transcript.clips:
        return []
    clip = stitched_transcript.clips[0]

    _MID_SENTENCE_LOWER = {
        "and",
        "or",
        "but",
        "so",
        "for",
        "to",
        "of",
        "in",
        "on",
        "at",
        "by",
        "from",
        "with",
        "a",
        "an",
        "the",
        "get",
        "gets",
        "each",
        "your",
        "our",
        "their",
        "his",
        "her",
        "its",
        "this",
        "that",
        "these",
        "those",
        "different",
        "including",
        "depending",
        "using",
        "because",
        "when",
        "where",
        "which",
        "who",
        "what",
        "how",
        "will",
        "can",
        "are",
        "is",
        "was",
        "were",
    }

    if clip.translated_segments:
        clause_pages: list[list[dict[str, Any]]] = []
        prev_ended_sentence = True
        for sp in clip.translated_segments:
            en_sent = (sp.english_text or "").strip()
            if not en_sent:
                cand = (sp.text or "").strip()
                if cand and all(ord(c) < 128 for c in cand):
                    en_sent = cand
            if not en_sent:
                continue
            from app.services.aroll_crisp_cleaner import is_crisp_filler_token

            raw_toks = [clean_english_word_spelling(t) for t in en_sent.split()]
            expanded: list[str] = []
            for rt in raw_toks:
                for sub_t in rt.split():
                    norm_t = re.sub(r"[^a-z0-9]", "", sub_t.lower())
                    if not norm_t or is_crisp_filler_token(sub_t, prev_text=expanded[-1] if expanded else ""):
                        continue
                    expanded.append(sub_t)
            if not expanded:
                continue
            first_core = re.sub(r"[^a-zA-Z]", "", expanded[0])
            if prev_ended_sentence:
                if expanded[0][0].islower():
                    expanded[0] = expanded[0][0].upper() + expanded[0][1:]
            elif first_core.lower() in _MID_SENTENCE_LOWER and expanded[0][0].isupper() and not expanded[0].isupper():
                expanded[0] = expanded[0][0].lower() + expanded[0][1:]
            prev_ended_sentence = expanded[-1].rstrip().endswith((".", "!", "?"))

            clause_spoken = [
                w for w in clip.words if (w.end_sec >= sp.start_sec - 0.04 and w.start_sec <= sp.end_sec + 0.04)
            ]
            c_start = (
                max(sp.start_sec, clause_spoken[0].start_sec)
                if (clause_spoken and abs(clause_spoken[0].start_sec - sp.start_sec) <= 0.35)
                else sp.start_sec
            )
            c_end = max(
                c_start + 0.16,
                clause_spoken[-1].end_sec
                if (clause_spoken and abs(sp.end_sec - clause_spoken[-1].end_sec) <= 0.35)
                else sp.end_sec,
            )
            dur = max(0.16, c_end - c_start)

            weights = [max(2, len(re.sub(r"[^\w]", "", tok))) for tok in expanded]
            total_w = float(sum(weights)) or 1.0
            cursor = c_start
            clause_words: list[dict[str, Any]] = []
            for tok, wt in zip(expanded, weights, strict=False):
                span_d = dur * (wt / total_w)
                ws = round(cursor, 3)
                we = round(min(c_end, cursor + span_d), 3)
                cursor += span_d
                clause_words.append({"text": tok, "start_sec": ws, "end_sec": max(ws + 0.04, we)})

            if len(clause_words) <= max_words:
                clause_pages.append(clause_words)
            else:
                idx_c = 0
                while idx_c < len(clause_words):
                    rem = len(clause_words) - idx_c
                    if rem <= max_words:
                        clause_pages.append(clause_words[idx_c:])
                        break
                    step = max(min_words, min(max_words, rem - min_words))
                    clause_pages.append(clause_words[idx_c : idx_c + step])
                    idx_c += step

        if clause_pages:
            # Drop stray 1-2 word trailing transition orphans ("So,", "Next,", "And,") at the very final 0.55s
            # right after a completed sentence so the final frame never flashes a clipped next-sentence opener!
            _TRAILING_ORPHANS = {"so", "next", "and", "but", "now", "then", "also", "okay", "ok", "well"}
            if len(clause_pages) >= 2:
                last_pg = clause_pages[-1]
                prev_pg = clause_pages[-2]
                prev_ended = bool(prev_pg) and prev_pg[-1]["text"].rstrip().endswith((".", "!", "?"))
                last_cores = [re.sub(r"[^a-zA-Z]", "", wd["text"]).lower() for wd in last_pg]
                if prev_ended and len(last_pg) <= 2 and all(c in _TRAILING_ORPHANS for c in last_cores if c):
                    clause_pages.pop()
            # Clean stray trailing dangling articles ("a...", "the...") left by micro-clause splits
            for pg_i in range(len(clause_pages) - 1):
                pg = clause_pages[pg_i]
                if len(pg) >= 3 and re.sub(r"[^a-zA-Z]", "", pg[-1]["text"]).lower() in ("a", "an", "the"):
                    if pg[-1]["text"].endswith("..."):
                        pg.pop()
            return _rebalance_pages(clause_pages, min_words=min_words, max_words=max_words)

    from app.services.aroll_crisp_cleaner import is_crisp_filler_token

    word_stream: list[dict[str, Any]] = []
    prev_norm = ""
    for w_idx, w in enumerate(clip.words):
        raw_w = w.text.strip()
        if not raw_w:
            continue
        prev_raw = clip.words[w_idx - 1].text if w_idx > 0 else ""
        next_raw = clip.words[w_idx + 1].text if w_idx + 1 < len(clip.words) else ""
        if is_crisp_filler_token(raw_w, prev_text=prev_raw, next_text=next_raw):
            continue
        stripped_uni = re.sub(
            r"^[^\w\u0900-\u097F\u0B80-\u0BFF]+|[^\w\u0900-\u097F\u0B80-\u0BFF]+$", "", raw_w
        ).rstrip("।॥")
        if any(ord(ch) > 127 for ch in stripped_uni):
            mapped_en = (
                _COMMON_HINDI_WORD_OVERRIDES.get(stripped_uni)
                or _COMMON_TAMIL_WORD_OVERRIDES.get(stripped_uni)
                or transliterate_word_to_phonetic_latin(stripped_uni)
            )
            if not mapped_en:
                continue
            tok_en = mapped_en
        else:
            if is_skip_or_crutch_word(raw_w):
                continue
            tok_en = clean_english_word_spelling(raw_w)
        for sub_t in tok_en.split():
            norm = re.sub(r"[^a-z0-9]", "", sub_t.lower())
            if (
                not norm
                or is_skip_or_crutch_word(sub_t)
                or is_crisp_filler_token(sub_t, prev_text=prev_raw, next_text=next_raw)
                or norm == prev_norm
            ):
                continue
            prev_norm = norm
            word_stream.append({"text": sub_t, "start_sec": w.start_sec, "end_sec": w.end_sec})

    if not word_stream:
        return []

    for idx, item in enumerate(word_stream):
        if idx == 0 or word_stream[idx - 1]["text"].endswith((".", "!", "?")):
            txt = item["text"]
            if txt and txt[0].islower():
                item["text"] = txt[0].upper() + txt[1:]

    raw_pages: list[list[dict[str, Any]]] = []
    buf: list[dict[str, Any]] = []
    for idx, wd in enumerate(word_stream):
        buf.append(wd)
        is_last = idx == len(word_stream) - 1
        if is_last:
            raw_pages.append(buf)
            break
        nxt = word_stream[idx + 1]
        gap = nxt["start_sec"] - wd["end_sec"]
        page_dur = wd["end_sec"] - buf[0]["start_sec"]
        ends_clause = wd["text"].endswith((".", "!", "?", ",", ";", ":", "—"))

        if len(buf) >= max_words:
            raw_pages.append(buf)
            buf = []
        elif len(buf) >= min_words and (gap >= 0.38 or ends_clause or page_dur >= 2.5):
            raw_pages.append(buf)
            buf = []

    return _rebalance_pages(raw_pages, min_words=min_words, max_words=max_words)


def get_locked_subtitle_page_at(
    stitched_transcript: TranscriptDocument | None,
    t_sec: float,
    *,
    min_words: int = 3,
    max_words: int = 7,
    subtitle_mode: str = "english_clause",
    cache: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Return the stationary 3-to-7-word subtitle page at `t_sec`, marking ONLY the pronounced word active."""
    mode_norm = "spoken_phonetic" if subtitle_mode == "spoken_phonetic" else "english_clause"
    cache_key = f"sub_pages_{mode_norm}_{min_words}_{max_words}"
    pages: list[dict[str, Any]] | None = cache.get(cache_key) if cache is not None else None
    if pages is None:
        if mode_norm == "spoken_phonetic":
            pages = build_spoken_phonetic_subtitle_pages(stitched_transcript, min_words=min_words, max_words=max_words)
        else:
            pages = build_english_subtitle_pages(stitched_transcript, min_words=min_words, max_words=max_words)
        if cache is not None:
            cache[cache_key] = pages
    if not pages:
        return []

    active_page: dict[str, Any] | None = None
    for pg in pages:
        if (pg["start_sec"] - 0.06) <= t_sec <= (pg["end_sec"] + 0.12):
            active_page = pg
            break
    if active_page is None:
        return []

    p_words = active_page["words"]
    best_i = 0
    best_dist = 999.0
    for i, wd in enumerate(p_words):
        if wd["start_sec"] <= t_sec <= wd["end_sec"]:
            best_i = i
            best_dist = 0.0
            break
        dist = min(abs(t_sec - wd["start_sec"]), abs(t_sec - wd["end_sec"]))
        if t_sec >= wd["start_sec"] and dist <= best_dist:
            best_i = i
            best_dist = dist
        elif dist < best_dist:
            best_i = i
            best_dist = dist

    return [
        {
            "text": wd["text"],
            "start_sec": wd["start_sec"],
            "end_sec": wd["end_sec"],
            "active": i == best_i,
        }
        for i, wd in enumerate(p_words)
    ]


def get_curated_caption_words_at(
    stitched_transcript: TranscriptDocument | None,
    t_sec: float,
    *,
    window_sec: float = 1.4,
    max_words: int = 7,
    subtitle_mode: str = "english_clause",
) -> list[dict[str, Any]]:
    """Return clean, stationary 3-to-7-word subtitle page at `t_sec` with active-word highlight."""
    eff_max = max(3, min(7, max_words if max_words >= 5 else 6))
    return get_locked_subtitle_page_at(
        stitched_transcript, t_sec, min_words=3, max_words=eff_max, subtitle_mode=subtitle_mode
    )


def build_curated_transcript_for_remotion(
    transcript: TranscriptDocument | None,
    *,
    subtitle_mode: str = "english_clause",
) -> TranscriptDocument | None:
    """Convert `stitched_transcript` into clean time-locked words for Remotion overlays."""
    if not transcript or not transcript.clips:
        return transcript
    from app.schemas.transcript import WordTimestamp

    clip = transcript.clips[0]
    if subtitle_mode == "spoken_phonetic":
        pages = build_spoken_phonetic_subtitle_pages(transcript, min_words=3, max_words=7)
    else:
        pages = build_english_subtitle_pages(transcript, min_words=3, max_words=7)
    new_words: list[WordTimestamp] = []
    idx = 0
    for pg in pages:
        for wd in pg["words"]:
            idx += 1
            new_words.append(
                WordTimestamp(
                    id=f"cur_{idx:04d}",
                    text=wd["text"],
                    start_sec=round(float(wd["start_sec"]), 3),
                    end_sec=round(max(float(wd["start_sec"]) + 0.04, float(wd["end_sec"])), 3),
                )
            )
    if not new_words:
        return transcript
    return transcript.model_copy(update={"clips": [clip.model_copy(update={"language": "en", "words": new_words})]})
