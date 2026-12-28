"""Ultra-Crisp Talking-Head A-Roll Cleaner with Visual Show-and-Tell & Background-Action Protection.

Removes vocal thinking sounds (`ahh`, `ammm`, `umm`, `ஆ`, `வந்துட்டு`), word stutters,
mispronunciation self-corrections (`36... 34 variations`, `within a second—that is, within a minute`),
and back-to-back repeated clauses inside long speaking takes — WHILE preserving any moment where
the speaker is visually showing something (laptop, product, object, pointing) or active motion is
happening in the background.
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from pydantic import BaseModel, Field

from app.schemas.transcript import ClipTranscript, WordTimestamp

# ---------------------------------------------------------------------------
# 1. Expanded Multilingual Vocal Filler / Thinking-Sound Dictionary
# ---------------------------------------------------------------------------

STRICT_FILLER_TOKENS = frozenset(
    {
        # English hesitation / thinking sounds
        "um",
        "umm",
        "ummm",
        "ummmm",
        "uh",
        "uhh",
        "uhhh",
        "uhhhh",
        "ah",
        "ahh",
        "ahhh",
        "ahhhh",
        "aa",
        "aaa",
        "aaaa",
        "amm",
        "ammm",
        "ammmm",
        "er",
        "err",
        "errr",
        "erm",
        "ermm",
        "ermmm",
        "hm",
        "hmm",
        "hmmm",
        "hmmmm",
        "mm",
        "mmm",
        "mmmm",
        "mhm",
        "eh",
        "ehh",
        "ehhh",
        "uh-huh",
        "uhhuh",
        "huh",
        # Tamil / Tanglish pure vocal hesitations & verbal thinking crutches
        "ம்",
        "ம்ம்",
        "ம்ம்ம்",
        "அம்",
        "அம்ம்",
        "அம்ம்ம்",
        "ஆ",
        "ஆஆ",
        "ஆஹ்",
        "ஆஹா",
        "ஓ",
        "ஏ",
        "ஹ்ம்",
        "ஹ்ம்ம்",
        "வந்துட்டு",
        "வந்துட்டே",
        "vandhuttu",
        "vanthuttu",
        "vandhutu",
        # Hindi / Hinglish pure vocal hesitations
        "अं",
        "अंऽ",
        "अम",
        "अम्म",
        "अम्म्म",
        "उम",
        "उम्म",
        "उम्म्म",
        "हम्म",
        "हम्म्म",
        "ह्म",
        "आ",
        "आआ",
        "आह",
        "आऽ",
        "ए",
        "एह",
        "ओह",
    }
)

_STRETCHED_HESITATION_RE = re.compile(
    r"^(?:a+h+|u+h+|u+m+|a+m{2,}|e+r+m*|h+m+|m{2,}|e+h+|o+h+m*)$",
    re.IGNORECASE,
)

# Correction bridge words in English, Hindi (Devanagari & Hinglish), and Tamil
_CORRECTION_BRIDGE_PHRASES = (
    # English
    ("that", "is"),
    ("i", "mean"),
    ("or", "rather"),
    ("no", "wait"),
    ("no", "no"),
    ("wait", "no"),
    ("sorry",),
    ("actually",),
    # Hindi (Devanagari)
    ("मेरा", "मतलब"),
    ("मतलब",),
    ("यानी",),
    ("नहीं", "नहीं"),
    ("सॉरी",),
    ("रुको",),
    ("एक", "सेकंड"),
    # Hinglish (Romanized Hindi)
    ("mera", "matlab"),
    ("matlab",),
    ("yaani",),
    ("nahi", "nahi"),
    ("ruko",),
    ("ek", "second"),
    # Tamil
    ("அதாவது",),
    ("இல்ல", "இல்ல"),
    ("சாரி",),
)

_NUMBER_TOKEN_RE = re.compile(r"^[₹$]?\d[\d,.]*[kKmMbB%]?$")


_PUNCT_STRIP_RE = re.compile(r"[\s.,!?;:\"'()\[\]{}…–—।॥/\\|<>~`@#$%^&*+=]+", re.UNICODE)


def _norm_tok(text: str) -> str:
    """Normalize token preserving Indic/Tamil/Devanagari combining marks (vowel signs & viramas!)."""
    return _PUNCT_STRIP_RE.sub("", (text or "").lower()).strip("_-'")


def is_crisp_filler_token(text: str, *, prev_text: str = "", next_text: str = "") -> bool:
    """Return True if `text` is a vocal thinking sound / hesitation filler safe to trim."""
    cleaned = _norm_tok(text)
    if not cleaned:
        return False
    if cleaned in STRICT_FILLER_TOKENS:
        return True
    if _STRETCHED_HESITATION_RE.match(cleaned):
        return True
    # Standalone `"am"` is a hesitation ONLY when NOT part of `"I am"` / `"who am"` / `"what am"`
    if cleaned == "am":
        prev_c = _norm_tok(prev_text)
        if prev_c not in ("i", "who", "what", "where", "how", "why", "here", "there"):
            # Require punctuation/pause-like standalone hesitation (not followed by verb/gerund)
            nxt_c = _norm_tok(next_text)
            if not nxt_c.endswith("ing") and nxt_c not in ("a", "an", "the", "not", "so", "very", "just", "going"):
                return True
    return False


# ---------------------------------------------------------------------------
# 2. Deterministic Stutter, Self-Correction & Repeated-Phrase Detector
# ---------------------------------------------------------------------------


def _tokens_similar(a: str, b: str) -> bool:
    """Check exact or mispronounced-prefix match (e.g. 'variat' -> 'variations', 'cost' -> 'cost')."""
    if not a or not b:
        return False
    if a == b:
        return True
    if len(a) >= 3 and len(b) >= 3 and (a.startswith(b[:4]) or b.startswith(a[:4])):
        # High character overlap ratio (handles slight mispronunciations)
        shorter, longer = (a, b) if len(a) <= len(b) else (b, a)
        if len(shorter) / float(len(longer)) >= 0.60:
            return True
    return False


def detect_disfluent_word_ids_deterministic(
    words: list[WordTimestamp],
    *,
    remove_fillers: bool = True,
    remove_repeats: bool = True,
) -> dict[str, str]:
    """Identify vocal fillers, word stutters, self-corrections, and repeated clauses deterministically."""
    if not words:
        return {}

    reasons: dict[str, str] = {}
    n = len(words)
    norms = [_norm_tok(w.text) for w in words]

    # Pass 1: Vocal fillers / thinking sounds (`ahh`, `ammm`, `umm`, `ஆ`, `வந்துட்டு`)
    if remove_fillers:
        for i, w in enumerate(words):
            prev_t = words[i - 1].text if i > 0 else ""
            next_t = words[i + 1].text if i + 1 < n else ""
            if is_crisp_filler_token(w.text, prev_text=prev_t, next_text=next_t):
                reasons[w.id] = "filler_hesitation"

    if not remove_repeats or n < 2:
        return reasons

    # Pass 2: Immediate word stutters & mispronunciation restarts ("I I", "the the", "variat- variations", "36... 34")
    for i in range(n - 1):
        if words[i].id in reasons:
            continue
        a = norms[i]
        b = norms[i + 1]
        gap = words[i + 1].start_sec - words[i].end_sec
        if not a or not b or gap > 1.25:
            continue

        # Exact or truncated/mispronounced stutter (e.g. "pro- product", "the the", "நான் நான்")
        if a == b and len(a) >= 1:
            reasons[words[i].id] = "immediate_word_repeat"
            continue
        if (
            len(a) >= 3
            and len(b) >= len(a) + 1
            and b.startswith(a)
            and (words[i].text.rstrip().endswith(("-", "...", "…")) or len(a) >= 4)
        ):
            reasons[words[i].id] = "mispronunciation_restart"
            continue

        # Immediate numeric self-correction ("36... 34 variations") where first number ends in ellipsis/pause
        if (
            _NUMBER_TOKEN_RE.match(words[i].text.strip(".,…"))
            and _NUMBER_TOKEN_RE.match(words[i + 1].text.strip(".,…"))
            and a != b
            and (
                words[i].text.rstrip().endswith(("...", "…", ",", "-"))
                or gap >= 0.12
            )
        ):
            # Make sure it's NOT a range or sequence like "1 2 3" or "two to three"
            prev_n = norms[i - 1] if i > 0 else ""
            next_n = norms[i + 2] if i + 2 < n else ""
            is_counting_seq = False
            try:
                v1 = float(re.sub(r"[^\d.]", "", a))
                v2 = float(re.sub(r"[^\d.]", "", b))
                if v2 == v1 + 1.0:
                    is_counting_seq = True
            except ValueError:
                pass
            if (
                not is_counting_seq
                and prev_n not in ("between", "from", "से")
                and next_n not in ("to", "or", "and", "से", "या", "और", "se", "ya", "aur")
            ):
                reasons[words[i].id] = "number_self_correction"

    # Pass 3: Correction-bridge self-correction ("within a second — that is, within a minute")
    for i in range(1, n - 2):
        for bridge in _CORRECTION_BRIDGE_PHRASES:
            blen = len(bridge)
            if i + blen >= n:
                continue
            if tuple(norms[i : i + blen]) != bridge:
                continue
            # Look back 1..4 words before bridge and forward 1..5 words after bridge for parallel phrase restart
            after_start = i + blen
            best_back_start: int | None = None
            for back_len in range(min(4, i), 1, -1):
                pre_slice = norms[i - back_len : i]
                post_slice = norms[after_start : min(n, after_start + back_len + 2)]
                # Shared anchor word (e.g. "within" / "in" / "for" / "our") at start of both phrases
                if pre_slice and post_slice and pre_slice[0] in post_slice[:3] and len(pre_slice[0]) >= 2:
                    span_gap = words[after_start].start_sec - words[i - back_len].start_sec
                    if span_gap <= 4.5:
                        best_back_start = i - back_len
                        break
            if best_back_start is not None:
                for k in range(best_back_start, after_start):
                    reasons[words[k].id] = "self_correction_false_start"
                break

    # Pass 4: Back-to-back repeated phrases / false starts ("I took a lot of videos, I took a lot of videos for...",
    # "API cost. Gemini API cost.", "cost me ₹43. So until now it cost me ₹43.")
    i = 0
    while i < n - 3:
        if words[i].id in reasons:
            i += 1
            continue
        matched_drop_end: int | None = None
        # Try 2..7 word first-attempt span starting at `i`
        for span_len in range(min(7, (n - i) // 2), 1, -1):
            j = i + span_len
            # Allow 0..2 bridge/filler words between attempt 1 and attempt 2
            for skip in range(0, 3):
                k = j + skip
                if k + span_len > n:
                    continue
                if words[k].start_sec - words[j - 1].end_sec > 1.8:
                    continue
                s1 = [t for t in norms[i:j] if t and t not in STRICT_FILLER_TOKENS]
                s2 = [t for t in norms[k : min(n, k + span_len + 2)] if t and t not in STRICT_FILLER_TOKENS]
                if len(s1) < 2 or len(s2) < 2:
                    continue
                # Check if s1 is largely repeated inside s2 (high token overlap OR exact 2+ word restart)
                exact_prefix = len(s1) >= 2 and s1[:2] == s2[:2]
                hits = sum(1 for tok in s1 if any(_tokens_similar(tok, t2) for t2 in s2))
                overlap = hits / float(len(s1))
                if exact_prefix or (len(s1) >= 3 and overlap >= 0.78):
                    # Drop attempt 1 (and any pure filler words in skip gap), keeping the cleaner attempt 2!
                    matched_drop_end = j
                    break
            if matched_drop_end is not None:
                break

        if matched_drop_end is not None:
            for d_idx in range(i, matched_drop_end):
                reasons[words[d_idx].id] = "repeated_phrase_false_start"
            i = matched_drop_end
        else:
            i += 1

    return reasons


# ---------------------------------------------------------------------------
# 3. Optional AI Deep Disfluency Detector for Long Monologues (>= 20s)
# ---------------------------------------------------------------------------


class _AIDisfluencySpan(BaseModel):
    word_ids: list[str] = Field(default_factory=list)
    kind: str = "filler_or_repeat"
    reason: str = ""


class _AIDisfluencyReport(BaseModel):
    drop_spans: list[_AIDisfluencySpan] = Field(default_factory=list)


def detect_ai_disfluent_word_ids(
    words: list[WordTimestamp],
    *,
    clip_language: str = "en",
    project_id: str | None = None,
    cache_dir: Path | None = None,
) -> dict[str, str]:
    """Use Gemini (non-lite) on long speaking takes (>=20s) to catch subtle mispronunciations & retakes."""
    if len(words) < 35:
        return {}
    dur = float(words[-1].end_sec - words[0].start_sec)
    if dur < 18.0:
        return {}

    from app.ai import get_ai_provider
    from app.config import get_settings
    from app.core.cost_tracker import api_cost_context

    settings = get_settings()
    if settings.ai_provider.lower() == "mock":
        return {}

    # Cache by exact word-id/text fingerprint so re-stitches cost ₹0
    fp = hashlib.sha1(
        "|".join(f"{w.id}:{w.text}" for w in words).encode("utf-8")
    ).hexdigest()[:16]
    cache_path = (cache_dir / f"aroll_disfluency_{fp}.json") if cache_dir else None
    if cache_path and cache_path.is_file():
        try:
            cached = json.loads(cache_path.read_text(encoding="utf-8"))
            if isinstance(cached, dict):
                return {str(k): str(v) for k, v in cached.items()}
        except Exception:  # noqa: BLE001
            pass

    ai = get_ai_provider()
    if ai.__class__.__name__ == "MockAIProvider":
        return {}

    valid_ids = {w.id for w in words}
    numbered = [f"{w.id} ({w.start_sec:.2f}-{w.end_sec:.2f}s): {w.text}" for w in words[:420]]

    sys_prompt = (
        "You are a surgical talking-head A-roll editor fluent in English, Tamil, Tanglish, Hindi, and Hinglish.\n"
        "Inspect the verbatim timestamped words of a continuous speaking take and return ONLY the exact `word_ids` "
        "that should be snipped out to make the delivery ultra-crisp:\n"
        "1. Pure thinking/hesitation fillers between proper words in English, Hindi, Hinglish, or Tamil "
        "(`uh`, `um`, `ahh`, `ammm`, `hmm`, `er`, `erm`, `अं`, `अम्म`, `उम्म`, `हम्म`, `आह`, `ஆ`, `ஓ`, `ம்ம்`, `வந்துட்டு`).\n"
        "2. Immediate word stutters & mispronunciation false starts where the speaker misspoke a word/number and "
        "immediately repeated it cleanly (e.g., drop `36...` before `34 variations`; drop `within a second—that is` "
        "before `within a minute`; drop `दस मिनट—मेरा मतलब` before `बीस मिनट`; "
        "drop `API cost.` before `Gemini API cost.`).\n"
        "3. Back-to-back repeated clauses saying the exact same fact twice (keep the sharper, cleaner delivery; "
        "drop the redundant duplicate).\n"
        "STRICT SAFETY RULES:\n"
        "- NEVER drop unique information, jokes, numbers that weren't corrected, or meaningful transitions.\n"
        "- NEVER cut more than 25% of the words in the take.\n"
        "- Output ONLY valid `word_ids` from the provided list."
    )
    user_prompt = (
        f"Language: {clip_language}. Duration: {dur:.1f}s. Identify unwanted fillers, stutters, "
        f"mispronunciations, and back-to-back repeats:\n\n" + "\n".join(numbered)
    )

    try:
        with api_cost_context(project_id or "aroll_cleaner", "script_director"):
            res = ai.generate_structured(
                system_prompt=sys_prompt,
                user_prompt=user_prompt,
                response_model=_AIDisfluencyReport,
                model=settings.gemini_model_script_director,
                max_retries=1,
            )
    except Exception:  # noqa: BLE001
        return {}

    out: dict[str, str] = {}
    for sp in res.drop_spans:
        kind = (sp.kind or "ai_disfluency").strip()[:40]
        for wid in sp.word_ids:
            if wid in valid_ids:
                out[wid] = f"ai_{kind}"

    # Safety cap: NEVER allow AI pass to cut > 28% of a take
    if len(out) > int(len(words) * 0.28):
        return {}

    if cache_path:
        try:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            cache_path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
        except Exception:  # noqa: BLE001
            pass
    return out


# ---------------------------------------------------------------------------
# 4. Visual Show-and-Tell & Background-Action Protection Guard
# ---------------------------------------------------------------------------


def _sample_frame_bgr(cap: cv2.VideoCapture, t_sec: float, target_w: int = 320) -> np.ndarray | None:
    cap.set(cv2.CAP_PROP_POS_MSEC, max(0.0, t_sec) * 1000.0)
    ok, fr = cap.read()
    if not ok or fr is None or fr.size == 0:
        return None
    h, w = fr.shape[:2]
    if w > target_w:
        nh = max(2, int(round(h * (target_w / float(w)))))
        fr = cv2.resize(fr, (target_w, nh), interpolation=cv2.INTER_AREA)
    return fr


def _detect_face_box_px(fr_bgr: np.ndarray) -> tuple[int, int, int, int] | None:
    """Fast YuNet face detection returning largest `(x, y, w, h)` box in pixels or None."""
    try:
        from app.core.face_detector import detect_faces_and_eyes_yunet

        faces = detect_faces_and_eyes_yunet(fr_bgr)
        if not faces:
            return None
        bx, by, bw, bh = faces[0]["box"]
        return int(bx), int(by), int(bw), int(bh)
    except Exception:  # noqa: BLE001
        return None


def _measure_non_face_motion(
    f1_bgr: np.ndarray,
    f2_bgr: np.ndarray,
    face_box: tuple[int, int, int, int] | None,
) -> tuple[float, float]:
    """Return `(non_face_motion_score, full_scene_diff)` between two frames.

    Masks out the speaker's head/face (with slight margin for normal talking head-nods) so
    only hands holding up products/objects, pointing gestures, screen demos, or background
    people/action trigger visual protection!
    """
    g1 = cv2.cvtColor(f1_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    g2 = cv2.cvtColor(f2_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    diff = np.abs(g2 - g1)
    full_diff = float(np.mean(diff))

    h, w = g1.shape[:2]
    mask = np.ones((h, w), dtype=bool)
    if face_box is not None:
        fx, fy, fw, fh = face_box
        # Pad face box modestly (only head/mouth movement); leave hands, torso-front, & background unmasked!
        pad_x = int(fw * 0.30)
        pad_y_top = int(fh * 0.35)
        pad_y_bot = int(fh * 0.25)
        x0 = max(0, fx - pad_x)
        y0 = max(0, fy - pad_y_top)
        x1 = min(w, fx + fw + pad_x)
        y1 = min(h, fy + fh + pad_y_bot)
        mask[y0:y1, x0:x1] = False

    non_face_vals = diff[mask]
    if non_face_vals.size == 0:
        return full_diff, full_diff
    # Combine mean + 90th-percentile diff so localized hand/object/background movement stands out clearly
    mean_nf = float(np.mean(non_face_vals))
    p90_nf = float(np.percentile(non_face_vals, 90))
    return (0.45 * mean_nf + 0.55 * p90_nf), full_diff


def detect_visual_protected_intervals(
    video_path: Path,
    candidate_intervals: list[tuple[float, float]],
    *,
    non_face_motion_threshold: float = 16.5,
    scene_cut_threshold: float = 20.0,
) -> list[tuple[float, float, str]]:
    """Inspect `video_path` around each candidate cut interval and return intervals that MUST BE KEPT.

    A candidate cut `[s, e]` is PROTECTED (never cut!) if ANY of these hold:
    1. Camera turned away from speaker's face to show a screen, product, document, or scene
       (baseline clip has talking head, but face is absent or shrunk <35% during `[s, e]`).
    2. High visual activity outside the speaker's face (speaker holding/pointing at an object,
       laptop scrolling, or people/action moving in the background).
    3. Sharp camera pan / scene change during `[s, e]`.
    """
    if not candidate_intervals or not video_path or not video_path.is_file():
        return []

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return []

    try:
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        dur = (total_frames / fps) if fps > 0 and total_frames > 0 else 0.0
        if dur <= 0.2:
            return []

        # Quick 6-point baseline survey to know whether this clip is normally a talking-head shot
        baseline_areas: list[float] = []
        for frac in (0.10, 0.26, 0.42, 0.58, 0.74, 0.90):
            fr = _sample_frame_bgr(cap, dur * frac)
            if fr is None:
                continue
            fb = _detect_face_box_px(fr)
            if fb is not None:
                bh, bw = fr.shape[:2]
                baseline_areas.append((fb[2] * fb[3]) / float(max(1, bw * bh)))
        baseline_has_face = len(baseline_areas) >= 2
        median_face_area = float(np.median(baseline_areas)) if baseline_areas else 0.0

        protected: list[tuple[float, float, str]] = []
        for c_start, c_end in candidate_intervals:
            t0 = max(0.0, c_start - 0.14)
            t_mid = max(0.0, min(dur - 0.05, 0.5 * (c_start + c_end)))
            t1 = min(dur - 0.04, c_end + 0.14)
            f0 = _sample_frame_bgr(cap, t0)
            fm = _sample_frame_bgr(cap, t_mid)
            f1 = _sample_frame_bgr(cap, t1)
            frames = [f for f in (f0, fm, f1) if f is not None]
            if len(frames) < 2:
                continue

            # 1. Check whether camera moved away from face to show something (laptop, product, scene)
            face_boxes = [_detect_face_box_px(f) for f in frames]
            if baseline_has_face:
                fh_px, fw_px = frames[0].shape[:2]
                present_areas = [
                    (fb[2] * fb[3]) / float(max(1, fw_px * fh_px))
                    for fb in face_boxes
                    if fb is not None
                ]
                if not present_areas:
                    protected.append((c_start, c_end, "showing_screen_or_scene_no_face"))
                    continue
                if median_face_area > 0.015 and max(present_areas) < median_face_area * 0.35:
                    protected.append((c_start, c_end, "camera_pulled_away_showing_subject"))
                    continue

            # 2. Check non-face motion (showing object with hands, background person/event, camera pan)
            max_nf_motion = 0.0
            max_scene_diff = 0.0
            for idx_f in range(len(frames) - 1):
                fb_ref = face_boxes[idx_f] or face_boxes[idx_f + 1]
                nf_m, sc_d = _measure_non_face_motion(frames[idx_f], frames[idx_f + 1], fb_ref)
                max_nf_motion = max(max_nf_motion, nf_m)
                max_scene_diff = max(max_scene_diff, sc_d)

            if max_scene_diff >= scene_cut_threshold:
                protected.append((c_start, c_end, "camera_pan_or_scene_transition"))
                continue
            if max_nf_motion >= non_face_motion_threshold:
                protected.append((c_start, c_end, "showing_object_or_background_action"))
                continue

        return protected
    finally:
        cap.release()


def detect_show_and_tell_windows_from_visual_analysis(
    visual_analysis: Any,
    *,
    min_window_sec: float = 0.8,
) -> list[tuple[float, float]]:
    """Extract windows where the speaker flips the camera away from their face to show a screen/product.

    Used by `creative_director.py` so opaque 50/50 split-screen graphics & B-roll NEVER cover
    the speaker's live laptop/phone/product demonstration!
    """
    frames = list(getattr(visual_analysis, "frames", None) or [])
    if len(frames) < 4:
        return []
    face_present_count = sum(1 for fr in frames if getattr(fr, "face_box_norm", None))
    # Only applies when the clip is primarily a talking head (>=40% face frames) that temporarily shows a screen/demo
    if face_present_count < max(2, int(len(frames) * 0.35)):
        return []

    windows: list[tuple[float, float]] = []
    cur_start: float | None = None
    last_t = 0.0
    for fr in frames:
        t = float(getattr(fr, "timestamp_sec", 0.0) or 0.0)
        has_face = bool(getattr(fr, "face_box_norm", None))
        if not has_face:
            if cur_start is None:
                cur_start = t
            last_t = t
        else:
            if cur_start is not None and (last_t - cur_start) >= min_window_sec:
                windows.append((round(max(0.0, cur_start - 0.35), 2), round(last_t + 0.35, 2)))
            cur_start = None
    if cur_start is not None and (last_t - cur_start) >= min_window_sec:
        windows.append((round(max(0.0, cur_start - 0.35), 2), round(last_t + 0.45, 2)))
    return windows


def compute_visually_safe_crisp_exclusions(
    src_clip: ClipTranscript,
    *,
    s_in: float,
    s_out: float,
    video_path: Path | None = None,
    remove_fillers: bool = True,
    remove_repeats: bool = True,
    remove_pauses_over_sec: float | None = 0.35,
    enable_ai_disfluency_pass: bool = True,
    project_id: str | None = None,
    cache_dir: Path | None = None,
) -> tuple[set[str], list[tuple[float, float]]]:
    """Compute `(safe_excluded_word_ids, visual_protected_windows)` for a take `[s_in, s_out]`.

    - Finds fillers (`ahh`, `ammm`, `வந்துட்டு`), stutters, mispronunciations, and repeated clauses.
    - Checks `video_path` around every candidate word/pause cut; if the speaker is visually showing
      something (screen/product/object) or active background motion is occurring, PROTECTS that span
      so it is NEVER cut!
    """
    if not src_clip or not src_clip.words:
        return set(), []

    in_take = [
        w
        for w in src_clip.words
        if (0.5 * (w.start_sec + w.end_sec)) >= s_in - 0.02 and (0.5 * (w.start_sec + w.end_sec)) <= s_out + 0.02
    ]
    if not in_take:
        return set(), []

    candidate_drop_map = detect_disfluent_word_ids_deterministic(
        in_take,
        remove_fillers=remove_fillers,
        remove_repeats=remove_repeats,
    )

    # For long speaking takes (>= 18s), run the optional AI deep disfluency pass too
    if enable_ai_disfluency_pass and (s_out - s_in) >= 18.0 and (remove_fillers or remove_repeats):
        ai_drops = detect_ai_disfluent_word_ids(
            in_take,
            clip_language=src_clip.language or "en",
            project_id=project_id,
            cache_dir=cache_dir,
        )
        for wid, reason in ai_drops.items():
            candidate_drop_map.setdefault(wid, reason)

    # Gather candidate intervals (both disfluent words AND pauses > threshold) for visual protection check
    word_by_id = {w.id: w for w in in_take}
    candidate_intervals: list[tuple[float, float]] = []
    # Merge adjacent dropped words into spans to minimize OpenCV seeks
    drop_words = [w for w in in_take if w.id in candidate_drop_map]
    for w in drop_words:
        if candidate_intervals and w.start_sec <= candidate_intervals[-1][1] + 0.25:
            candidate_intervals[-1] = (candidate_intervals[-1][0], max(candidate_intervals[-1][1], w.end_sec))
        else:
            candidate_intervals.append((w.start_sec, w.end_sec))

    if remove_pauses_over_sec is not None:
        thr = max(0.30, float(remove_pauses_over_sec))
        for prev_w, curr_w in zip(in_take, in_take[1:], strict=False):
            gap = curr_w.start_sec - prev_w.end_sec
            if gap >= thr:
                candidate_intervals.append((prev_w.end_sec, curr_w.start_sec))

    protected_spans_raw = (
        detect_visual_protected_intervals(video_path, candidate_intervals)
        if (video_path is not None and candidate_intervals)
        else []
    )
    protected_windows = [(round(a, 3), round(b, 3)) for a, b, _ in protected_spans_raw]

    def _is_visually_protected(t_s: float, t_e: float) -> bool:
        for pa, pb in protected_windows:
            if t_e >= pa - 0.12 and t_s <= pb + 0.12:
                return True
        return False

    safe_excluded: set[str] = set()
    for wid in candidate_drop_map:
        w = word_by_id.get(wid)
        if w is None:
            continue
        if _is_visually_protected(w.start_sec, w.end_sec):
            continue
        safe_excluded.add(wid)

    return safe_excluded, protected_windows
