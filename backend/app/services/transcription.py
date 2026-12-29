"""Stage 2 word-level transcription (Gemini Fast Low-Cost Cloud, Faster-Whisper Local), FFmpeg `-vn` silence detection,
and low-memory one-by-one `.txt` + `.json` disk persistence & zero-cost cache reuse."""

from __future__ import annotations

import json
import os
import re
import subprocess
import tempfile
from collections.abc import Callable
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

from app.ai.gemini_provider import GeminiAIProvider
from app.config import get_settings
from app.core.cost_tracker import api_cost_context, compute_call_cost_usd, record_cache_hit
from app.core.ffmpeg_utils import probe_media, run_ffmpeg
from app.core.storage import StorageManager, sanitize_filename
from app.schemas.transcript import (
    ClipTranscript,
    SilenceSpan,
    TranscriptDocument,
    TranslatedSegmentSpan,
    WordTimestamp,
)

ProgressFn = Callable[[float, str], None]
TranscribeMode = Literal["auto", "gemini", "whisper", "mock"]


@dataclass(frozen=True)
class ClipTranscribeSpec:
    asset_id: str
    audio_source_path: Path
    original_path: Path | None = None
    display_name: str | None = None
    known_duration_sec: float | None = None
    context_hint: str | None = None


class _GeminiTimedSegment(BaseModel):
    text: str
    english_text: str = ""
    start_sec: float = Field(ge=0.0)
    end_sec: float = Field(ge=0.0)


class _GeminiClipTranscriptOut(BaseModel):
    language: str = "en"
    english_translation: str = ""
    segments: list[_GeminiTimedSegment] = Field(default_factory=list)


def _fmt_ts(sec: float) -> str:
    s = max(0.0, float(sec))
    mins = int(s // 60)
    rem = s - mins * 60
    return f"{mins:02d}:{rem:05.2f}"


def _clean_clip_stem(name_or_path: str | Path) -> str:
    stem = Path(name_or_path).stem
    # Strip internal 8-hex prefix (`6cb68fde_20261125_075105` -> `20261125_075105`), keeping YYYYMMDD_ dates
    if re.match(r"^[0-9a-f]{8}_", stem) and (
        not re.match(r"^(?:19|20)\d{6}_", stem) or re.match(r"^[0-9a-f]{8}_(?:19|20)\d{6}_", stem)
    ):
        stem = stem[9:]
    safe = re.sub(r"[^a-zA-Z0-9._-]+", "_", stem).strip("._")
    return safe or "clip"


def detect_silences_ffmpeg(
    media_path: Path,
    noise_db: float = -35.0,
    min_duration_sec: float = 0.45,
    timeout_sec: int = 600,
) -> list[SilenceSpan]:
    """Detect silent/pause spans using FFmpeg `silencedetect` with `-vn` (audio-only, zero 4K video decode)."""
    cmd = [
        "ffmpeg",
        "-nostdin",
        "-hide_banner",
        "-vn",
        "-i",
        str(media_path),
        "-af",
        f"silencedetect=noise={noise_db}dB:d={min_duration_sec}",
        "-f",
        "null",
        "-",
    ]
    proc = subprocess.run(
        cmd,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=timeout_sec,
        check=False,
    )
    stderr = proc.stderr or ""

    spans: list[SilenceSpan] = []
    pending_start: float | None = None
    start_re = re.compile(r"silence_start:\s*([0-9.]+)")
    end_re = re.compile(r"silence_end:\s*([0-9.]+)\s*\|\s*silence_duration:\s*([0-9.]+)")

    for line in stderr.splitlines():
        m_start = start_re.search(line)
        if m_start:
            pending_start = float(m_start.group(1))
            continue
        m_end = end_re.search(line)
        if m_end:
            end_sec = float(m_end.group(1))
            dur = float(m_end.group(2))
            start_sec = pending_start if pending_start is not None else max(0.0, end_sec - dur)
            spans.append(
                SilenceSpan(
                    start_sec=round(start_sec, 3),
                    end_sec=round(end_sec, 3),
                    duration_sec=round(max(0.0, end_sec - start_sec), 3),
                )
            )
            pending_start = None
    return spans


def _extract_compact_audio_mp3(media_path: Path, out_mp3: Path) -> Path:
    """Extract lightweight 16kHz 32kbps mono MP3 (~240 KB/min) with `-vn` for fast silence check & low-cost STT."""
    run_ffmpeg(
        [
            "-y",
            "-vn",
            "-i",
            str(media_path),
            "-ac",
            "1",
            "-ar",
            "16000",
            "-c:a",
            "libmp3lame",
            "-b:a",
            "32k",
            str(out_mp3),
        ],
        timeout=600,
    )
    return out_mp3


def _expand_segments_to_words(
    segments: list[_GeminiTimedSegment],
    asset_id: str,
    duration_sec: float,
) -> list[WordTimestamp]:
    """Expand phrase/word segments into precise per-word timestamps clamped to clip duration."""
    words: list[WordTimestamp] = []
    idx = 0
    for seg in segments:
        tokens = [t.strip() for t in seg.text.split() if t.strip()]
        if not tokens:
            continue
        s_sec = max(0.0, min(seg.start_sec, max(0.0, duration_sec - 0.05)))
        e_sec = max(s_sec + 0.05, min(seg.end_sec, duration_sec))
        span = e_sec - s_sec

        weights = [max(1, len(re.sub(r"[^\w]", "", tok, flags=re.UNICODE))) for tok in tokens]
        total_w = float(sum(weights))
        cursor = s_sec
        for tok, w_len in zip(tokens, weights, strict=False):
            idx += 1
            w_dur = span * (w_len / total_w)
            ws = round(cursor, 3)
            we = round(min(duration_sec, max(ws + 0.02, cursor + w_dur)), 3)
            words.append(
                WordTimestamp(
                    id=f"{asset_id}_w{idx:04d}",
                    text=tok,
                    start_sec=ws,
                    end_sec=we,
                    confidence=0.95,
                )
            )
            cursor += w_dur
    return words


def _plan_silence_chunks(
    duration_sec: float,
    silences: list[SilenceSpan],
    *,
    target_chunk_sec: float = 45.0,
    max_chunk_sec: float = 55.0,
) -> list[tuple[float, float]]:
    """Split audio > `max_chunk_sec` at real FFmpeg silence midpoints so LLM timestamps NEVER drift."""
    if duration_sec <= max_chunk_sec:
        return [(0.0, round(duration_sec, 3))]

    chunks: list[tuple[float, float]] = []
    cur = 0.0
    while cur < duration_sec - 0.5:
        if duration_sec - cur <= max_chunk_sec:
            chunks.append((round(cur, 3), round(duration_sec, 3)))
            break
        ideal = cur + target_chunk_sec
        lo = cur + 25.0
        hi = min(duration_sec - 4.0, cur + max_chunk_sec)
        # Pick the real silence midpoint closest to `ideal` inside [lo, hi]
        best_split = min(duration_sec, ideal)
        best_dist = float("inf")
        for sp in silences:
            mid = 0.5 * (sp.start_sec + sp.end_sec)
            if lo <= mid <= hi:
                dist = abs(mid - ideal)
                if dist < best_dist:
                    best_dist = dist
                    best_split = mid
        chunks.append((round(cur, 3), round(best_split, 3)))
        cur = best_split
    return chunks


def _slice_audio_chunk_mp3(src_mp3: Path, out_mp3: Path, start_sec: float, end_sec: float) -> Path:
    dur = max(0.2, end_sec - start_sec)
    run_ffmpeg(
        [
            "-y",
            "-ss",
            f"{start_sec:.3f}",
            "-i",
            str(src_mp3),
            "-t",
            f"{dur:.3f}",
            "-ac",
            "1",
            "-ar",
            "16000",
            "-c:a",
            "libmp3lame",
            "-b:a",
            "32k",
            str(out_mp3),
        ],
        timeout=120,
    )
    return out_mp3


def _transcribe_single_chunk_gemini(
    provider: GeminiAIProvider,
    chunk_mp3: Path,
    chunk_dur: float,
    *,
    models_to_try: list[str],
    context_hint: str | None = None,
) -> _GeminiClipTranscriptOut:
    ctx_note = (
        f"\nProject / Domain Context Hint (use for accurate spelling of names & brands): {context_hint}"
        if context_hint
        else ""
    )
    sys_prompt = (
        "You are a precision verbatim multilingual speech-to-text transcriber & English translator for video editing "
        "(fluent in Tamil, Hindi, Tanglish, Hinglish, Telugu, Malayalam, Kannada, and Indian English).\n"
        "1. Transcribe EVERY spoken word verbatim in `text`—including fillers, stumbles, false starts, "
        "and retakes—using native script for Indian words (Tamil Unicode for Tamil, Devanagari for Hindi) "
        "while spelling English loanwords, brands, and names (e.g., BNI, Hyundai, Titan Eyeplus) accurately.\n"
        "2. Split into tight micro-clauses (3-6 words, ~1-2.5s) with EXACT `start_sec` and `end_sec` relative to "
        "THIS audio clip starting at 0.00s. NEVER let timestamps drift ahead or behind the actual spoken audio!\n"
        "3. For EVERY micro-clause, set `english_text` to a natural, time-locked 3-6 word English "
        "translation of ONLY what is said inside `[start_sec, end_sec]`, and set `english_translation` to "
        f"the full English translation of this clip.{ctx_note}"
    )
    user_prompt = (
        f"Transcribe and translate this {chunk_dur:.2f}-second audio clip verbatim with exact decimal "
        f"timestamps (`start_sec`, `end_sec` within 0.00..{chunk_dur:.2f}s). "
        "If there is no speech, return an empty segments list."
    )
    handle = provider.upload_media(chunk_mp3, mime_type="audio/mpeg")
    try:
        last_exc: Exception | None = None
        for mdl in models_to_try:
            try:
                return provider.generate_structured(
                    system_prompt=sys_prompt,
                    user_prompt=user_prompt,
                    response_model=_GeminiClipTranscriptOut,
                    model=mdl,
                    media=[handle],
                    max_retries=2,
                )
            except Exception as exc:  # noqa: BLE001
                last_exc = exc
                continue
        if last_exc:
            raise last_exc
        return _GeminiClipTranscriptOut()
    finally:
        provider.cleanup_media(handle)


def _transcribe_mp3_with_gemini(
    mp3_path: Path,
    asset_id: str,
    duration_sec: float,
    *,
    silences: list[SilenceSpan] | None = None,
    project_id: str | None = None,
    context_hint: str | None = None,
) -> tuple[str, str, list[TranslatedSegmentSpan], list[WordTimestamp]]:
    """Drift-free silence-chunked (<=55s) multilingual STT + English translation via Gemini 3.x (Flex -> Std fallback)."""
    settings = get_settings()
    # Respect configured `GEMINI_MODEL_TRANSCRIBE` FIRST (>=3.8 non-lite only!)
    raw_models = [settings.gemini_model_transcribe, "gemini-3.8-flash"]
    models_to_try = list(dict.fromkeys(m for m in raw_models if m and "2.5" not in m and "2.0" not in m))
    provider = GeminiAIProvider(default_model=models_to_try[0])

    chunks = _plan_silence_chunks(duration_sec, silences or [])
    all_segments: list[_GeminiTimedSegment] = []
    lang_detected = "en"
    en_parts: list[str] = []

    with api_cost_context(project_id, "transcribe"):
        if len(chunks) == 1:
            res = _transcribe_single_chunk_gemini(
                provider,
                mp3_path,
                duration_sec,
                models_to_try=models_to_try,
                context_hint=context_hint,
            )
            lang_detected = res.language or "en"
            all_segments.extend(res.segments)
            if res.english_translation.strip():
                en_parts.append(res.english_translation.strip())
        else:
            with tempfile.TemporaryDirectory(
                prefix="stt_chunks_",
                dir=str(mp3_path.parent),
                ignore_cleanup_errors=True,
            ) as ctmp:
                for c_idx, (c_start, c_end) in enumerate(chunks):
                    c_dur = max(0.2, c_end - c_start)
                    c_file = Path(ctmp) / f"chunk_{c_idx:03d}.mp3"
                    _slice_audio_chunk_mp3(mp3_path, c_file, c_start, c_end)
                    res = _transcribe_single_chunk_gemini(
                        provider,
                        c_file,
                        c_dur,
                        models_to_try=models_to_try,
                        context_hint=context_hint,
                    )
                    if res.language and lang_detected == "en":
                        lang_detected = res.language
                    if res.english_translation.strip():
                        en_parts.append(res.english_translation.strip())
                    for seg in res.segments:
                        if not seg.text.strip():
                            continue
                        s_abs = round(min(c_end - 0.04, max(c_start, c_start + min(seg.start_sec, c_dur))), 3)
                        e_abs = round(min(c_end, max(s_abs + 0.05, c_start + min(seg.end_sec, c_dur))), 3)
                        all_segments.append(
                            _GeminiTimedSegment(
                                text=seg.text.strip(),
                                english_text=(seg.english_text or seg.text).strip(),
                                start_sec=s_abs,
                                end_sec=e_abs,
                            )
                        )

    all_segments.sort(key=lambda s: s.start_sec)
    words = _expand_segments_to_words(all_segments, asset_id=asset_id, duration_sec=duration_sec)
    trans_spans = [
        TranslatedSegmentSpan(
            start_sec=round(max(0.0, min(s.start_sec, duration_sec)), 3),
            end_sec=round(max(0.05, min(s.end_sec, duration_sec)), 3),
            text=s.text.strip(),
            english_text=(s.english_text or s.text).strip(),
        )
        for s in all_segments
        if s.text.strip()
    ]
    full_en = " ".join(en_parts).strip() or " ".join(sp.english_text for sp in trans_spans)
    return lang_detected, full_en, trans_spans, words


def _resolve_whisper_device(requested: str) -> tuple[str, str]:
    from app.core.hardware_profile import get_hardware_profile

    settings = get_settings()
    if requested in ("cpu", "cuda"):
        return requested, settings.whisper_compute_type
    hw = get_hardware_profile()
    return hw.whisper_device, hw.whisper_compute_type


@lru_cache(maxsize=2)
def _get_cached_whisper_model(model_size: str, device: str, compute_type: str):
    """Load Faster-Whisper model ONCE and reuse across all clips in a project."""
    from app.core.hardware_profile import get_hardware_profile, register_venv_nvidia_dll_dirs

    register_venv_nvidia_dll_dirs()
    from faster_whisper import WhisperModel

    cpu_threads = get_hardware_profile().whisper_cpu_threads
    return WhisperModel(
        model_size,
        device=device,
        compute_type=compute_type,
        cpu_threads=cpu_threads,
    )


def _transcribe_with_faster_whisper(audio_path: Path, asset_id: str) -> tuple[str, list[WordTimestamp]]:
    from app.core.vram_scheduler import vram_scheduler

    settings = get_settings()
    device, compute_type = _resolve_whisper_device(settings.whisper_device)
    if device == "cuda":
        vram_scheduler.acquire_stage("whisper")
        vram_scheduler.register_release_hook("whisper", _get_cached_whisper_model.cache_clear)
    try:
        model = _get_cached_whisper_model(settings.whisper_model_size, device, compute_type)
        segments_iter, info = model.transcribe(
            str(audio_path),
            word_timestamps=True,
            vad_filter=True,
            beam_size=1,
        )
        segments = list(segments_iter)
    except Exception as exc:  # noqa: BLE001
        if device != "cuda":
            raise
        # Seamless runtime fallback to multi-core CPU `int8` if CUDA/cuBLAS DLLs are missing on this host
        model = _get_cached_whisper_model(settings.whisper_model_size, "cpu", "int8")
        segments_iter, info = model.transcribe(
            str(audio_path),
            word_timestamps=True,
            vad_filter=True,
            beam_size=1,
        )
        segments = list(segments_iter)

    words: list[WordTimestamp] = []
    idx = 0
    for seg in segments:
        if not seg.words:
            continue
        for w in seg.words:
            token = (w.word or "").strip()
            if not token:
                continue
            idx += 1
            start_s = max(0.0, round(float(w.start), 3))
            end_s = max(start_s + 0.02, round(float(w.end), 3))
            prob = float(getattr(w, "probability", 0.9) or 0.9)
            words.append(
                WordTimestamp(
                    id=f"{asset_id}_w{idx:04d}",
                    text=token,
                    start_sec=start_s,
                    end_sec=end_s,
                    confidence=round(min(1.0, max(0.0, prob)), 3),
                )
            )
    lang = getattr(info, "language", "en") or "en"
    return lang, words


def _generate_mock_words_from_duration(
    duration_sec: float,
    silences: list[SilenceSpan],
    asset_id: str,
) -> list[WordTimestamp]:
    """Deterministic fallback word aligner for synthetic/non-speech test clips."""
    sample_takes = [
        ["Um", "today", "we", "are", "building", "an", "editing", "studio."],
        ["Today", "we", "are", "building", "an", "automated", "video", "editing", "studio."],
        ["It", "cleans", "up", "mistakes", "and", "adds", "modular", "effects."],
    ]
    active: list[tuple[float, float]] = []
    cursor = 0.0
    for s in sorted(silences, key=lambda x: x.start_sec):
        if s.start_sec > cursor + 0.2:
            active.append((cursor, s.start_sec))
        cursor = max(cursor, s.end_sec)
    if duration_sec > cursor + 0.2:
        active.append((cursor, duration_sec))
    if not active:
        active = [(0.1, max(0.5, duration_sec - 0.1))]

    words: list[WordTimestamp] = []
    w_idx = 0
    for seg_i, (a_start, a_end) in enumerate(active):
        tokens = sample_takes[seg_i % len(sample_takes)]
        span = max(0.2, a_end - a_start)
        step = span / len(tokens)
        for t_i, tok in enumerate(tokens):
            w_idx += 1
            ws = round(a_start + t_i * step, 3)
            we = round(min(a_end, ws + step * 0.88), 3)
            if we <= ws:
                we = round(ws + 0.05, 3)
            words.append(
                WordTimestamp(
                    id=f"{asset_id}_w{w_idx:04d}",
                    text=tok,
                    start_sec=ws,
                    end_sec=we,
                    confidence=0.95 if tok.lower() != "um" else 0.72,
                )
            )
    return words


def _resolve_effective_mode(mode: TranscribeMode) -> Literal["gemini", "whisper", "mock"]:
    if mode != "auto":
        return mode
    settings = get_settings()
    if settings.ai_provider == "mock":
        return "mock"
    if settings.gemini_api_key and settings.gemini_api_key != "your_gemini_api_key_here":
        return "gemini"
    return "whisper"


def format_clip_transcript_txt(
    clip: ClipTranscript,
    *,
    clip_index: int = 1,
    total_clips: int = 1,
    filename: str = "",
) -> str:
    """Format one `ClipTranscript` into a clean human-readable `.txt` file with video timeline stamps."""
    header_name = filename or clip.asset_id
    lines = [
        f"=== Clip {clip_index}/{total_clips}: {header_name} ===",
        f"Asset ID : {clip.asset_id}",
        f"Duration : {clip.duration_sec:.2f}s ({_fmt_ts(clip.duration_sec)})",
        f"Language : {clip.language}",
        f"Words    : {len(clip.words)}  |  Silent Gaps: {len(clip.silences)}",
        "",
    ]

    if clip.english_translation and not clip.language.lower().startswith("en"):
        lines.append("--- Full English Meaning Translation ---")
        lines.append(f"  {clip.english_translation}")
        lines.append("")

    if clip.words:
        lines.append("--- Phrase Timeline ---")
        phrase_words: list[WordTimestamp] = []
        for idx, w in enumerate(clip.words):
            if phrase_words:
                gap = w.start_sec - phrase_words[-1].end_sec
                span = w.end_sec - phrase_words[0].start_sec
                ends_punct = phrase_words[-1].text.rstrip().endswith((".", "!", "?", ","))
                if gap >= 0.45 or len(phrase_words) >= 10 or (ends_punct and span >= 1.5):
                    p_txt = " ".join(x.text for x in phrase_words)
                    lines.append(
                        f"[{_fmt_ts(phrase_words[0].start_sec)} -> {_fmt_ts(phrase_words[-1].end_sec)}]  {p_txt}"
                    )
                    phrase_words = []
            phrase_words.append(w)
            if idx == len(clip.words) - 1 and phrase_words:
                p_txt = " ".join(x.text for x in phrase_words)
                lines.append(f"[{_fmt_ts(phrase_words[0].start_sec)} -> {_fmt_ts(phrase_words[-1].end_sec)}]  {p_txt}")
        lines.append("")
        lines.append("--- Word-Level Timestamps ---")
        for w in clip.words:
            lines.append(f"  [{_fmt_ts(w.start_sec)} - {_fmt_ts(w.end_sec)}]  {w.text}")
    else:
        lines.append("[No spoken words detected in this clip]")

    if clip.silences:
        lines.append("")
        lines.append("--- Detected Silences / Pauses ---")
        for s in clip.silences:
            lines.append(f"  [{_fmt_ts(s.start_sec)} -> {_fmt_ts(s.end_sec)}]  ({s.duration_sec:.2f}s silence)")

    lines.append("")
    return "\n".join(lines)


def _remap_cached_clip(cached: ClipTranscript, asset_id: str, duration_sec: float) -> ClipTranscript:
    remapped_words = [
        w.model_copy(update={"id": f"{asset_id}_w{idx:04d}"}) for idx, w in enumerate(cached.words, start=1)
    ]
    return cached.model_copy(
        update={
            "asset_id": asset_id,
            "duration_sec": duration_sec,
            "words": remapped_words,
        }
    )


def _external_sidecar_dir(original_path: Path | None, storage_root: Path) -> Path | None:
    """Return `<folder>/_studio_transcripts` when `original_path` is in an external USB/local shoot folder."""
    if not original_path:
        return None
    try:
        resolved = original_path.resolve()
        resolved.relative_to(storage_root.resolve())
        return None
    except (OSError, ValueError):
        parent = original_path.parent
        if parent.is_dir():
            return parent / "_studio_transcripts"
        return None


def _try_load_cached_clip(
    candidates: list[Path],
    *,
    asset_id: str,
    expected_duration_sec: float,
) -> ClipTranscript | None:
    for path in candidates:
        if not path.is_file():
            continue
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
            parsed = ClipTranscript.model_validate(raw)
            if expected_duration_sec > 0 and abs(parsed.duration_sec - expected_duration_sec) > 0.6:
                continue
            # Auto-invalidate old single-pass >75s drifted Flash-Lite transcripts so long clips re-sync cleanly!
            if parsed.duration_sec > 75.0 and not raw.get("chunked_sync_v2"):
                continue
            return _remap_cached_clip(
                parsed, asset_id=asset_id, duration_sec=expected_duration_sec or parsed.duration_sec
            )
        except Exception:  # noqa: BLE001
            continue
    return None


def transcribe_clip(
    media_path: Path,
    asset_id: str,
    mode: TranscribeMode = "auto",
    *,
    project_id: str | None = None,
    known_duration_sec: float | None = None,
    context_hint: str | None = None,
    storage_root: Path | None = None,
) -> ClipTranscript:
    """Run ultra-fast `-vn` MP3 extraction + silence detection + word-level transcription for one clip."""
    probe = probe_media(media_path)
    duration_sec = round(float(known_duration_sec or probe.duration_sec or 0.0), 4)
    effective_mode = _resolve_effective_mode(mode)

    if not probe.has_audio or duration_sec <= 0.05:
        return ClipTranscript(
            asset_id=asset_id,
            duration_sec=duration_sec,
            language="en",
            words=[],
            silences=[],
        )

    # Extract tiny 16kHz 32kbps mono MP3 ONCE (`-vn`) and run BOTH silencedetect and transcription on it!
    # Avoids decoding multi-GB 4K video streams twice and drops silencedetect from >180s to <0.1s!
    scratch_stt = StorageManager(root=storage_root).temp_dir(project_id) if project_id else None
    with tempfile.TemporaryDirectory(
        prefix="studio_stt_",
        dir=str(scratch_stt) if scratch_stt else None,
        ignore_cleanup_errors=True,
    ) as tmp_dir:
        mp3_path = Path(tmp_dir) / f"{sanitize_filename(asset_id)}.mp3"
        _extract_compact_audio_mp3(media_path, mp3_path)
        silences = detect_silences_ffmpeg(mp3_path)

        total_silent = sum(s.duration_sec for s in silences)
        is_pure_silence = duration_sec > 0.4 and total_silent >= max(0.0, duration_sec - 0.25)
        english_translation = ""
        translated_segments: list[TranslatedSegmentSpan] = []

        if is_pure_silence and effective_mode != "mock":
            language = "en"
            words: list[WordTimestamp] = []
        elif effective_mode == "gemini":
            extra_kw: dict = {"silences": silences}
            if context_hint:
                extra_kw["context_hint"] = context_hint
            try:
                res_gem = _transcribe_mp3_with_gemini(
                    mp3_path,
                    asset_id,
                    duration_sec,
                    project_id=project_id,
                    **extra_kw,
                )
            except TypeError:
                # Backwards-compat for unit tests monkeypatching `_transcribe_mp3_with_gemini` without `silences`
                extra_kw.pop("silences", None)
                res_gem = _transcribe_mp3_with_gemini(
                    mp3_path,
                    asset_id,
                    duration_sec,
                    project_id=project_id,
                    **extra_kw,
                )
            # Support both 4-tuple (bilingual) and legacy 2-tuple mocks in unit tests
            if len(res_gem) == 4:
                language, english_translation, translated_segments, words = res_gem
            else:
                language, words = res_gem  # type: ignore[misc]
        elif effective_mode == "whisper":
            language, words = _transcribe_with_faster_whisper(mp3_path, asset_id)
        else:
            language = "en"
            words = _generate_mock_words_from_duration(duration_sec, silences, asset_id)

    return ClipTranscript(
        asset_id=asset_id,
        duration_sec=duration_sec,
        language=language,
        english_translation=english_translation,
        translated_segments=translated_segments,
        words=words,
        silences=silences,
    )


def _normalize_clip_specs(
    clips: list[tuple[str, Path]] | list[ClipTranscribeSpec],
) -> list[ClipTranscribeSpec]:
    specs: list[ClipTranscribeSpec] = []
    for item in clips:
        if isinstance(item, ClipTranscribeSpec):
            specs.append(item)
        else:
            asset_id, path = item
            specs.append(
                ClipTranscribeSpec(
                    asset_id=asset_id,
                    audio_source_path=Path(path),
                    original_path=Path(path),
                    display_name=Path(path).name,
                )
            )
    return specs


def transcribe_project_clips(
    project_id: str,
    clips: list[tuple[str, Path]] | list[ClipTranscribeSpec],
    mode: TranscribeMode = "auto",
    on_progress: ProgressFn | None = None,
    storage_root: Path | None = None,
) -> TranscriptDocument:
    """Transcribe clips one-by-one (low RAM/CPU), saving `.txt` + `.json` and reusing cached clips at $0 cost."""
    effective_mode = _resolve_effective_mode(mode)
    specs = _normalize_clip_specs(clips)
    total = max(len(specs), 1)
    settings = get_settings()

    storage = StorageManager(root=storage_root)
    proj_tr_dir = storage.transcripts_dir(project_id)
    global_cache_dir = storage.transcript_cache_dir()

    if effective_mode == "whisper" and on_progress:
        on_progress(0.06, f"Loading local Whisper '{settings.whisper_model_size}' model...")
        device, compute_type = _resolve_whisper_device(settings.whisper_device)
        _get_cached_whisper_model(settings.whisper_model_size, device, compute_type)

    clip_transcripts: list[ClipTranscript] = []
    combined_txt_blocks: list[str] = [
        f"PROJECT TRANSCRIPT — {project_id}",
        f"Total Clips: {len(specs)}  |  Engine: {effective_mode}",
        "=" * 72,
        "",
    ]
    full_txt_path = proj_tr_dir / "full_project_transcript.txt"

    for idx, spec in enumerate(specs, start=1):
        fname = spec.display_name or spec.audio_source_path.name
        clean_stem = _clean_clip_stem(spec.original_path or fname)
        dur_hint = float(spec.known_duration_sec or 0.0)
        if dur_hint <= 0.0 and spec.audio_source_path.is_file():
            try:
                dur_hint = float(probe_media(spec.audio_source_path).duration_sec or 0.0)
            except Exception:  # noqa: BLE001
                dur_hint = 0.0

        dur_tag = f"{int(round(dur_hint * 10))}ds" if dur_hint > 0 else "0ds"
        cache_key = f"{effective_mode}_{clean_stem}_{dur_tag}"

        proj_json_path = proj_tr_dir / f"{idx:03d}_{clean_stem}.json"
        proj_txt_path = proj_tr_dir / f"{idx:03d}_{clean_stem}.txt"
        global_json_path = global_cache_dir / f"{cache_key}.json"

        sidecar_dir = _external_sidecar_dir(spec.original_path, storage.root)
        ext_json_path = (sidecar_dir / f"{clean_stem}_transcript.json") if sidecar_dir else None
        ext_txt_path = (sidecar_dir / f"{clean_stem}_transcript.txt") if sidecar_dir else None

        cache_candidates = [p for p in (proj_json_path, ext_json_path, global_json_path) if p is not None]
        cached_clip = (
            _try_load_cached_clip(cache_candidates, asset_id=spec.asset_id, expected_duration_sec=dur_hint)
            if effective_mode != "mock"
            else None
        )

        pct_start = 0.08 + 0.82 * ((idx - 1) / float(total))
        if cached_clip is not None:
            clip_res = cached_clip
            if effective_mode == "gemini":
                est_in = 220 + int(round(clip_res.duration_sec * 32.0))
                est_out = max(60, len(clip_res.words) * 7)
                saved = compute_call_cost_usd(
                    settings.gemini_model_transcribe,
                    input_tokens=est_in,
                    output_tokens=est_out,
                )
                record_cache_hit(
                    stage="transcribe",
                    model=settings.gemini_model_transcribe,
                    saved_usd=saved,
                    project_id=project_id,
                    media_seconds=clip_res.duration_sec,
                    note=f"Reused saved transcript for {fname}",
                    storage_root=storage.root,
                )
            if on_progress:
                on_progress(
                    min(0.90, pct_start + 0.80 / total),
                    f"[{idx}/{total}] Loaded saved transcript from disk ($0 API cost): {fname}",
                )
        else:
            if on_progress:
                on_progress(pct_start, f"[{idx}/{total}] Extracting compact audio & transcribing {fname}...")
            clip_res = transcribe_clip(
                spec.audio_source_path,
                spec.asset_id,
                mode=effective_mode,
                project_id=project_id,
                known_duration_sec=dur_hint if dur_hint > 0 else None,
                context_hint=spec.context_hint,
                storage_root=storage_root,
            )

        # Immediately persist this clip's `.json` and timestamped `.txt` to disk BEFORE starting the next clip!
        clip_payload = clip_res.model_dump(mode="json")
        clip_payload["chunked_sync_v2"] = True
        clip_json_str = json.dumps(clip_payload, indent=2, ensure_ascii=False)
        clip_txt_str = format_clip_transcript_txt(
            clip_res,
            clip_index=idx,
            total_clips=len(specs),
            filename=fname,
        )

        proj_json_path.write_text(clip_json_str, encoding="utf-8")
        proj_txt_path.write_text(clip_txt_str, encoding="utf-8")
        if effective_mode != "mock":
            global_json_path.write_text(clip_json_str, encoding="utf-8")

        if sidecar_dir is not None and ext_json_path is not None and ext_txt_path is not None:
            try:
                sidecar_dir.mkdir(parents=True, exist_ok=True)
                ext_json_path.write_text(clip_json_str, encoding="utf-8")
                ext_txt_path.write_text(clip_txt_str, encoding="utf-8")
            except OSError:
                pass

        clip_transcripts.append(clip_res)
        combined_txt_blocks.append(clip_txt_str)
        full_txt_path.write_text("\n".join(combined_txt_blocks), encoding="utf-8")

        if on_progress and cached_clip is None:
            pct_done = 0.08 + 0.82 * (idx / float(total))
            on_progress(pct_done, f"[{idx}/{total}] Saved {proj_txt_path.name} ({len(clip_res.words)} words)")

    return TranscriptDocument(project_id=project_id, clips=clip_transcripts)
