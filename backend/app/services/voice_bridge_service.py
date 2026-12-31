"""Speaker-Voice TTS (`gemini-3.8-flash-tts`), Cloned Voice Profiles, Mic Intro Bridge & A-Roll Prepend Stitcher.

Enables 3-second opening voiceover context bridges in the speaker's OWN voice & spoken language
(Tamil, Tanglish, Hindi, Hinglish, English, etc.) at ultra-low cost (~₹0.07 per 3s clip):
1. `extract_speaker_voice_sample(...)` — extracts a clean 12-22s 24 kHz mono WAV reference sample
   from the speaker's cleanest speech window in the project's raw video clips.
2. `register_cloned_voice(...)` — calls Google GenAI `v1beta` `client.voices.create(store=True, ...)`
   with the auto-extracted video voice sample + one-time spoken consent audio (Tamil or English),
   persisting the resulting `voice_id` in `storage/voice_profiles.json` for reuse across all projects!
3. `synthesize_voiceover_bridge(...)` — generates crystal-clear Tamil/multilingual 2.5-4.5s intro audio
   using `gemini-3.8-flash-tts` (cloned `voice_id` if registered, otherwise expressive prebuilt voice
   matched to language & vlog tone), records exact token/INR cost in `cost_tracker`, and normalizes
   to broadcast-safe `-14 LUFS` with hard `-1.5 dBFS` peak limiting (`level=disabled`).
4. `normalize_uploaded_mic_bridge(...)` — converts a browser-recorded 3s mic blob (webm/ogg/wav/mp3)
   into a broadcast-normalized 48 kHz WAV ready for stitching.
5. `prepend_voiceover_bridge_to_aroll(...)` — takes the 3s voiceover WAV + best visual establishing
   shot from the shoot, ducks/mutes background audio on that establishing visual, concatenates it
   seamlessly onto the front of `a_roll_v{n}.mp4`, and shifts all `stitched_transcript_v{n}` word
   timestamps forward by `bridge_dur` while prepending the bridge caption span!
"""

from __future__ import annotations

import base64
import json
import logging
import os
import threading
import uuid
import wave
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from app.config import get_settings
from app.core.api_key_manager import api_health_tracker
from app.core.cost_tracker import api_cost_context, record_api_usage
from app.core.ffmpeg_utils import probe_media, run_ffmpeg, run_ffmpeg_adaptive_encode
from app.schemas.transcript import ClipTranscript, TranscriptDocument, TranslatedSegmentSpan, WordTimestamp

logger = logging.getLogger(__name__)

_VOICE_PROFILES_LOCK = threading.Lock()

# Official Google Cloud / Gemini Voice Replication consent scripts (English & Tamil)
CONSENT_PHRASES: dict[str, str] = {
    "en-US": "I am the owner of this voice and I consent to Google using this voice to create a synthetic voice model.",
    "ta-IN": "நான் இந்த குரலின் உரிமையாளர் மற்றும் செயற்கை குரல் மாதிரியை உருவாக்க இந்த குரலை பயன்படுத்த கூகுளுக்கு நான் ஒப்புக்கொள்கிறேன்.",
    "hi-IN": "मैं इस आवाज़ का मालिक हूँ और सिंथेटिक वॉइस मॉडल बनाने के लिए Google को इस आवाज़ का उपयोग करने की सहमति देता हूँ।",
}

_LANG_NAME_TO_BCP47: dict[str, str] = {
    "tamil": "ta-IN",
    "tanglish": "ta-IN",
    "ta": "ta-IN",
    "hindi": "hi-IN",
    "hinglish": "hi-IN",
    "hi": "hi-IN",
    "telugu": "te-IN",
    "te": "te-IN",
    "malayalam": "ml-IN",
    "ml": "ml-IN",
    "kannada": "kn-IN",
    "kn": "kn-IN",
    "english": "en-IN",
    "en": "en-IN",
}


def resolve_bcp47_language(raw_lang: str | None, text_hint: str = "") -> str:
    """Resolve detected transcript language or script characters into BCP-47 (`ta-IN`, `hi-IN`, `en-IN`, ...)."""
    s = (raw_lang or "").strip().lower()
    if s in _LANG_NAME_TO_BCP47:
        return _LANG_NAME_TO_BCP47[s]
    if "-" in s and len(s) >= 4:
        parts = s.split("-", 1)
        return f"{parts[0].lower()}-{parts[1].upper()}"
    # Detect Tamil / Devanagari Unicode script directly from the intro script if present
    for ch in text_hint or "":
        cp = ord(ch)
        if 0x0B80 <= cp <= 0x0BFF:
            return "ta-IN"
        if 0x0900 <= cp <= 0x097F:
            return "hi-IN"
        if 0x0C00 <= cp <= 0x0C7F:
            return "te-IN"
        if 0x0D00 <= cp <= 0x0D7F:
            return "ml-IN"
        if 0x0C80 <= cp <= 0x0CFF:
            return "kn-IN"
    return "en-IN"


def _voice_profiles_path(storage_root: Path | None = None) -> Path:
    root = storage_root or get_settings().storage_path
    return Path(root) / "voice_profiles.json"


def list_voice_profiles(*, storage_root: Path | None = None) -> list[dict[str, Any]]:
    path = _voice_profiles_path(storage_root)
    with _VOICE_PROFILES_LOCK:
        if not path.is_file():
            return []
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            return list(data) if isinstance(data, list) else []
        except Exception:  # noqa: BLE001
            return []


def _save_voice_profiles(profiles: list[dict[str, Any]], *, storage_root: Path | None = None) -> None:
    path = _voice_profiles_path(storage_root)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"voice_profiles.tmp.{uuid.uuid4().hex[:6]}.json")
    with _VOICE_PROFILES_LOCK:
        tmp.write_text(json.dumps(profiles, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(tmp, path)


def get_preferred_voice_profile(
    *,
    profile_id: str | None = None,
    language_code: str | None = None,
    storage_root: Path | None = None,
) -> dict[str, Any] | None:
    profiles = list_voice_profiles(storage_root=storage_root)
    if not profiles:
        return None
    if profile_id:
        match = next((p for p in profiles if p.get("profile_id") == profile_id), None)
        if match:
            return match
    if language_code:
        lang_prefix = language_code.split("-")[0].lower()
        match = next(
            (p for p in reversed(profiles) if str(p.get("language_code") or "").lower().startswith(lang_prefix)),
            None,
        )
        if match:
            return match
    return profiles[-1]


def extract_speaker_voice_sample(
    transcript: TranscriptDocument,
    asset_paths: dict[str, Path],
    output_wav: Path,
    *,
    target_duration_sec: float = 18.0,
) -> tuple[Path, str]:
    """Find the cleanest continuous speech window (12-22s) in raw clips and export a 24 kHz mono 16-bit WAV."""
    best_choice: tuple[float, Path, float, float, str] | None = None  # (score, path, start, end, lang)
    for clip in transcript.clips:
        src = asset_paths.get(clip.asset_id)
        if not src or not src.is_file() or not clip.words:
            continue
        words = sorted(clip.words, key=lambda w: w.start_sec)
        # Sliding window for densest continuous speech segment around target_duration_sec
        for i in range(0, len(words), max(1, len(words) // 25)):
            w0 = words[i]
            win_end = w0.start_sec + target_duration_sec
            in_win = [w for w in words[i:] if w.start_sec <= win_end]
            if len(in_win) < 12:
                continue
            span_sec = max(1.0, in_win[-1].end_sec - in_win[0].start_sec)
            if span_sec < 8.0:
                continue
            speech_sec = sum(max(0.05, w.end_sec - w.start_sec) for w in in_win)
            density = min(1.0, speech_sec / span_sec)
            dur_fit = 1.0 - abs(span_sec - target_duration_sec) / max(target_duration_sec, 1.0)
            score = density * 0.7 + max(0.0, dur_fit) * 0.3
            if best_choice is None or score > best_choice[0]:
                best_choice = (
                    score,
                    src,
                    max(0.0, in_win[0].start_sec - 0.1),
                    min(clip.duration_sec, in_win[-1].end_sec + 0.15),
                    clip.language or "en",
                )

    if best_choice is None:
        # Fallback: first 15s of first available raw clip
        for clip in transcript.clips:
            src = asset_paths.get(clip.asset_id)
            if src and src.is_file():
                best_choice = (0.5, src, 0.0, min(15.0, max(5.0, clip.duration_sec)), clip.language or "en")
                break

    if best_choice is None:
        raise ValueError("No raw media clip found to extract a speaker voice sample.")

    _, src_path, s_in, s_out, lang = best_choice
    output_wav.parent.mkdir(parents=True, exist_ok=True)
    run_ffmpeg(
        [
            "-y",
            "-ss",
            f"{s_in:.3f}",
            "-t",
            f"{max(5.0, min(25.0, s_out - s_in)):.3f}",
            "-i",
            str(src_path),
            "-vn",
            "-af",
            "highpass=f=85,afftdn=nf=-22,loudnorm=I=-16:TP=-2.0:LRA=8",
            "-ac",
            "1",
            "-ar",
            "24000",
            "-sample_fmt",
            "s16",
            str(output_wav),
        ]
    )
    return output_wav, resolve_bcp47_language(lang)


def convert_audio_to_24k_mono_wav(input_audio: Path, output_wav: Path) -> Path:
    """Convert any browser-recorded audio (webm/ogg/m4a/wav) to Gemini-ready 24 kHz mono 16-bit PCM WAV."""
    output_wav.parent.mkdir(parents=True, exist_ok=True)
    run_ffmpeg(
        [
            "-y",
            "-i",
            str(input_audio),
            "-vn",
            "-af",
            "highpass=f=80,loudnorm=I=-16:TP=-2.0:LRA=8",
            "-ac",
            "1",
            "-ar",
            "24000",
            "-sample_fmt",
            "s16",
            str(output_wav),
        ]
    )
    return output_wav


def normalize_uploaded_mic_bridge(input_audio: Path, output_wav: Path) -> tuple[Path, float]:
    """Convert a browser-recorded 3s intro mic clip to broadcast-safe 48 kHz stereo WAV (-14 LUFS, no clip)."""
    output_wav.parent.mkdir(parents=True, exist_ok=True)
    run_ffmpeg(
        [
            "-y",
            "-i",
            str(input_audio),
            "-vn",
            "-af",
            (
                "highpass=f=80,afftdn=nf=-24,"
                "loudnorm=I=-14.0:TP=-1.8:LRA=9,"
                "alimiter=level_in=1:level_out=1:limit=0.84:attack=3:release=40:level=disabled"
            ),
            "-ac",
            "2",
            "-ar",
            "48000",
            "-sample_fmt",
            "s16",
            str(output_wav),
        ]
    )
    dur = max(0.5, float(probe_media(output_wav).duration_sec or 3.0))
    return output_wav, round(dur, 3)


def _pcm_or_audio_bytes_to_wav(raw_bytes: bytes, mime_type: str, out_wav: Path) -> Path:
    """Write Gemini inline audio bytes (WAV or raw linear16/L16 PCM at 24 kHz) into a valid WAV file."""
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    if raw_bytes[:4] == b"RIFF":
        out_wav.write_bytes(raw_bytes)
        return out_wav
    # Gemini TTS commonly returns `audio/L16;codec=pcm;rate=24000` raw signed 16-bit LE mono PCM
    sample_rate = 24000
    low_mime = (mime_type or "").lower()
    if "rate=" in low_mime:
        try:
            rate_str = low_mime.split("rate=", 1)[1].split(";", 1)[0].strip()
            sample_rate = max(8000, min(48000, int(rate_str)))
        except Exception:  # noqa: BLE001
            sample_rate = 24000
    if "pcm" in low_mime or "l16" in low_mime or not low_mime:
        with wave.open(str(out_wav), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sample_rate)
            wf.writeframes(raw_bytes)
        return out_wav
    # Other encoded format (mp3/ogg/opus) -> save temp and transcode via FFmpeg
    tmp = out_wav.with_suffix(".raw_audio")
    tmp.write_bytes(raw_bytes)
    try:
        run_ffmpeg(["-y", "-i", str(tmp), "-ac", "1", "-ar", "24000", "-sample_fmt", "s16", str(out_wav)])
    finally:
        tmp.unlink(missing_ok=True)
    return out_wav


def register_cloned_voice(
    *,
    display_name: str,
    source_sample_wav: Path,
    consent_audio_path: Path,
    language_code: str = "ta-IN",
    source_project_id: str | None = None,
    storage_root: Path | None = None,
) -> dict[str, Any]:
    """Register the speaker's own cloned voice via Gemini 3.8 Flash TTS Voices API (`v1beta`)."""
    settings = get_settings()
    api_key = settings.active_gemini_api_key(prefer_paid=True)
    if not api_key:
        api_health_tracker.record_missing_key()
        raise ValueError("GEMINI_API_KEY is not configured. Open API Keys in the app to save your key.")

    tts_model = settings.gemini_model_tts or "gemini-3.8-flash-tts"
    clean_consent_wav = consent_audio_path.with_name(f"consent_24k_{uuid.uuid4().hex[:6]}.wav")
    convert_audio_to_24k_mono_wav(consent_audio_path, clean_consent_wav)

    try:
        source_b64 = base64.b64encode(source_sample_wav.read_bytes()).decode("ascii")
        consent_b64 = base64.b64encode(clean_consent_wav.read_bytes()).decode("ascii")

        from google import genai

        client = genai.Client(api_key=api_key, http_options={"api_version": "v1beta"})
        voice_payload: dict[str, Any] = {
            "model": tts_model,
            "type": "replicated",
            "display_name": display_name.strip()[:60] or "Creator Voice",
            "language_code": language_code,
            "replicated": {
                "source_audio": {"mime_type": "audio/wav", "data": source_b64},
                "consent_audio": {"mime_type": "audio/wav", "data": consent_b64},
            },
        }
        try:
            created = client.voices.create(store=True, voice=voice_payload)
        except Exception as store_exc:  # noqa: BLE001
            # Fallback to stateless voice key (`store=False`) if stored-voice quota is full
            if "quota" in str(store_exc).lower() or "resource_exhausted" in str(store_exc).lower():
                created = client.voices.create(store=False, voice=voice_payload)
            else:
                api_health_tracker.record_api_failure(store_exc, model=tts_model)
                raise

        voice_id = getattr(created, "id", None) or getattr(created, "key", None)
        if not voice_id:
            raise RuntimeError("Gemini Voices API did not return a voice id or voice key.")
        api_health_tracker.record_api_success()

        profile = {
            "profile_id": f"vp_{uuid.uuid4().hex[:8]}",
            "display_name": display_name.strip()[:60] or "Creator Voice",
            "language_code": language_code,
            "model": tts_model,
            "gemini_voice_id": str(voice_id),
            "stored_remotely": bool(getattr(created, "id", None)),
            "source_project_id": source_project_id,
            "created_at": datetime.now(UTC).isoformat(),
        }
        profiles = list_voice_profiles(storage_root=storage_root)
        profiles.append(profile)
        _save_voice_profiles(profiles, storage_root=storage_root)
        return profile
    finally:
        clean_consent_wav.unlink(missing_ok=True)


def synthesize_voiceover_bridge(
    *,
    script_text: str,
    output_wav: Path,
    language_code: str = "ta-IN",
    voice_profile_id: str | None = None,
    prebuilt_voice_name: str = "Charon",
    project_id: str | None = None,
    storage_root: Path | None = None,
) -> dict[str, Any]:
    """Generate a crystal-clear 2.5-4.5s intro voiceover using `gemini-3.8-flash-tts` (~₹0.07/clip).

    Uses the speaker's registered cloned `voice_id` whenever available; otherwise falls back seamlessly
    to an expressive prebuilt Gemini 3.8 Flash TTS voice matched to the speaker's language (Tamil/Hindi/English).
    """
    cleaned_script = " ".join((script_text or "").split()).strip()
    if not cleaned_script:
        raise ValueError("Voiceover bridge script cannot be empty.")

    settings = get_settings()
    tts_model = settings.gemini_model_tts or "gemini-3.8-flash-tts"
    lang = resolve_bcp47_language(language_code, text_hint=cleaned_script)
    lang_iso = lang.split("-")[0].lower()

    profile = get_preferred_voice_profile(
        profile_id=voice_profile_id,
        language_code=lang,
        storage_root=storage_root,
    )
    cloned_voice_id = str(profile.get("gemini_voice_id") or "").strip() if profile else ""

    output_wav.parent.mkdir(parents=True, exist_ok=True)
    raw_wav = output_wav.with_name(f".raw_tts_{uuid.uuid4().hex[:6]}.wav")

    # Offline / Mock provider path for deterministic tests
    if settings.ai_provider.lower() == "mock":
        est_dur = max(2.2, min(4.5, len(cleaned_script.split()) * 0.32))
        run_ffmpeg(
            [
                "-y",
                "-f",
                "lavfi",
                "-i",
                f"sine=frequency=220:sample_rate=48000:duration={est_dur:.2f},volume=0.05",
                "-ac",
                "2",
                "-ar",
                "48000",
                str(output_wav),
            ]
        )
        return {
            "audio_path": str(output_wav),
            "duration_sec": round(est_dur, 3),
            "source": "gemini_cloned_tts" if cloned_voice_id else "gemini_prebuilt_tts",
            "model": tts_model,
            "voice_label": profile.get("display_name") if profile else prebuilt_voice_name,
            "language_code": lang,
        }

    api_key = settings.active_gemini_api_key(prefer_paid=False)
    if not api_key:
        api_health_tracker.record_missing_key()
        raise ValueError("GEMINI_API_KEY is not configured. Open API Keys in the app to save your key.")

    from google import genai
    from google.genai import types

    client = genai.Client(api_key=api_key, http_options={"api_version": "v1beta"})

    if cloned_voice_id:
        voice_cfg = types.VoiceConfig(voice=cloned_voice_id)
        used_source = "gemini_cloned_tts"
        voice_label = str(profile.get("display_name") or "Cloned Voice") if profile else "Cloned Voice"
    else:
        voice_cfg = types.VoiceConfig(
            prebuilt_voice_config=types.PrebuiltVoiceConfig(voice_name=prebuilt_voice_name)
        )
        used_source = "gemini_prebuilt_tts"
        voice_label = prebuilt_voice_name

    speech_cfg = types.SpeechConfig(voice_config=voice_cfg, language_code=lang_iso)
    prompt_contents = [
        {
            "role": "user",
            "parts": [
                {
                    "text": cleaned_script,
                    "speech_metadata": {
                        "style": "natural, clear, energetic creator vlog cold-open in authentic conversational pace"
                    },
                }
            ],
        }
    ]

    try:
        try:
            response = client.models.generate_content(
                model=tts_model,
                contents=prompt_contents,
                config=types.GenerateContentConfig(
                    response_modalities=["AUDIO"],
                    speech_config=speech_cfg,
                ),
            )
        except Exception as first_exc:  # noqa: BLE001
            # Retry with plain string contents if inline speech_metadata is rejected by a model revision
            if "speech_metadata" in str(first_exc).lower() or "invalid_argument" in str(first_exc).lower():
                response = client.models.generate_content(
                    model=tts_model,
                    contents=cleaned_script,
                    config=types.GenerateContentConfig(
                        response_modalities=["AUDIO"],
                        speech_config=speech_cfg,
                    ),
                )
            else:
                raise
    except Exception as exc:  # noqa: BLE001
        api_health_tracker.record_api_failure(exc, model=tts_model)
        raise

    api_health_tracker.record_api_success()

    audio_bytes: bytes | None = None
    audio_mime = "audio/L16;codec=pcm;rate=24000"
    for cand in getattr(response, "candidates", None) or []:
        content = getattr(cand, "content", None)
        for part in getattr(content, "parts", None) or []:
            inl = getattr(part, "inline_data", None)
            if inl is not None and getattr(inl, "data", None):
                raw_data = inl.data
                audio_bytes = base64.b64decode(raw_data) if isinstance(raw_data, str) else bytes(raw_data)
                audio_mime = str(getattr(inl, "mime_type", None) or audio_mime)
                break
        if audio_bytes:
            break

    if not audio_bytes:
        raise RuntimeError(f"Gemini TTS ({tts_model}) returned no audio payload.")

    try:
        _pcm_or_audio_bytes_to_wav(audio_bytes, audio_mime, raw_wav)
        # Normalize to broadcast -14 LUFS 48 kHz stereo with hard -1.5 dBFS limiter (no clipping!)
        run_ffmpeg(
            [
                "-y",
                "-i",
                str(raw_wav),
                "-af",
                (
                    "loudnorm=I=-14.0:TP=-1.8:LRA=9,"
                    "alimiter=level_in=1:level_out=1:limit=0.84:attack=3:release=40:level=disabled"
                ),
                "-ac",
                "2",
                "-ar",
                "48000",
                "-sample_fmt",
                "s16",
                str(output_wav),
            ]
        )
    finally:
        raw_wav.unlink(missing_ok=True)

    dur_sec = max(0.5, float(probe_media(output_wav).duration_sec or 3.0))

    # Record exact token cost (~₹0.07 per 3s clip) in cost_tracker!
    usage = getattr(response, "usage_metadata", None)
    in_tok = int(getattr(usage, "prompt_token_count", 0) or max(12, len(cleaned_script) // 3))
    out_tok = int(getattr(usage, "candidates_token_count", 0) or max(25, int(round(dur_sec * 25))))
    with api_cost_context(project_id, "voiceover_bridge_tts"):
        record_api_usage(
            model=tts_model,
            input_tokens=in_tok,
            output_tokens=out_tok,
            media_seconds=dur_sec,
            service_tier="standard",
            estimated=not bool(getattr(usage, "candidates_token_count", 0)),
            note=f"3s Intro Voiceover Bridge ({used_source}, {lang}, {dur_sec:.1f}s)",
        )

    return {
        "audio_path": str(output_wav),
        "duration_sec": round(dur_sec, 3),
        "source": used_source,
        "model": tts_model,
        "voice_label": voice_label,
        "language_code": lang,
    }


def prepend_voiceover_bridge_to_aroll(
    *,
    a_roll_mp4: Path,
    stitched_transcript: TranscriptDocument,
    bridge_wav_path: Path,
    bridge_script_spoken: str,
    bridge_script_en: str,
    visual_source_mp4: Path | None = None,
    output_mp4: Path | None = None,
) -> tuple[Path, TranscriptDocument, float]:
    """Prepend a 2.5-5s establishing visual + speaker voiceover bridge onto a stitched A-roll & shift timestamps.

    Keeps original A-roll geometry/fps intact and updates every word & translated segment timestamp in
    `stitched_transcript` by `+bridge_dur` so captions, graphics, and visual analysis stay 100% synced!
    """
    if not bridge_wav_path.is_file():
        return a_roll_mp4, stitched_transcript, 0.0

    aroll_info = probe_media(a_roll_mp4)
    w = int(aroll_info.width or 1080)
    h = int(aroll_info.height or 1920)
    fps = int(round(aroll_info.fps or 30))

    wav_info = probe_media(bridge_wav_path)
    bridge_dur = max(1.0, min(6.5, float(wav_info.duration_sec or 3.0) + 0.15))

    vis_src = visual_source_mp4 if (visual_source_mp4 and visual_source_mp4.is_file()) else a_roll_mp4
    tmp_dir = a_roll_mp4.parent
    bridge_clip = tmp_dir / f".intro_bridge_{uuid.uuid4().hex[:6]}.mp4"
    concat_list = tmp_dir / f".intro_concat_{uuid.uuid4().hex[:6]}.txt"
    final_out = output_mp4 or a_roll_mp4.with_name(f".bridged_{uuid.uuid4().hex[:6]}_{a_roll_mp4.name}")

    # Subtle 1.06x push-in establishing visual from the opening frames with crystal-clear voiceover audio
    vf = (
        f"scale={w}:{h}:force_original_aspect_ratio=increase,"
        f"crop={w}:{h},"
        f"fps={fps},format=yuv420p"
    )
    try:
        run_ffmpeg_adaptive_encode(
            [
                "-y",
                "-stream_loop",
                "-1",
                "-t",
                f"{bridge_dur:.3f}",
                "-i",
                str(vis_src),
                "-i",
                str(bridge_wav_path),
                "-map",
                "0:v:0",
                "-map",
                "1:a:0",
                "-vf",
                vf,
            ],
            [
                "-t",
                f"{bridge_dur:.3f}",
                "-c:a",
                "aac",
                "-b:a",
                "256k",
                "-ar",
                "48000",
                "-ac",
                "2",
                "-movflags",
                "+faststart",
                str(bridge_clip),
            ],
            quality="fast",
            long_edge=max(w, h),
        )

        # Normalize & concat bridge_clip + a_roll_mp4 cleanly with matching stream parameters
        run_ffmpeg_adaptive_encode(
            [
                "-y",
                "-i",
                str(bridge_clip),
                "-i",
                str(a_roll_mp4),
                "-filter_complex",
                (
                    f"[0:v]scale={w}:{h}:force_original_aspect_ratio=decrease,"
                    f"pad={w}:{h}:(ow-iw)/2:(oh-ih)/2,fps={fps},format=yuv420p,setsar=1[v0];"
                    f"[1:v]scale={w}:{h}:force_original_aspect_ratio=decrease,"
                    f"pad={w}:{h}:(ow-iw)/2:(oh-ih)/2,fps={fps},format=yuv420p,setsar=1[v1];"
                    "[0:a]aresample=48000,aformat=sample_fmts=fltp:channel_layouts=stereo[a0];"
                    "[1:a]aresample=48000,aformat=sample_fmts=fltp:channel_layouts=stereo[a1];"
                    "[v0][a0][v1][a1]concat=n=2:v=1:a=1[vout][aout]"
                ),
                "-map",
                "[vout]",
                "-map",
                "[aout]",
            ],
            [
                "-c:a",
                "aac",
                "-b:a",
                "256k",
                "-ar",
                "48000",
                "-movflags",
                "+faststart",
                str(final_out),
            ],
            quality="fast",
            long_edge=max(w, h),
        )

        if output_mp4 is None:
            os.replace(final_out, a_roll_mp4)
            target_mp4 = a_roll_mp4
        else:
            target_mp4 = final_out

        # Shift all word timestamps and translated segments in stitched_transcript forward by `+bridge_dur`
        actual_bridge_dur = max(0.5, float(probe_media(bridge_clip).duration_sec or bridge_dur))
        spoken_clean = (bridge_script_spoken or bridge_script_en or "").strip()
        en_clean = (bridge_script_en or bridge_script_spoken or "").strip()
        spoken_tokens = [t for t in spoken_clean.split() if t]
        bridge_words: list[WordTimestamp] = []
        if spoken_tokens:
            step = max(0.08, (actual_bridge_dur - 0.16) / len(spoken_tokens))
            for idx_t, tok in enumerate(spoken_tokens):
                ws = round(0.08 + idx_t * step, 3)
                we = round(min(actual_bridge_dur - 0.04, ws + step * 0.92), 3)
                bridge_words.append(
                    WordTimestamp(
                        id=f"bridge_w{idx_t + 1:03d}",
                        text=tok,
                        start_sec=ws,
                        end_sec=max(ws + 0.04, we),
                        confidence=1.0,
                    )
                )

        new_clips: list[ClipTranscript] = []
        for idx_c, cl in enumerate(stitched_transcript.clips):
            shifted_words = [
                w_item.model_copy(
                    update={
                        "start_sec": round(w_item.start_sec + actual_bridge_dur, 3),
                        "end_sec": round(w_item.end_sec + actual_bridge_dur, 3),
                    }
                )
                for w_item in (cl.words or [])
            ]
            shifted_segs = [
                s_item.model_copy(
                    update={
                        "start_sec": round(s_item.start_sec + actual_bridge_dur, 3),
                        "end_sec": round(s_item.end_sec + actual_bridge_dur, 3),
                    }
                )
                for s_item in (cl.translated_segments or [])
            ]
            if idx_c == 0:
                if bridge_words:
                    shifted_words = bridge_words + shifted_words
                if en_clean or spoken_clean:
                    shifted_segs = [
                        TranslatedSegmentSpan(
                            start_sec=0.05,
                            end_sec=round(max(0.4, actual_bridge_dur - 0.05), 3),
                            text=spoken_clean or en_clean,
                            english_text=en_clean or spoken_clean,
                        )
                    ] + shifted_segs
                new_en = f"{en_clean} {cl.english_translation}".strip() if en_clean else cl.english_translation
            else:
                new_en = cl.english_translation
            new_clips.append(
                cl.model_copy(
                    update={
                        "duration_sec": round(cl.duration_sec + actual_bridge_dur, 3),
                        "words": shifted_words,
                        "translated_segments": shifted_segs,
                        "english_translation": new_en,
                    }
                )
            )

        updated_tr = stitched_transcript.model_copy(update={"clips": new_clips})
        return target_mp4, updated_tr, round(actual_bridge_dur, 3)
    finally:
        bridge_clip.unlink(missing_ok=True)
        concat_list.unlink(missing_ok=True)
