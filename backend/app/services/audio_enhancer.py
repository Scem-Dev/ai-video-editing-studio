"""Stage-Mic, Hall Broadcast & Expo Foreground Voice Isolation ($0 local FFmpeg + Silero VAD v6 + STFT)."""

from __future__ import annotations

import math
import tempfile
from pathlib import Path
from typing import Any, Literal

import numpy as np

from app.core.ffmpeg_utils import probe_media, run_ffmpeg

AudioEnhancePreset = Literal[
    "off",
    "studio_light",
    "stage_mic_hall",
    "expo_crowd_isolate",
    "agency_broadcast",
]

VALID_AUDIO_PRESETS: tuple[str, ...] = (
    "off",
    "studio_light",
    "stage_mic_hall",
    "expo_crowd_isolate",
    "agency_broadcast",
)


def build_dialogue_enhance_filter(preset: str = "stage_mic_hall") -> str | None:
    """Return the FFmpeg audio filtergraph chain for dialogue speech enhancement ($0 local)."""
    key = (preset or "stage_mic_hall").strip().lower()
    if key == "off":
        return None
    if key == "studio_light":
        return (
            "highpass=f=75:poles=2,"
            "afftdn=nr=10:nf=-35:tn=1,"
            "equalizer=f=3000:t=q:w=1.2:g=1.6,"
            "acompressor=threshold=-18dB:ratio=2.2:attack=15:release=160:makeup=1.5"
        )
    if key == "expo_crowd_isolate":
        # Light post-isolation polish applied AFTER Silero VAD + proximity STFT isolation (no heavy noise pumping!)
        return (
            "highpass=f=82:poles=2,"
            "lowpass=f=14500,"
            "equalizer=f=180:t=q:w=1.1:g=1.2,"
            "equalizer=f=330:t=q:w=1.25:g=-2.4,"
            "equalizer=f=3200:t=q:w=1.15:g=2.2,"
            "equalizer=f=8000:t=q:w=1.2:g=1.0,"
            "acompressor=threshold=-16dB:ratio=2.0:attack=12:release=140:makeup=1.0,"
            "alimiter=limit=0.94:attack=2:release=45:level=disabled"
        )
    if key == "agency_broadcast":
        # Tight commercial ad voice clarity (LRA ~3.5 LU, crisp 3.4kHz presence, warm 175Hz chest, subtle 8kHz air)
        return (
            "highpass=f=85:poles=2,"
            "lowpass=f=14500,"
            "afftdn=nr=12:nf=-34:tn=1,"
            "agate=threshold=0.025:ratio=2.0:range=0.30:attack=10:release=170,"
            "equalizer=f=175:t=q:w=1.1:g=1.6,"
            "equalizer=f=340:t=q:w=1.3:g=-2.6,"
            "equalizer=f=3400:t=q:w=1.1:g=3.0,"
            "equalizer=f=8200:t=q:w=1.2:g=1.5,"
            "acompressor=threshold=-20dB:ratio=4.0:attack=4:release=75:makeup=2.8,"
            "alimiter=limit=0.92:attack=2:release=40:level=disabled"
        )
    # Default: `stage_mic_hall` — gentle downward expander + FFT denoise + balanced compression (zero PA pumping!)
    return (
        "highpass=f=85:poles=2,"
        "lowpass=f=14200,"
        "afftdn=nr=14:nf=-32:tn=1,"
        "agate=threshold=0.028:ratio=2.2:range=0.28:attack=10:release=180,"
        "equalizer=f=175:t=q:w=1.1:g=1.3,"
        "equalizer=f=330:t=q:w=1.2:g=-3.0,"
        "equalizer=f=3250:t=q:w=1.15:g=2.4,"
        "equalizer=f=8000:t=q:w=1.2:g=1.1,"
        "acompressor=threshold=-16dB:ratio=2.3:attack=10:release=130:makeup=1.4,"
        "alimiter=limit=0.93:attack=2:release=45:level=disabled"
    )


def _smooth_envelope(env: np.ndarray, attack_frames: float, release_frames: float) -> np.ndarray:
    """Apply asymmetric fast-attack / smooth-release one-pole envelope follower to avoid pumping or chopped words."""
    out = np.empty_like(env, dtype=np.float32)
    if len(env) == 0:
        return out
    a_att = 1.0 - math.exp(-1.0 / max(0.25, float(attack_frames)))
    a_rel = 1.0 - math.exp(-1.0 / max(0.5, float(release_frames)))
    cur = float(env[0])
    for i in range(len(env)):
        target = float(env[i])
        alpha = a_att if target > cur else a_rel
        cur = cur + alpha * (target - cur)
        out[i] = cur
    return out


def _compute_silero_vad_probs(mono_16k: np.ndarray) -> np.ndarray | None:
    """Compute per-32ms speech probability using bundled local Silero VAD v6 ONNX ($0, no PyTorch)."""
    try:
        from faster_whisper.vad import get_vad_model

        if len(mono_16k) < 512:
            return None
        win = 512
        rem = len(mono_16k) % win
        padded = np.pad(mono_16k, (0, win - rem)) if rem else mono_16k
        model = get_vad_model()
        probs = np.asarray(model(padded.astype(np.float32)), dtype=np.float32).reshape(-1)
        return probs
    except Exception:  # noqa: BLE001
        return None


def isolate_foreground_voice_array(
    audio_48k: np.ndarray,
    *,
    sr: int = 48000,
    ambience_mix: float = 0.10,
    pause_attenuation_db: float = -15.0,
) -> tuple[np.ndarray, dict[str, float]]:
    """Isolate close-mic foreground speaker from distant expo PA announcements & crowd chatter ($0 local).

    Combines:
      1. Silero VAD v6 neural speech probability (32ms frames)
      2. Close-mic proximity warmth band (120-1350 Hz) vs distant PA/crowd loudness discrimination
      3. Adaptive spectral subtraction / Wiener denoising learned from actual hall/crowd/PA frames
      4. Smooth asymmetric hangover gating (zero chopped syllables) + natural ~10% light ambience blend
         so the event still feels alive and never drops into robotic dead silence.
    """
    from scipy.signal import butter, istft, sosfiltfilt, stft

    x = np.nan_to_num(np.asarray(audio_48k, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    if x.ndim == 2:
        mono = np.mean(x, axis=1, dtype=np.float32)
    else:
        mono = x.reshape(-1)
        x = mono[:, None]

    n_samples = len(mono)
    if n_samples < int(sr * 0.25):
        return x, {"fg_ratio": 1.0, "est_bg_reduction_db": 0.0, "ambience_mix": float(ambience_mix)}

    # 1. Downsample to 16 kHz (3:1 integer decimation for 48 kHz) for Silero VAD v6
    if sr == 48000:
        sos_aa = butter(4, 7200.0 / (sr * 0.5), btype="low", output="sos")
        mono_16k = sosfiltfilt(sos_aa, mono)[::3].astype(np.float32)
    else:
        from scipy.signal import resample_poly

        g = math.gcd(sr, 16000)
        mono_16k = resample_poly(mono, 16000 // g, sr // g).astype(np.float32)

    vad_probs_32ms = _compute_silero_vad_probs(mono_16k)

    # 2. High-res STFT at native 48 kHz (nperseg=1024 -> 21.3ms, hop=256 -> 5.33ms for butter-smooth envelopes)
    nperseg = 1024
    hop = 256
    noverlap = nperseg - hop
    freqs, times, Zxx = stft(mono, fs=sr, window="hann", nperseg=nperseg, noverlap=noverlap, boundary="zeros")
    mag = np.abs(Zxx).astype(np.float32)
    n_freqs, n_frames = mag.shape

    # Interpolate Silero VAD probabilities onto the 5.33ms STFT frame grid
    if vad_probs_32ms is not None and len(vad_probs_32ms) > 1:
        vad_times = (np.arange(len(vad_probs_32ms), dtype=np.float32) + 0.5) * (512.0 / 16000.0)
        vad_stft = np.interp(times, vad_times, vad_probs_32ms).astype(np.float32)
    else:
        vad_stft = np.ones(n_frames, dtype=np.float32) * 0.6

    # 3. Close-mic proximity band (120-1350 Hz) vs distant PA-horn band (1400-3600 Hz)
    prox_mask = (freqs >= 120.0) & (freqs <= 1350.0)
    pa_mask = (freqs >= 1400.0) & (freqs <= 3600.0)
    prox_rms = np.sqrt(np.mean(mag[prox_mask, :] ** 2, axis=0) + 1e-12)
    pa_rms = np.sqrt(np.mean(mag[pa_mask, :] ** 2, axis=0) + 1e-12)
    prox_db = 20.0 * np.log10(prox_rms + 1e-8)

    # Smooth proximity energy over ~90ms (~17 STFT frames) so brief inter-syllable dips stay foreground
    k_win = min(17, max(3, n_frames // 4))
    kernel = np.ones(k_win, dtype=np.float32) / float(k_win)
    prox_db_smooth = np.convolve(prox_db, kernel, mode="same").astype(np.float32)

    # Estimate foreground speaker reference level vs background hall/crowd/PA level
    vad_hi = vad_stft >= 0.45
    if int(np.sum(vad_hi)) >= max(8, int(n_frames * 0.08)):
        fg_ref_db = float(np.percentile(prox_db_smooth[vad_hi], 82))
    else:
        fg_ref_db = float(np.percentile(prox_db_smooth, 85))
    bg_ref_db = float(np.percentile(prox_db_smooth, 18))
    sep_db = max(0.0, fg_ref_db - bg_ref_db)

    # Proximity threshold separates close foreground voice from distant PA loudspeaker announcements!
    margin_db = min(11.0, max(6.5, 0.54 * sep_db)) if sep_db >= 4.0 else 9.0
    thresh_db = fg_ref_db - margin_db

    # Soft logistic foreground proximity probability [0..1]
    prox_prob = 1.0 / (1.0 + np.exp(-np.clip((prox_db_smooth - thresh_db) / 2.6, -12.0, 12.0)))
    # Distant PA speakers often have loud nasal mid-highs relative to close-mic low-mids; gently penalize weak proximity
    ratio_db = 20.0 * np.log10((prox_rms + 1e-8) / (pa_rms + 1e-8))
    pa_penalty = np.where((ratio_db < -6.0) & (prox_db_smooth < fg_ref_db - 4.5), 0.35, 1.0).astype(np.float32)

    vad_gate = np.clip((vad_stft - 0.12) / 0.42, 0.0, 1.0).astype(np.float32)
    # Combine: if proximity is unmistakably loud (>= fg_ref_db - 4dB), keep it even if VAD briefly dips
    loud_override = np.clip((prox_db_smooth - (fg_ref_db - 4.5)) / 3.5, 0.0, 1.0)
    fg_raw = np.maximum(prox_prob * vad_gate * pa_penalty, loud_override)

    # Asymmetric hangover envelope: fast 16ms attack (~3 frames), smooth 210ms release (~40 frames)
    fg_env = _smooth_envelope(fg_raw.astype(np.float32), attack_frames=2.8, release_frames=39.0)
    fg_env = np.clip(fg_env, 0.0, 1.0)

    # 4. Learn actual expo hall + crowd + PA spectral profile from non-foreground frames
    bg_frames = fg_env < 0.30
    if int(np.sum(bg_frames)) < max(8, int(n_frames * 0.05)):
        # Fallback: take quietest 20% of proximity frames
        q20 = float(np.percentile(prox_db_smooth, 20))
        bg_frames = prox_db_smooth <= q20
    if not bool(np.any(bg_frames)):
        bg_frames = np.ones(n_frames, dtype=bool)

    # 75th percentile across background frames captures BOTH steady HVAC hum AND crowd/PA chatter peaks
    noise_spec = np.percentile(mag[:, bg_frames], 75, axis=1).astype(np.float32)
    # Gentle frequency smoothing to prevent narrow-band musical ringing
    if n_freqs >= 5:
        f_kern = np.array([0.15, 0.2, 0.3, 0.2, 0.15], dtype=np.float32)
        noise_spec = np.convolve(noise_spec, f_kern, mode="same").astype(np.float32)

    # 5. Adaptive Wiener / MMSE spectral suppression:
    #    - Under foreground speech (fg_env -> 1): mild suppression (alpha=0.80, floor=0.22) -> 100% natural voice!
    #    - During PA / crowd pauses (fg_env -> 0): stronger suppression (alpha=1.65, floor=0.10) + PA-horn tame
    alpha_t = (1.65 - 0.85 * fg_env)[None, :]  # (1, n_frames)
    floor_t = (0.10 + 0.12 * fg_env)[None, :]  # (1, n_frames)

    noise_pow = (noise_spec[:, None] ** 2) * (alpha_t**2)
    sig_pow = mag**2 + 1e-12
    # Wiener gain: max(floor, 1 - noise_pow / sig_pow)
    wiener_g = np.clip(1.0 - noise_pow / sig_pow, floor_t, 1.0).astype(np.float32)

    # Extra gentle PA-horn midrange duck (-4.5 dB around 1.2-2.8 kHz) ONLY on background frames
    pa_horn_band = ((freqs >= 1200.0) & (freqs <= 2800.0)).astype(np.float32)[:, None]
    pa_duck = 1.0 - (1.0 - fg_env[None, :]) * pa_horn_band * 0.42
    wiener_g *= pa_duck

    # Smooth time-domain foreground proximity gate (keeps floor at `pause_attenuation_db` e.g. -15 dB)
    floor_lin = float(10.0 ** (min(-3.0, float(pause_attenuation_db)) / 20.0))
    time_gain = (floor_lin + (1.0 - floor_lin) * fg_env).astype(np.float32)[None, :]

    total_gain = wiener_g * time_gain
    # Tiny temporal smoothing of gain mask (3 frames = 16ms) to eliminate any residual musical sparkle
    if n_frames >= 5:
        t_kern = np.array([0.2, 0.6, 0.2], dtype=np.float32)
        total_gain = np.apply_along_axis(lambda r: np.convolve(r, t_kern, mode="same"), 1, total_gain).astype(
            np.float32
        )

    # 6. Apply gain to every channel + blend controlled light natural ambience (`ambience_mix`, default 10%)
    amb_mix = float(max(0.0, min(0.35, ambience_mix)))
    # Band-limit the ambient bed (160-4200 Hz) so low HVAC boom & harsh screech stay out of the room feel
    sos_amb = butter(2, [160.0 / (sr * 0.5), min(0.92, 4200.0 / (sr * 0.5))], btype="bandpass", output="sos")

    out_channels: list[np.ndarray] = []
    for ch in range(x.shape[1]):
        ch_sig = x[:, ch]
        _, _, Zch = stft(ch_sig, fs=sr, window="hann", nperseg=nperseg, noverlap=noverlap, boundary="zeros")
        _, clean_ch = istft(Zch * total_gain, fs=sr, window="hann", nperseg=nperseg, noverlap=noverlap, boundary=True)
        clean_ch = clean_ch[:n_samples].astype(np.float32)
        if len(clean_ch) < n_samples:
            clean_ch = np.pad(clean_ch, (0, n_samples - len(clean_ch)))
        if amb_mix > 1e-4:
            amb_ch = sosfiltfilt(sos_amb, ch_sig).astype(np.float32)
            blended = (1.0 - amb_mix) * clean_ch + amb_mix * amb_ch
        else:
            blended = clean_ch
        out_channels.append(np.clip(blended, -0.99, 0.99))

    out_arr = np.stack(out_channels, axis=1) if x.shape[1] > 1 else out_channels[0][:, None]

    # Measure actual background reduction on background frames for telemetry/QA
    orig_bg_rms = float(np.sqrt(np.mean((mag[:, bg_frames]) ** 2) + 1e-12))
    clean_bg_rms = float(
        np.sqrt(np.mean((mag[:, bg_frames] * (total_gain[:, bg_frames] * (1.0 - amb_mix) + amb_mix)) ** 2) + 1e-12)
    )
    red_db = round(20.0 * math.log10((orig_bg_rms + 1e-8) / (clean_bg_rms + 1e-8)), 2)

    return out_arr, {
        "fg_ratio": round(float(np.mean(fg_env >= 0.45)), 3),
        "est_bg_reduction_db": red_db,
        "sep_db": round(sep_db, 2),
        "ambience_mix": round(amb_mix, 3),
    }


def isolate_foreground_voice_expo(
    in_media_path: Path,
    out_wav_path: Path,
    *,
    start_sec: float | None = None,
    duration_sec: float | None = None,
    ambience_mix: float = 0.10,
    pause_attenuation_db: float = -15.0,
) -> dict[str, Any]:
    """Extract audio from media, run local Silero VAD + proximity spectral voice isolation, and write 48kHz WAV."""
    from scipy.io import wavfile

    out_wav_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="expo_voice_", ignore_cleanup_errors=True) as tmp_str:
        raw_wav = Path(tmp_str) / "raw_48k.wav"
        cmd = ["-y"]
        if start_sec is not None and start_sec > 0.0:
            cmd.extend(["-ss", f"{start_sec:.3f}"])
        cmd.extend(["-i", str(in_media_path)])
        if duration_sec is not None and duration_sec > 0.0:
            cmd.extend(["-t", f"{duration_sec:.3f}"])
        cmd.extend(["-vn", "-c:a", "pcm_f32le", "-ar", "48000", "-ac", "2", str(raw_wav)])
        run_ffmpeg(cmd, timeout=300)

        sr, data = wavfile.read(str(raw_wav))
        if data.dtype == np.int16:
            audio_f32 = data.astype(np.float32) / 32768.0
        elif data.dtype == np.int32:
            audio_f32 = data.astype(np.float32) / 2147483648.0
        else:
            audio_f32 = data.astype(np.float32)

        cleaned_f32, metrics = isolate_foreground_voice_array(
            audio_f32,
            sr=int(sr),
            ambience_mix=ambience_mix,
            pause_attenuation_db=pause_attenuation_db,
        )
        # Save as 16-bit PCM WAV (universally clean for FFmpeg downstream mastering)
        pcm16 = np.clip(np.round(cleaned_f32 * 32767.0), -32768, 32767).astype(np.int16)
        wavfile.write(str(out_wav_path), int(sr), pcm16)
        return {"out_wav_path": str(out_wav_path), **metrics}


def render_audio_ab_preview(
    source_media_path: Path,
    out_dir: Path,
    *,
    preset: str = "stage_mic_hall",
    start_sec: float = 0.0,
    duration_sec: float = 6.0,
) -> dict[str, Any]:
    """Generate a fast 6-second Before (`raw`) vs After (`enhanced`) MP3 pair so user can A/B audition ($0)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    probe = probe_media(source_media_path)
    total = max(1.0, float(probe.duration_sec or 6.0))
    st = max(0.0, min(start_sec, max(0.0, total - 2.0)))
    dur = min(max(2.0, duration_sec), max(1.0, total - st))

    before_mp3 = out_dir / "audio_preview_before.mp3"
    after_mp3 = out_dir / f"audio_preview_after_{preset}.mp3"

    run_ffmpeg(
        [
            "-y",
            "-ss",
            f"{st:.2f}",
            "-i",
            str(source_media_path),
            "-t",
            f"{dur:.2f}",
            "-vn",
            "-c:a",
            "libmp3lame",
            "-b:a",
            "160k",
            "-ar",
            "48000",
            "-ac",
            "2",
            str(before_mp3),
        ]
    )

    key = (preset or "stage_mic_hall").strip().lower()
    af_chain = build_dialogue_enhance_filter(key)
    af_full = f"{af_chain},loudnorm=I=-14:TP=-1.5:LRA=11" if af_chain else "loudnorm=I=-14:TP=-1.5:LRA=11"
    extra_metrics: dict[str, Any] = {}

    if key == "expo_crowd_isolate":
        with tempfile.TemporaryDirectory(prefix="ab_expo_", ignore_cleanup_errors=True) as tmp_str:
            iso_wav = Path(tmp_str) / "isolated.wav"
            extra_metrics = isolate_foreground_voice_expo(
                source_media_path,
                iso_wav,
                start_sec=st,
                duration_sec=dur,
            )
            run_ffmpeg(
                [
                    "-y",
                    "-i",
                    str(iso_wav),
                    "-vn",
                    "-af",
                    af_full,
                    "-c:a",
                    "libmp3lame",
                    "-b:a",
                    "160k",
                    "-ar",
                    "48000",
                    "-ac",
                    "2",
                    str(after_mp3),
                ]
            )
    else:
        run_ffmpeg(
            [
                "-y",
                "-ss",
                f"{st:.2f}",
                "-i",
                str(source_media_path),
                "-t",
                f"{dur:.2f}",
                "-vn",
                "-af",
                af_full,
                "-c:a",
                "libmp3lame",
                "-b:a",
                "160k",
                "-ar",
                "48000",
                "-ac",
                "2",
                str(after_mp3),
            ]
        )
    return {
        "preset": key,
        "start_sec": round(st, 2),
        "duration_sec": round(dur, 2),
        "before_path": str(before_mp3),
        "after_path": str(after_mp3),
        **{k: v for k, v in extra_metrics.items() if k != "out_wav_path"},
    }
