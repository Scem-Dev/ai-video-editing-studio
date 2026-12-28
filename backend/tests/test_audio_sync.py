"""Tests for Stage 1 FFmpeg proxy generation and FFT cross-correlation audio sync."""

from __future__ import annotations

import wave
from pathlib import Path

import numpy as np
import pytest

from app.core.ffmpeg_utils import probe_media, run_ffmpeg
from app.services.ingestion import (
    estimate_audio_offset,
    extract_mono_pcm,
    generate_video_proxy,
    sync_external_audio_to_video,
)


def _write_wav(path: Path, samples: np.ndarray, sample_rate: int = 16000) -> None:
    clipped = np.clip(samples, -1.0, 1.0)
    pcm16 = (clipped * 32767.0).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm16.tobytes())


def _build_synthetic_speech_like_signal(duration_sec: float = 5.0, sample_rate: int = 16000) -> np.ndarray:
    """Create a deterministic, broadband, non-periodic transient signal (ideal for correlation tests)."""
    rng = np.random.default_rng(42)
    n = int(duration_sec * sample_rate)
    t = np.arange(n, dtype=np.float64) / sample_rate
    sig = np.zeros(n, dtype=np.float64)
    # Place distinct broadband syllable bursts at irregular intervals
    for start, dur, freq in [(0.8, 0.25, 320), (1.45, 0.30, 510), (2.3, 0.22, 410), (3.1, 0.40, 290)]:
        i0 = int(start * sample_rate)
        i1 = min(n, int((start + dur) * sample_rate))
        env = np.hanning(i1 - i0)
        burst = 0.5 * np.sin(2 * np.pi * freq * t[i0:i1]) + 0.4 * rng.normal(0, 1, size=i1 - i0)
        sig[i0:i1] += burst * env
    return (sig / (np.max(np.abs(sig)) + 1e-6) * 0.8).astype(np.float32)


@pytest.mark.parametrize("shift_sec", [0.75, -0.60])
def test_fft_audio_offset_estimation_accuracy(shift_sec: float):
    sr = 16000
    base = _build_synthetic_speech_like_signal(duration_sec=5.0, sample_rate=sr)
    shift_samples = int(round(shift_sec * sr))

    # Construct video_pcm and external_pcm such that t_video - t_external == shift_sec
    if shift_samples > 0:
        # External starts later -> video has leading padding before matching content
        video_pcm = np.concatenate([np.zeros(shift_samples, dtype=np.float32), base])
        ext_pcm = base.copy()
    else:
        # External starts earlier -> external has leading padding before matching content
        video_pcm = base.copy()
        ext_pcm = np.concatenate([np.zeros(-shift_samples, dtype=np.float32), base])

    est = estimate_audio_offset(video_pcm, ext_pcm, sample_rate=sr)
    assert abs(est.offset_sec - shift_sec) < 0.02, f"Expected {shift_sec}s, got {est.offset_sec}s"
    assert est.confidence > 0.5


def test_end_to_end_ffmpeg_proxy_and_external_audio_sync(tmp_path: Path):
    """Generate a real synthetic MP4 + time-shifted (+750ms) WAV, sync them, and verify output."""
    sr = 16000
    base = _build_synthetic_speech_like_signal(duration_sec=4.0, sample_rate=sr)
    shift_sec = 0.75
    shift_samples = int(round(shift_sec * sr))

    # Video scratch audio has the signal delayed by +0.75s (plus mild scratch noise)
    rng = np.random.default_rng(7)
    video_audio = np.concatenate([np.zeros(shift_samples, dtype=np.float32), base])[: int(4.8 * sr)]
    video_audio_noisy = video_audio + rng.normal(0, 0.02, size=video_audio.size).astype(np.float32)

    scratch_wav = tmp_path / "scratch.wav"
    ext_wav = tmp_path / "external_hq.wav"
    raw_mp4 = tmp_path / "raw_1080p.mp4"
    proxy_mp4 = tmp_path / "proxy_720p.mp4"
    synced_mp4 = tmp_path / "synced.mp4"

    _write_wav(scratch_wav, video_audio_noisy, sample_rate=sr)
    _write_wav(ext_wav, base, sample_rate=sr)

    # Synthesize 1920x1080 video muxed with scratch audio
    run_ffmpeg(
        [
            "-y",
            "-f",
            "lavfi",
            "-i",
            "testsrc=duration=4.8:size=1920x1080:rate=30",
            "-i",
            str(scratch_wav),
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-shortest",
            str(raw_mp4),
        ]
    )

    # 1. Verify proxy downscales to 720p while keeping raw untouched
    generate_video_proxy(raw_mp4, proxy_mp4, max_height=720)
    raw_info = probe_media(raw_mp4)
    proxy_info = probe_media(proxy_mp4)
    assert raw_info.height == 1080
    assert proxy_info.height == 720
    assert proxy_info.has_audio is True

    # 2. Run external audio cross-correlation sync
    estimation = sync_external_audio_to_video(raw_mp4, ext_wav, synced_mp4, sample_rate=sr)
    assert abs(estimation.offset_ms - 750.0) <= 20.0, f"Offset {estimation.offset_ms}ms outside +-20ms"
    assert estimation.confidence > 0.5

    synced_info = probe_media(synced_mp4)
    assert synced_info.has_video and synced_info.has_audio
    assert synced_info.height == 1080  # video stream copied losslessly at original resolution
    assert abs(synced_info.duration_sec - raw_info.duration_sec) < 0.2

    # 3. Verify residual offset between synced MP4 audio and raw scratch audio is near 0ms
    synced_pcm = extract_mono_pcm(synced_mp4, sample_rate=sr)
    raw_pcm = extract_mono_pcm(raw_mp4, sample_rate=sr)
    residual = estimate_audio_offset(raw_pcm, synced_pcm, sample_rate=sr)
    assert abs(residual.offset_ms) <= 25.0, f"Residual sync error too large: {residual.offset_ms}ms"
