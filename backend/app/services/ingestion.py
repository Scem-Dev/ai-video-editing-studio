"""Stage 1 Media Ingestion: proxy generation and FFT cross-correlation external audio sync."""

from __future__ import annotations

import subprocess
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.signal import correlate, correlation_lags

from app.core.ffmpeg_utils import (
    FFmpegError,
    probe_media,
    run_ffmpeg,
    run_ffmpeg_adaptive_encode,
    run_ffmpeg_hwaccel,
)


@dataclass(frozen=True)
class SyncEstimation:
    offset_sec: float
    offset_ms: float
    confidence: float


def generate_video_proxy(
    source_path: Path,
    proxy_path: Path,
    max_height: int = 720,
    *,
    crf: int = 23,
    on_progress: Callable[[float, str], None] | None = None,
) -> Path:
    """Create a GPU-accelerated H.264 720p proxy (short-edge 720p for portrait & landscape), keeping raw untouched.

    On NVIDIA GPUs, uses NVDEC hardware decoder-level `-resize` (`hevc_cuvid` / `h264_cuvid` / etc.) so 8K/4K
    frames are downscaled directly inside the GPU video engine before rotation and `h264_nvenc` encoding
    (avoiding 8K CPU decode, 8K CPU transpose, and 8K PCIe/RAM transfers), with automatic CPU fallback.
    """
    from app.core.hardware_profile import get_cuvid_decoder
    from app.core.queue import JobCancelledError

    proxy_path.parent.mkdir(parents=True, exist_ok=True)
    probe = probe_media(source_path)
    if not probe.has_video:
        raise FFmpegError(f"Cannot build proxy: '{source_path.name}' has no video stream.")

    w = int(probe.width or 1920)
    h = int(probe.height or 1080)
    is_portrait = h > w
    short_edge = min(w, h)
    target_long_edge = int(max_height * (max(w, h) / float(max(1, short_edge))))
    timeout_sec = max(1800, int((probe.duration_sec or 60.0) * 10))

    suffix_args = ["-movflags", "+faststart"]
    if probe.has_audio:
        suffix_args.extend(["-c:a", "aac", "-b:a", "128k", "-ac", "2", "-ar", "48000"])
    else:
        suffix_args.append("-an")
    suffix_args.append(str(proxy_path))

    def _on_ff_time(frac: float, speed_s: str) -> None:
        if on_progress:
            sp_txt = f" ({speed_s})" if speed_s else ""
            on_progress(
                frac,
                f"Building fast 720p proxy for {source_path.name} ({w}x{h} → 720p): {int(frac * 100)}%{sp_txt}...",
            )

    # Fast path: NVIDIA NVDEC hardware decode + in-decoder `-resize` (scales 8K/4K -> 720p in GPU ASIC before autorotate!)
    cw = int(probe.coded_width or w)
    ch = int(probe.coded_height or h)
    coded_short = min(cw, ch)
    cuvid_decoder = get_cuvid_decoder(probe.video_codec, probe.pix_fmt)
    if cuvid_decoder and coded_short > max_height:
        scale_ratio = max_height / float(coded_short)
        target_cw = max(16, int(round(cw * scale_ratio)))
        target_ch = max(16, int(round(ch * scale_ratio)))
        target_cw -= target_cw % 2
        target_ch -= target_ch % 2
        cuvid_prefix = [
            "-y",
            "-c:v",
            cuvid_decoder,
            "-resize",
            f"{target_cw}x{target_ch}",
            "-i",
            str(source_path),
            "-vf",
            "format=yuv420p",
        ]
        try:
            run_ffmpeg_adaptive_encode(
                cuvid_prefix,
                suffix_args,
                quality="ultrafast",
                crf=crf,
                long_edge=max(target_cw, target_ch),
                hwaccel_decode=False,
                timeout=timeout_sec,
                expected_duration_sec=probe.duration_sec or None,
                on_time_progress=_on_ff_time if on_progress else None,
                stall_timeout=240,
            )
            return proxy_path
        except JobCancelledError:
            raise
        except FFmpegError as exc:
            msg = str(exc).lower()
            if "timed out" in msg or "stalled" in msg:
                raise
            # Fall through seamlessly to generic CUDA/CPU decode + swscale path below

    # Standard fallback path (non-NVIDIA hosts, already <=720p clips, or unsupported CUVID profiles)
    px_flags = "area" if (short_edge / float(max(1, max_height))) >= 1.8 else "lanczos"
    # Scale by short edge so 8K portrait (4320x7680) becomes crisp 720x1280 (not blurry 406x720!)
    if is_portrait:
        vf = f"scale='min({max_height},iw)':-2:flags={px_flags},format=yuv420p"
    else:
        vf = f"scale=-2:'min({max_height},ih)':flags={px_flags},format=yuv420p"

    prefix_args = ["-y", "-i", str(source_path), "-vf", vf]
    run_ffmpeg_adaptive_encode(
        prefix_args,
        suffix_args,
        quality="ultrafast",
        crf=crf,
        long_edge=target_long_edge,
        hwaccel_decode=True,
        timeout=timeout_sec,
        expected_duration_sec=probe.duration_sec or None,
        on_time_progress=_on_ff_time if on_progress else None,
        stall_timeout=240,
    )
    return proxy_path


def reframe_to_vertical_face_centered(
    source_path: Path,
    output_path: Path,
    *,
    target_w: int = 720,
    target_h: int = 1280,
    crf: int = 20,
    on_progress: Callable[[float, str], None] | None = None,
) -> Path:
    """Convert any horizontal/landscape video into full-bleed 9:16 vertical video with speaker face dead-center."""
    from app.services.visual_analysis import detect_speaker_face_center_norm

    output_path.parent.mkdir(parents=True, exist_ok=True)
    probe = probe_media(source_path)
    if not probe.has_video:
        raise FFmpegError(f"Cannot reframe to vertical: '{source_path.name}' has no video stream.")

    sw = int(probe.width or 1920)
    sh = int(probe.height or 1080)
    tw = max(2, int(target_w) - (int(target_w) % 2))
    th = max(2, int(target_h) - (int(target_h) % 2))

    # Build aspect-matched center crop anchored on detected speaker face (NO black bars, face dead-center!)
    target_ar = tw / float(max(1, th))
    src_ar = sw / float(max(1, sh))
    if src_ar > target_ar * 1.03:
        cx_norm, _cy_norm, _ = detect_speaker_face_center_norm(source_path)
        crop_h = sh - (sh % 2)
        crop_w = min(sw, max(2, int(round(crop_h * target_ar))))
        crop_w -= crop_w % 2
        x0 = int(round(cx_norm * sw - crop_w / 2.0))
        x0 = max(0, min(sw - crop_w, x0))
        upscaling = crop_w < tw
        scale_flags = "area" if (crop_w / float(max(1, tw))) >= 1.8 else "lanczos"
        vf_parts = [f"crop={crop_w}:{crop_h}:{x0}:0", f"scale={tw}:{th}:flags={scale_flags}"]
        if upscaling:
            vf_parts.append("unsharp=3:3:0.30:3:3:0.0")
        vf_parts.extend(["setsar=1", "format=yuv420p"])
        vf = ",".join(vf_parts)
    else:
        scale_flags = "area" if max(sw / float(max(1, tw)), sh / float(max(1, th))) >= 1.8 else "lanczos"
        vf = (
            f"scale={tw}:{th}:force_original_aspect_ratio=increase:flags={scale_flags},"
            f"crop={tw}:{th},setsar=1,format=yuv420p"
        )

    prefix_args = ["-y", "-i", str(source_path), "-vf", vf]
    suffix_args = ["-fps_mode", "cfr", "-r", "30", "-movflags", "+faststart"]
    if probe.has_audio:
        suffix_args.extend(["-c:a", "aac", "-b:a", "256k", "-ac", "2", "-ar", "48000"])
    else:
        suffix_args.append("-an")
    suffix_args.append(str(output_path))

    def _on_ff_time(frac: float, speed_s: str) -> None:
        if on_progress:
            sp_txt = f" ({speed_s})" if speed_s else ""
            on_progress(
                frac,
                f"Reframing {source_path.name} ({sw}x{sh} → {tw}x{th} vertical face-centered): "
                f"{int(frac * 100)}%{sp_txt}...",
            )

    run_ffmpeg_adaptive_encode(
        prefix_args,
        suffix_args,
        quality="veryfast" if max(tw, th) > 1300 else "superfast",
        crf=crf,
        long_edge=max(tw, th),
        hwaccel_decode=True,
        timeout=max(900, int((probe.duration_sec or 60.0) * 10)),
        expected_duration_sec=probe.duration_sec or None,
        on_time_progress=_on_ff_time if on_progress else None,
        stall_timeout=240,
    )
    return output_path


def extract_mono_pcm(media_path: Path, sample_rate: int = 16000, max_seconds: int = 180) -> np.ndarray:
    """Decode audio stream into normalized float32 mono PCM array via FFmpeg stdout pipe."""
    cmd = [
        "ffmpeg",
        "-nostdin",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(media_path),
        "-t",
        str(max_seconds),
        "-vn",
        "-ac",
        "1",
        "-ar",
        str(sample_rate),
        "-f",
        "f32le",
        "pipe:1",
    ]
    proc = subprocess.run(cmd, stdin=subprocess.DEVNULL, capture_output=True, timeout=120, check=False)
    if proc.returncode != 0 or not proc.stdout:
        err = proc.stderr.decode("utf-8", errors="replace").strip()
        raise FFmpegError(f"Failed extracting PCM from '{media_path.name}': {err or 'no audio data'}")
    samples = np.frombuffer(proc.stdout, dtype=np.float32).copy()
    return samples


def estimate_audio_offset(
    video_pcm: np.ndarray,
    external_pcm: np.ndarray,
    sample_rate: int = 16000,
) -> SyncEstimation:
    """Estimate `offset_sec = t_video - t_external` via normalized FFT cross-correlation.

    Positive offset means the external audio started later than the video and must be delayed
    by `offset_sec`. Negative offset means the external audio started earlier and must be trimmed
    by `abs(offset_sec)` from the start.
    """
    if video_pcm.size < sample_rate // 10 or external_pcm.size < sample_rate // 10:
        raise ValueError("Audio streams are too short (< 0.1s) for reliable cross-correlation sync.")

    v = video_pcm.astype(np.float64)
    e = external_pcm.astype(np.float64)
    v -= np.mean(v)
    e -= np.mean(e)

    v_std = float(np.std(v))
    e_std = float(np.std(e))
    if v_std < 1e-6 or e_std < 1e-6:
        return SyncEstimation(offset_sec=0.0, offset_ms=0.0, confidence=0.0)

    v /= v_std
    e /= e_std

    corr = correlate(v, e, mode="full", method="fft")
    lags = correlation_lags(v.size, e.size, mode="full")

    # Restrict search to plausible overlap (at least 15% of shorter signal overlaps)
    min_overlap = max(int(0.15 * min(v.size, e.size)), 1)
    overlap = np.minimum(v.size, e.size + lags) - np.maximum(0, lags)
    valid = overlap >= min_overlap
    if not np.any(valid):
        valid = overlap > 0

    norm_corr = np.zeros_like(corr)
    norm_corr[valid] = corr[valid] / np.maximum(overlap[valid], 1)

    abs_corr = np.abs(norm_corr)
    peak_idx = int(np.argmax(abs_corr))
    best_lag = int(lags[peak_idx])
    peak_val = float(abs_corr[peak_idx])

    # Confidence combines normalized correlation strength with peak-to-background ratio
    median_floor = float(np.median(abs_corr[valid])) + 1e-9
    snr_ratio = peak_val / median_floor
    snr_score = min(1.0, max(0.0, (snr_ratio - 2.0) / 10.0))
    confidence = round(min(1.0, max(0.0, 0.55 * min(1.0, peak_val) + 0.45 * snr_score)), 4)

    offset_sec = round(best_lag / float(sample_rate), 6)
    return SyncEstimation(
        offset_sec=offset_sec,
        offset_ms=round(offset_sec * 1000.0, 2),
        confidence=confidence,
    )


def sync_external_audio_to_video(
    video_path: Path,
    external_audio_path: Path,
    output_path: Path,
    sample_rate: int = 16000,
) -> SyncEstimation:
    """Align external audio to raw video via cross-correlation and mux without re-encoding video."""
    video_probe = probe_media(video_path)
    if not video_probe.has_video:
        raise FFmpegError(f"'{video_path.name}' has no video stream.")
    if not video_probe.has_audio:
        raise FFmpegError(f"'{video_path.name}' has no scratch audio track for cross-correlation alignment.")

    v_pcm = extract_mono_pcm(video_path, sample_rate=sample_rate)
    e_pcm = extract_mono_pcm(external_audio_path, sample_rate=sample_rate)
    estimation = estimate_audio_offset(v_pcm, e_pcm, sample_rate=sample_rate)

    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Build deterministic audio alignment filter matching video duration
    if estimation.offset_sec > 0.001:
        delay_ms = int(round(estimation.offset_sec * 1000.0))
        afilter = f"[1:a]adelay={delay_ms}:all=1,apad,atrim=0:{video_probe.duration_sec:.6f},asetpts=PTS-STARTPTS[aout]"
    elif estimation.offset_sec < -0.001:
        trim_start = abs(estimation.offset_sec)
        afilter = (
            f"[1:a]atrim=start={trim_start:.6f},asetpts=PTS-STARTPTS,apad,atrim=0:{video_probe.duration_sec:.6f}[aout]"
        )
    else:
        afilter = f"[1:a]apad,atrim=0:{video_probe.duration_sec:.6f},asetpts=PTS-STARTPTS[aout]"

    run_ffmpeg(
        [
            "-y",
            "-i",
            str(video_path),
            "-i",
            str(external_audio_path),
            "-filter_complex",
            afilter,
            "-map",
            "0:v:0",
            "-map",
            "[aout]",
            "-c:v",
            "copy",
            "-c:a",
            "aac",
            "-b:a",
            "256k",
            "-ar",
            "48000",
            "-movflags",
            "+faststart",
            str(output_path),
        ]
    )
    return estimation
