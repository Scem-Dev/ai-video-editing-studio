"""Safe, cross-platform FFmpeg & ffprobe subprocess helpers (never uses shell=True)."""

from __future__ import annotations

import json
import subprocess
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from app.core.queue import (
    JobCancelledError,
    is_current_job_cancelled,
    register_job_subprocess,
    unregister_job_subprocess,
)


class FFmpegError(RuntimeError):
    """Raised when an FFmpeg or ffprobe invocation fails."""


@dataclass(frozen=True)
class MediaProbeInfo:
    duration_sec: float
    width: int | None
    height: int | None
    fps: float | None
    has_video: bool
    has_audio: bool
    sample_rate: int | None
    channels: int | None
    video_codec: str | None = None
    pix_fmt: str | None = None
    coded_width: int | None = None
    coded_height: int | None = None


def escape_filter_path(path: Path | str) -> str:
    """Escape a filesystem path for FFmpeg filter arguments on Windows & Unix."""
    posix = Path(path).resolve().as_posix()
    return posix.replace(":", r"\:").replace("'", r"\'")


def run_ffmpeg(
    args: list[str],
    timeout: int = 600,
    *,
    expected_duration_sec: float | None = None,
    on_time_progress: Callable[[float, str], None] | None = None,
    stall_timeout: int | None = None,
) -> subprocess.CompletedProcess[str]:
    if is_current_job_cancelled():
        raise JobCancelledError("Stopped by user")

    track_progress = bool(on_time_progress is not None or stall_timeout is not None)
    cmd = ["ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error"]
    if track_progress:
        cmd.extend(["-progress", "pipe:1", "-nostats"])
    cmd.extend(args)

    proc = subprocess.Popen(
        cmd,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    register_job_subprocess(proc)

    # Drain stdout/stderr asynchronously on daemon threads so Windows pipes never deadlock!
    out_chunks: list[str] = []
    err_chunks: list[str] = []
    state_lock = threading.Lock()
    progress_state: dict[str, object] = {
        "last_activity": time.monotonic(),
        "last_out_sec": 0.0,
        "last_speed": "",
        "last_emit": 0.0,
    }

    def _drain_stdout(stream) -> None:
        if stream is None:
            return
        try:
            if not track_progress:
                out_chunks.append(stream.read())
                return
            for raw_line in stream:
                line = raw_line.strip()
                if not line:
                    continue
                if line.startswith("out_time_us=") or line.startswith("out_time_ms="):
                    val_s = line.split("=", 1)[1].strip()
                    try:
                        out_sec = max(0.0, float(val_s) / 1_000_000.0)
                    except ValueError:
                        continue
                    now_t = time.monotonic()
                    should_emit = False
                    speed_snap = ""
                    with state_lock:
                        prev_sec = float(progress_state["last_out_sec"])  # type: ignore[arg-type]
                        if out_sec > prev_sec + 0.02:
                            progress_state["last_out_sec"] = out_sec
                            progress_state["last_activity"] = now_t
                        if on_time_progress is not None and (now_t - float(progress_state["last_emit"]) >= 1.5):  # type: ignore[arg-type]
                            progress_state["last_emit"] = now_t
                            speed_snap = str(progress_state["last_speed"])
                            should_emit = True
                    if should_emit and on_time_progress is not None:
                        frac = (
                            max(0.0, min(0.99, out_sec / max(0.1, float(expected_duration_sec))))
                            if expected_duration_sec
                            else 0.0
                        )
                        try:
                            on_time_progress(frac, speed_snap)
                        except Exception:  # noqa: BLE001
                            pass
                elif line.startswith("speed="):
                    sp = line.split("=", 1)[1].strip()
                    if sp and sp != "N/A":
                        with state_lock:
                            progress_state["last_speed"] = sp
                elif line == "progress=end":
                    with state_lock:
                        progress_state["last_activity"] = time.monotonic()
        except Exception:  # noqa: BLE001
            pass

    def _drain_stderr(stream) -> None:
        if stream is None:
            return
        try:
            err_chunks.append(stream.read())
        except Exception:  # noqa: BLE001
            pass

    t_out = threading.Thread(target=_drain_stdout, args=(proc.stdout,), daemon=True)
    t_err = threading.Thread(target=_drain_stderr, args=(proc.stderr,), daemon=True)
    t_out.start()
    t_err.start()

    # When stall tracking is active, healthy slow 8K/4K encodes are never killed prematurely at 600s
    # as long as FFmpeg keeps producing frames; genuine hangs still abort after `stall_timeout` seconds.
    hard_cap_sec = max(10, int(timeout))
    if stall_timeout is not None:
        hard_cap_sec = max(hard_cap_sec, 2400)
    hard_deadline = time.monotonic() + hard_cap_sec
    eff_stall = max(60, int(stall_timeout)) if stall_timeout is not None else None

    try:
        while proc.poll() is None:
            if is_current_job_cancelled():
                proc.terminate()
                try:
                    proc.wait(timeout=2.0)
                except subprocess.TimeoutExpired:
                    proc.kill()
                raise JobCancelledError("Stopped by user")

            now_t = time.monotonic()
            timed_out_reason: str | None = None
            if eff_stall is not None:
                with state_lock:
                    idle_sec = now_t - float(progress_state["last_activity"])  # type: ignore[arg-type]
                    out_snap = float(progress_state["last_out_sec"])  # type: ignore[arg-type]
                    sp_snap = str(progress_state["last_speed"])
                if idle_sec > eff_stall:
                    timed_out_reason = (
                        f"FFmpeg stalled with no frame progress for {int(idle_sec)}s "
                        f"(reached {out_snap:.1f}s{f' @ {sp_snap}' if sp_snap else ''})"
                    )
            if timed_out_reason is None and now_t > hard_deadline:
                with state_lock:
                    out_snap = float(progress_state["last_out_sec"])  # type: ignore[arg-type]
                    sp_snap = str(progress_state["last_speed"])
                timed_out_reason = (
                    f"FFmpeg timed out after {hard_cap_sec} seconds"
                    + (f" (reached {out_snap:.1f}s{f' @ {sp_snap}' if sp_snap else ''})" if track_progress else "")
                )

            if timed_out_reason is not None:
                proc.terminate()
                try:
                    proc.wait(timeout=2.0)
                except subprocess.TimeoutExpired:
                    proc.kill()
                raise FFmpegError(timed_out_reason)
            time.sleep(0.20)
    finally:
        unregister_job_subprocess(proc)
        t_out.join(timeout=2.0)
        t_err.join(timeout=2.0)

    stdout_str = "".join(out_chunks)
    stderr_str = "".join(err_chunks)
    if is_current_job_cancelled():
        raise JobCancelledError("Stopped by user")
    if proc.returncode != 0:
        raise FFmpegError(f"FFmpeg failed ({proc.returncode}): {stderr_str.strip() or stdout_str.strip()}")
    return subprocess.CompletedProcess(cmd, proc.returncode, stdout_str, stderr_str)


def run_ffmpeg_hwaccel(
    args: list[str],
    timeout: int = 600,
    *,
    expected_duration_sec: float | None = None,
    on_time_progress: Callable[[float, str], None] | None = None,
    stall_timeout: int | None = None,
) -> subprocess.CompletedProcess[str]:
    """Run FFmpeg with GPU hardware decoding (`-hwaccel cuda` on NVIDIA, `-hwaccel auto` otherwise) and CPU fallback."""
    from app.core.hardware_profile import get_hardware_profile

    hw = get_hardware_profile()
    # On Windows, `-hwaccel auto` tries legacy `dxva2_vld` first which fails on 4K/8K HEVC and falls back to slow CPU decode.
    # Explicitly selecting `-hwaccel cuda` on NVIDIA hosts invokes NVDEC cleanly without dxva2 errors.
    hwaccel_flag = "cuda" if (hw.gpu_vendor == "nvidia" and hw.nvenc_available) else "auto"
    try:
        return run_ffmpeg(
            ["-hwaccel", hwaccel_flag, *args],
            timeout=timeout,
            expected_duration_sec=expected_duration_sec,
            on_time_progress=on_time_progress,
            stall_timeout=stall_timeout,
        )
    except JobCancelledError:
        raise
    except FFmpegError as exc:
        msg = str(exc).lower()
        # Only fall back to CPU decode on decoder/hwaccel failure, not on a real stall/timeout
        if "timed out" in msg or "stalled" in msg:
            raise
        return run_ffmpeg(
            ["-threads", "0", *args],
            timeout=timeout,
            expected_duration_sec=expected_duration_sec,
            on_time_progress=on_time_progress,
            stall_timeout=stall_timeout,
        )


def run_ffmpeg_adaptive_encode(
    prefix_args: list[str],
    suffix_args: list[str],
    *,
    quality: str = "veryfast",
    crf: int = 21,
    bitrate: str | None = None,
    maxrate: str | None = None,
    bufsize: str | None = None,
    long_edge: int = 1920,
    include_pix_fmt: bool = True,
    hwaccel_decode: bool = False,
    timeout: int = 600,
    expected_duration_sec: float | None = None,
    on_time_progress: Callable[[float, str], None] | None = None,
    stall_timeout: int | None = None,
) -> subprocess.CompletedProcess[str]:
    """Run FFmpeg with NVIDIA NVENC when available and automatic multi-core `libx264` CPU fallback on error."""
    from app.core.hardware_profile import build_h264_encoder_args, get_hardware_profile

    hw = get_hardware_profile()
    runner = run_ffmpeg_hwaccel if hwaccel_decode else run_ffmpeg

    enc_args = build_h264_encoder_args(
        quality=quality,  # type: ignore[arg-type]
        crf=crf,
        bitrate=bitrate,
        maxrate=maxrate,
        bufsize=bufsize,
        long_edge=long_edge,
        include_pix_fmt=include_pix_fmt,
        profile=hw,
    )
    using_nvenc = "h264_nvenc" in enc_args
    try:
        return runner(
            [*prefix_args, *enc_args, *suffix_args],
            timeout=timeout,
            expected_duration_sec=expected_duration_sec,
            on_time_progress=on_time_progress,
            stall_timeout=stall_timeout,
        )
    except JobCancelledError:
        raise
    except FFmpegError as exc:
        msg = str(exc).lower()
        if not using_nvenc or "timed out" in msg or "stalled" in msg:
            raise
        # Seamless fallback to multi-core CPU libx264 if NVENC rejects a clip or hits session cap
        cpu_enc_args = build_h264_encoder_args(
            quality=quality,  # type: ignore[arg-type]
            crf=crf,
            bitrate=bitrate,
            maxrate=maxrate,
            bufsize=bufsize,
            long_edge=long_edge,
            force_cpu=True,
            include_pix_fmt=include_pix_fmt,
            profile=hw,
        )
        return runner(
            [*prefix_args, *cpu_enc_args, *suffix_args],
            timeout=timeout,
            expected_duration_sec=expected_duration_sec,
            on_time_progress=on_time_progress,
            stall_timeout=stall_timeout,
        )


def check_ffmpeg_health() -> dict[str, str | bool]:
    info: dict[str, str | bool] = {"ffmpeg_ok": False, "ffprobe_ok": False}
    for binary, key in (("ffmpeg", "ffmpeg_ok"), ("ffprobe", "ffprobe_ok")):
        try:
            proc = subprocess.run([binary, "-version"], capture_output=True, text=True, timeout=5, check=False)
            first = (proc.stdout or proc.stderr or "").strip().splitlines()
            info[key] = proc.returncode == 0
            info[f"{binary}_version"] = first[0] if first else ""
        except FileNotFoundError:
            info[key] = False
            info[f"{binary}_version"] = "not found"
    return info


def _parse_fps(rate_str: str | None) -> float | None:
    if not rate_str or rate_str in ("0/0", "N/A"):
        return None
    if "/" in rate_str:
        num, den = rate_str.split("/", 1)
        den_f = float(den)
        return round(float(num) / den_f, 3) if den_f > 0 else None
    return round(float(rate_str), 3)


def probe_media(path: Path | str) -> MediaProbeInfo:
    target = Path(path)
    if not target.is_file():
        raise FileNotFoundError(f"Media file not found: {target}")

    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-show_format",
        "-show_streams",
        "-of",
        "json",
        str(target),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=30, check=False)
    if proc.returncode != 0:
        raise FFmpegError(f"ffprobe failed on {target.name}: {proc.stderr.strip()}")

    data = json.loads(proc.stdout)
    streams = data.get("streams", [])
    fmt = data.get("format", {})

    v_stream = next((s for s in streams if s.get("codec_type") == "video"), None)
    a_stream = next((s for s in streams if s.get("codec_type") == "audio"), None)

    duration_raw = fmt.get("duration") or (v_stream or a_stream or {}).get("duration") or 0.0
    coded_width = int(v_stream["width"]) if v_stream and v_stream.get("width") else None
    coded_height = int(v_stream["height"]) if v_stream and v_stream.get("height") else None
    width = coded_width
    height = coded_height

    # Account for iPhone/mobile portrait rotation metadata (90 / -90 / 270 deg)
    if v_stream and width and height:
        rotation = 0
        tags = v_stream.get("tags") or {}
        if "rotate" in tags:
            try:
                rotation = int(float(tags["rotate"]))
            except (TypeError, ValueError):
                rotation = 0
        for sd in v_stream.get("side_data_list") or []:
            if "rotation" in sd:
                try:
                    rotation = int(float(sd["rotation"]))
                except (TypeError, ValueError):
                    pass
        if abs(rotation) % 180 == 90:
            width, height = height, width

    return MediaProbeInfo(
        duration_sec=round(float(duration_raw), 4),
        width=width,
        height=height,
        fps=_parse_fps(v_stream.get("avg_frame_rate") or v_stream.get("r_frame_rate")) if v_stream else None,
        has_video=v_stream is not None,
        has_audio=a_stream is not None,
        sample_rate=int(a_stream["sample_rate"]) if a_stream and a_stream.get("sample_rate") else None,
        channels=int(a_stream["channels"]) if a_stream and a_stream.get("channels") else None,
        video_codec=str(v_stream.get("codec_name")) if v_stream and v_stream.get("codec_name") else None,
        pix_fmt=str(v_stream.get("pix_fmt")) if v_stream and v_stream.get("pix_fmt") else None,
        coded_width=coded_width,
        coded_height=coded_height,
    )
