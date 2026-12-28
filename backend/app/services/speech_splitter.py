"""Speech-Gap Video Splitter: splits long 4K/USB videos at natural speech silences and reuses existing splits."""

from __future__ import annotations

import json
import re
import subprocess
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from app.core.ffmpeg_utils import FFmpegError, probe_media, run_ffmpeg

ProgressFn = Callable[[float, str], None]


@dataclass(frozen=True)
class SplitClipInfo:
    path: Path
    source_start_sec: float
    source_end_sec: float
    duration_sec: float
    reused: bool = False


def splits_dir_for(video_path: Path) -> Path:
    """Return the sibling `<video_stem>_splits` directory next to the original video file."""
    return video_path.parent / f"{video_path.stem}_splits"


def detect_audio_silences_fast(
    media_path: Path,
    *,
    noise_db: float = -34.0,
    min_silence_sec: float = 0.55,
) -> list[tuple[float, float]]:
    """Scan ONLY the audio stream (`-vn`) for silences — 50x faster on multi-GB 4K USB videos."""
    cmd = [
        "ffmpeg",
        "-nostdin",
        "-hide_banner",
        "-vn",
        "-i",
        str(media_path),
        "-af",
        f"silencedetect=noise={noise_db}dB:d={min_silence_sec}",
        "-f",
        "null",
        "-",
    ]
    proc = subprocess.run(cmd, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=600, check=False)
    stderr = proc.stderr or ""

    silences: list[tuple[float, float]] = []
    pending_start: float | None = None
    start_re = re.compile(r"silence_start:\s*([0-9.]+)")
    end_re = re.compile(r"silence_end:\s*([0-9.]+)\s*\|\s*silence_duration:\s*([0-9.]+)")

    for line in stderr.splitlines():
        m_s = start_re.search(line)
        if m_s:
            pending_start = float(m_s.group(1))
            continue
        m_e = end_re.search(line)
        if m_e:
            e_sec = float(m_e.group(1))
            dur = float(m_e.group(2))
            s_sec = pending_start if pending_start is not None else max(0.0, e_sec - dur)
            silences.append((round(s_sec, 3), round(e_sec, 3)))
            pending_start = None
    return silences


def compute_speech_chunks(
    total_duration_sec: float,
    silences: list[tuple[float, float]],
    *,
    min_chunk_sec: float = 12.0,
    target_max_chunk_sec: float = 45.0,
    pad_sec: float = 0.20,
    drop_dead_air_over_sec: float = 1.8,
) -> list[tuple[float, float]]:
    """Partition `[0, total_duration_sec]` into clean speech chunks split on natural pauses, dropping long dead air."""
    if total_duration_sec <= target_max_chunk_sec:
        return [(0.0, round(total_duration_sec, 3))]

    # Convert silences into active speech intervals
    active: list[tuple[float, float]] = []
    cursor = 0.0
    for s_start, s_end in sorted(silences):
        s_start = max(0.0, min(total_duration_sec, s_start))
        s_end = max(s_start, min(total_duration_sec, s_end))
        if s_start - cursor >= 0.25:
            active.append((cursor, s_start))
        cursor = s_end
    if total_duration_sec - cursor >= 0.25:
        active.append((cursor, total_duration_sec))

    if not active:
        # Fallback if clip has continuous music/ambient noise with no detected silences: split into ~40s windows
        chunks: list[tuple[float, float]] = []
        t = 0.0
        while t < total_duration_sec - 1.0:
            t_next = min(total_duration_sec, t + target_max_chunk_sec)
            if total_duration_sec - t_next < 5.0:
                t_next = total_duration_sec
            chunks.append((round(t, 3), round(t_next, 3)))
            t = t_next
        return chunks

    # Group adjacent active utterances into 12s–45s chunks, breaking whenever:
    #   (a) there is a long dead-air gap (> drop_dead_air_over_sec) AND current chunk >= 3.0s, OR
    #   (b) adding the next utterance would exceed target_max_chunk_sec AND current chunk >= min_chunk_sec.
    grouped: list[tuple[float, float]] = []
    g_start, g_end = active[0]

    for nxt_start, nxt_end in active[1:]:
        gap = nxt_start - g_end
        cur_len = g_end - g_start
        combined_len = nxt_end - g_start

        if (gap >= drop_dead_air_over_sec and cur_len >= 3.0) or (
            combined_len > target_max_chunk_sec and cur_len >= min_chunk_sec
        ):
            c_in = max(0.0, round(g_start - pad_sec, 3))
            c_out = min(total_duration_sec, round(g_end + pad_sec, 3))
            if c_out - c_in >= 1.0:
                grouped.append((c_in, c_out))
            g_start, g_end = nxt_start, nxt_end
        else:
            g_end = nxt_end

        # If a single continuous monologue exceeds 1.6x target_max_chunk_sec, cap it cleanly
        while (g_end - g_start) > target_max_chunk_sec * 1.6:
            cut_pt = round(g_start + target_max_chunk_sec, 3)
            grouped.append((max(0.0, round(g_start - pad_sec, 3)), cut_pt))
            g_start = cut_pt

    c_in = max(0.0, round(g_start - pad_sec, 3))
    c_out = min(total_duration_sec, round(g_end + pad_sec, 3))
    if c_out - c_in >= 1.0:
        grouped.append((c_in, c_out))

    return grouped or [(0.0, round(total_duration_sec, 3))]


def load_existing_splits(video_path: Path, extra_dir: Path | None = None) -> list[SplitClipInfo] | None:
    """If `<video_stem>_splits/` already exists next to `video_path` (or in `extra_dir`), reuse immediately!"""
    s_dir = extra_dir if (extra_dir is not None and extra_dir.is_dir()) else splits_dir_for(video_path)
    if not s_dir.is_dir():
        return None

    manifest_file = s_dir / "splits_manifest.json"
    if manifest_file.is_file():
        try:
            data = json.loads(manifest_file.read_text(encoding="utf-8"))
            parts = data.get("parts") or []
            loaded: list[SplitClipInfo] = []
            for p in parts:
                fp = s_dir / str(p["filename"])
                if not fp.is_file() or fp.stat().st_size < 1024:
                    loaded = []
                    break
                loaded.append(
                    SplitClipInfo(
                        path=fp,
                        source_start_sec=float(p.get("source_start_sec", 0.0)),
                        source_end_sec=float(p.get("source_end_sec", 0.0)),
                        duration_sec=float(p.get("duration_sec", 0.0)),
                        reused=True,
                    )
                )
            if loaded:
                return loaded
        except Exception:  # noqa: BLE001
            pass

    # Also support pre-existing part_*.mp4 files even if splits_manifest.json wasn't present
    mp4s = sorted(p for p in s_dir.glob("*.mp4") if p.is_file() and p.stat().st_size >= 1024)
    if mp4s:
        out: list[SplitClipInfo] = []
        cursor = 0.0
        for mp4 in mp4s:
            try:
                info = probe_media(mp4)
                if info.has_video and info.duration_sec > 0.2:
                    out.append(
                        SplitClipInfo(
                            path=mp4,
                            source_start_sec=round(cursor, 3),
                            source_end_sec=round(cursor + info.duration_sec, 3),
                            duration_sec=info.duration_sec,
                            reused=True,
                        )
                    )
                    cursor += info.duration_sec
            except Exception:  # noqa: BLE001
                continue
        if out:
            return out
    return None


def split_or_reuse_video_by_speech_gaps(
    video_path: Path,
    *,
    min_duration_to_split_sec: float = 65.0,
    target_max_chunk_sec: float = 45.0,
    fallback_splits_root: Path | None = None,
    prefer_fallback_root: bool = False,
    on_progress: ProgressFn | None = None,
) -> list[SplitClipInfo]:
    """Reuse existing `<stem>_splits/` if present; else split at speech gaps & save inside studio folder."""
    alt_dir = (fallback_splits_root / f"{video_path.stem}_splits") if fallback_splits_root else None
    existing = load_existing_splits(video_path, extra_dir=alt_dir) or load_existing_splits(video_path)
    if existing:
        if on_progress:
            on_progress(
                0.35,
                f"Found {len(existing)} existing speech-split clip(s) — reusing!",
            )
        return existing

    info = probe_media(video_path)
    if info.duration_sec < min_duration_to_split_sec or not info.has_audio:
        return [
            SplitClipInfo(
                path=video_path,
                source_start_sec=0.0,
                source_end_sec=info.duration_sec,
                duration_sec=info.duration_sec,
                reused=True,
            )
        ]

    if on_progress:
        on_progress(0.08, f"Scanning audio speech gaps in {video_path.name} ({info.duration_sec:.0f}s)...")
    silences = detect_audio_silences_fast(video_path)
    chunks = compute_speech_chunks(info.duration_sec, silences, target_max_chunk_sec=target_max_chunk_sec)

    if len(chunks) <= 1:
        return [
            SplitClipInfo(
                path=video_path,
                source_start_sec=0.0,
                source_end_sec=info.duration_sec,
                duration_sec=info.duration_sec,
                reused=True,
            )
        ]

    # Save inside `_ai_studio_data/<proj>/splits/` when `prefer_fallback_root=True` so raw folder stays clean!
    if prefer_fallback_root and alt_dir is not None:
        s_dir = alt_dir
        s_dir.mkdir(parents=True, exist_ok=True)
    else:
        s_dir = splits_dir_for(video_path)
        try:
            s_dir.mkdir(parents=True, exist_ok=True)
            probe_write = s_dir / ".write_test"
            probe_write.write_text("ok", encoding="utf-8")
            probe_write.unlink(missing_ok=True)
        except OSError:
            if fallback_splits_root is None:
                raise
            s_dir = fallback_splits_root / f"{video_path.stem}_splits"
        s_dir.mkdir(parents=True, exist_ok=True)

    results: list[SplitClipInfo] = []
    manifest_parts: list[dict] = []
    safe_stem = re.sub(r"[^a-zA-Z0-9_-]+", "_", video_path.stem).strip("_") or "clip"

    for idx, (s_in, s_out) in enumerate(chunks, start=1):
        part_name = f"{safe_stem}_part_{idx:03d}.mp4"
        part_path = s_dir / part_name
        dur = max(0.5, round(s_out - s_in, 3))
        if on_progress:
            pct = 0.14 + 0.46 * ((idx - 1) / float(len(chunks)))
            on_progress(
                pct,
                f"Saving speech-gap clip {idx}/{len(chunks)} ({s_in:.1f}s–{s_out:.1f}s) -> {s_dir.name}/{part_name}...",
            )

        # Fast lossless stream-copy split (no video re-encoding, preserves 100% 4K quality in seconds!)
        try:
            run_ffmpeg(
                [
                    "-y",
                    "-ss",
                    f"{s_in:.3f}",
                    "-i",
                    str(video_path),
                    "-t",
                    f"{dur:.3f}",
                    "-map",
                    "0:v:0",
                    "-map",
                    "0:a:0?",
                    "-c",
                    "copy",
                    "-avoid_negative_ts",
                    "make_zero",
                    "-movflags",
                    "+faststart",
                    str(part_path),
                ],
                timeout=600,
            )
        except FFmpegError:
            run_ffmpeg(
                [
                    "-y",
                    "-ss",
                    f"{s_in:.3f}",
                    "-i",
                    str(video_path),
                    "-t",
                    f"{dur:.3f}",
                    "-c:v",
                    "libx264",
                    "-preset",
                    "veryfast",
                    "-crf",
                    "18",
                    "-pix_fmt",
                    "yuv420p",
                    "-c:a",
                    "aac",
                    "-b:a",
                    "192k",
                    "-ar",
                    "48000",
                    "-movflags",
                    "+faststart",
                    str(part_path),
                ],
                timeout=900,
            )

        p_info = probe_media(part_path)
        actual_dur = p_info.duration_sec if p_info.duration_sec > 0.1 else dur
        results.append(
            SplitClipInfo(
                path=part_path,
                source_start_sec=s_in,
                source_end_sec=s_out,
                duration_sec=actual_dur,
                reused=False,
            )
        )
        manifest_parts.append(
            {
                "filename": part_name,
                "source_start_sec": s_in,
                "source_end_sec": s_out,
                "duration_sec": round(actual_dur, 4),
            }
        )

    manifest_payload = {
        "source_filename": video_path.name,
        "source_duration_sec": info.duration_sec,
        "part_count": len(manifest_parts),
        "parts": manifest_parts,
    }
    (s_dir / "splits_manifest.json").write_text(json.dumps(manifest_payload, indent=2), encoding="utf-8")
    return results
