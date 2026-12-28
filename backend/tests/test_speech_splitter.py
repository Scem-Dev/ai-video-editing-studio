"""Tests for Speech-Gap Video Splitter: lossless silence-based splitting into `<stem>_splits/` and automatic reuse."""

from __future__ import annotations

from pathlib import Path

from app.core.ffmpeg_utils import run_ffmpeg
from app.services.speech_splitter import (
    compute_speech_chunks,
    split_or_reuse_video_by_speech_gaps,
    splits_dir_for,
)


def test_compute_speech_chunks_drops_long_dead_air_and_caps_duration():
    # 90s clip with 3 active sections separated by long silences:
    # [0..18s speech], [18..24s silence], [24..46s speech], [46..52s silence], [52..78s speech]
    silences = [(18.0, 24.0), (46.0, 52.0)]
    chunks = compute_speech_chunks(80.0, silences, min_chunk_sec=10.0, target_max_chunk_sec=35.0)
    assert len(chunks) == 3
    # Dead air [18.2..23.8] and [46.2..51.8] must be skipped!
    assert chunks[0][1] <= 18.5
    assert chunks[1][0] >= 23.5
    assert chunks[2][0] >= 51.5


def test_split_video_on_speech_gaps_saves_next_to_original_and_reuses(tmp_path: Path):
    usb_folder = tmp_path / "usb_shoot"
    usb_folder.mkdir()
    long_video = usb_folder / "long_shoot.mp4"

    # Synthetic 14s video with 3 tone bursts separated by 2.5s silences:
    # [0.2..3.5], [6.0..9.2], [11.7..13.8]
    run_ffmpeg(
        [
            "-y",
            "-f",
            "lavfi",
            "-i",
            "testsrc=duration=14.0:size=320x568:rate=24",
            "-f",
            "lavfi",
            "-i",
            (
                "aevalsrc="
                "'0.3*sin(2*PI*400*t)*between(t,0.2,3.5)"
                "+0.3*sin(2*PI*500*t)*between(t,6.0,9.2)"
                "+0.3*sin(2*PI*600*t)*between(t,11.7,13.8)'"
                ":s=48000:d=14.0"
            ),
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-g",
            "12",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-ar",
            "48000",
            str(long_video),
        ]
    )

    # First import: splits into `<usb_folder>/long_shoot_splits/`
    first_parts = split_or_reuse_video_by_speech_gaps(
        long_video,
        min_duration_to_split_sec=10.0,
        target_max_chunk_sec=6.0,
    )
    assert len(first_parts) >= 2
    assert all(not p.reused for p in first_parts)
    s_dir = splits_dir_for(long_video)
    assert s_dir.is_dir()
    assert (s_dir / "splits_manifest.json").is_file()
    assert all(p.path.parent == s_dir and p.path.is_file() for p in first_parts)

    # Second import from same folder: MUST reuse existing `<stem>_splits/` without re-splitting!
    mtimes_before = [p.path.stat().st_mtime_ns for p in first_parts]
    second_parts = split_or_reuse_video_by_speech_gaps(
        long_video,
        min_duration_to_split_sec=10.0,
        target_max_chunk_sec=6.0,
    )
    assert len(second_parts) == len(first_parts)
    assert all(p.reused for p in second_parts)
    mtimes_after = [p.path.stat().st_mtime_ns for p in second_parts]
    assert mtimes_before == mtimes_after
