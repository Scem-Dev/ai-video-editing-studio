"""Tests for `-vn` silence detection, one-by-one `.txt`/`.json` transcript caching, and Gemini API cost tracking."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from unittest.mock import patch

import pytest

from app.core.cost_tracker import (
    USD_TO_INR,
    SpendCapExceededError,
    api_cost_context,
    assert_within_spend_cap,
    compute_call_cost_usd,
    estimate_stage_costs,
    extract_sdk_usage_detailed,
    get_usage_summary,
    record_api_usage,
    record_cache_hit,
    update_billing_settings,
)
from app.core.ffmpeg_utils import run_ffmpeg
from app.schemas.transcript import WordTimestamp
from app.services.transcription import (
    ClipTranscribeSpec,
    detect_silences_ffmpeg,
    transcribe_project_clips,
)


def _make_speech_gap_clip(out_path: Path) -> Path:
    """Create a tiny synthetic 3.0s MP4 clip with tone -> silence -> tone."""
    run_ffmpeg(
        [
            "-y",
            "-f",
            "lavfi",
            "-i",
            "color=c=black:s=320x240:r=24:d=3.0",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:duration=3.0",
            "-af",
            "volume=enable='between(t,1.0,1.9)':volume=0",
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-c:a",
            "aac",
            str(out_path),
        ]
    )
    return out_path


def test_detect_silences_uses_vn_and_finds_pause(tmp_path: Path) -> None:
    clip = _make_speech_gap_clip(tmp_path / "sample.mp4")

    real_run = subprocess.run
    captured_cmds: list[list[str]] = []

    def _spy_run(cmd, *args, **kwargs):
        if isinstance(cmd, list) and cmd and cmd[0] == "ffmpeg":
            captured_cmds.append(list(cmd))
        return real_run(cmd, *args, **kwargs)

    with patch("app.services.transcription.subprocess.run", side_effect=_spy_run):
        spans = detect_silences_ffmpeg(clip, noise_db=-35.0, min_duration_sec=0.45)

    assert captured_cmds, "Expected ffmpeg silencedetect invocation"
    assert "-vn" in captured_cmds[0], "detect_silences_ffmpeg must pass -vn to skip 4K video decoding"
    assert len(spans) == 1
    assert 0.85 <= spans[0].start_sec <= 1.15
    assert 1.75 <= spans[0].end_sec <= 2.05


def test_incremental_txt_json_save_and_zero_cost_cache_reuse(tmp_path: Path) -> None:
    storage_root = tmp_path / "storage"
    ext_shoot_dir = tmp_path / "usb_shoot"
    ext_shoot_dir.mkdir(parents=True)

    clip1 = _make_speech_gap_clip(ext_shoot_dir / "20261125_075105.mp4")
    clip2 = _make_speech_gap_clip(ext_shoot_dir / "20261125_075210.mp4")

    gemini_calls: list[str] = []

    def _fake_gemini_stt(mp3_path: Path, asset_id: str, duration_sec: float, *, project_id: str | None = None):
        gemini_calls.append(asset_id)
        return (
            "en",
            [
                WordTimestamp(id=f"{asset_id}_w0001", text="Hello", start_sec=0.1, end_sec=0.5),
                WordTimestamp(id=f"{asset_id}_w0002", text="world.", start_sec=2.0, end_sec=2.6),
            ],
        )

    specs = [
        ClipTranscribeSpec(
            asset_id="asset_a",
            audio_source_path=clip1,
            original_path=clip1,
            display_name=clip1.name,
            known_duration_sec=3.0,
        ),
        ClipTranscribeSpec(
            asset_id="asset_b",
            audio_source_path=clip2,
            original_path=clip2,
            display_name=clip2.name,
            known_duration_sec=3.0,
        ),
    ]

    with patch("app.services.transcription._transcribe_mp3_with_gemini", side_effect=_fake_gemini_stt):
        doc1 = transcribe_project_clips(
            "proj_test1",
            specs,
            mode="gemini",
            storage_root=storage_root,
        )

    assert len(gemini_calls) == 2
    assert len(doc1.clips) == 2

    # Verify per-clip .txt, .json, full_project_transcript.txt, AND external USB sidecar `_studio_transcripts/`
    proj_tr_dir = storage_root / "projects" / "proj_test1" / "transcripts"
    txt1 = proj_tr_dir / "001_20261125_075105.txt"
    json1 = proj_tr_dir / "001_20261125_075105.json"
    full_txt = proj_tr_dir / "full_project_transcript.txt"
    sidecar_txt = ext_shoot_dir / "_studio_transcripts" / "20261125_075105_transcript.txt"

    assert txt1.is_file()
    assert json1.is_file()
    assert full_txt.is_file()
    assert sidecar_txt.is_file()

    content = txt1.read_text(encoding="utf-8")
    assert "[00:00.10 - 00:00.50]  Hello" in content
    assert "[00:02.00 - 00:02.60]  world." in content
    assert "Detected Silences / Pauses" in content

    # Second run (e.g. retry after timeout or new project sharing same USB clips): ZERO Gemini calls!
    specs_retry = [
        ClipTranscribeSpec(
            asset_id="new_asset_x",
            audio_source_path=clip1,
            original_path=clip1,
            display_name=clip1.name,
            known_duration_sec=3.0,
        ),
        ClipTranscribeSpec(
            asset_id="new_asset_y",
            audio_source_path=clip2,
            original_path=clip2,
            display_name=clip2.name,
            known_duration_sec=3.0,
        ),
    ]
    with patch("app.services.transcription._transcribe_mp3_with_gemini", side_effect=_fake_gemini_stt):
        doc2 = transcribe_project_clips(
            "proj_test2",
            specs_retry,
            mode="gemini",
            storage_root=storage_root,
        )

    assert len(gemini_calls) == 2, "Cached clips must NOT re-invoke Gemini API"
    assert doc2.clips[0].words[0].id == "new_asset_x_w0001"

    usage = get_usage_summary("proj_test2", storage_root=storage_root)
    assert usage.project_cached_hits_count == 2
    assert usage.estimated_saved_usd > 0


def test_cost_tracker_historical_bootstrap_and_live_ledger(tmp_path: Path) -> None:
    storage_root = tmp_path / "storage"
    art_dir = storage_root / "projects" / "proj_demo" / "artifacts"
    art_dir.mkdir(parents=True)
    stock_dir = storage_root / "stock_cache"
    stock_dir.mkdir(parents=True)

    # Seed existing artifact + cached AI B-roll PNG
    (art_dir / "transcript_v1.json").write_text(
        json.dumps(
            {
                "project_id": "proj_demo",
                "clips": [{"asset_id": "c1", "duration_sec": 30.0, "words": [{"id": "w1", "text": "Hi"}]}],
            }
        ),
        encoding="utf-8",
    )
    (stock_dir / "ai_broll_abc123.png").write_bytes(b"PNGDATA")

    # First summary call bootstraps historical estimates automatically
    initial = get_usage_summary("proj_demo", storage_root=storage_root)
    assert initial.has_historical_estimates is True
    assert initial.call_count == 2
    assert initial.total_usd > 0.039
    assert abs(initial.total_inr - round(initial.total_usd * USD_TO_INR, 4)) < 0.01

    # Record a live Creative Director call + a cache hit
    with api_cost_context("proj_demo", "creative_director"):
        record_api_usage(
            model="gemini-4-neon",
            input_tokens=10_000,
            output_tokens=2_000,
            media_seconds=20.0,
            storage_root=storage_root,
        )
        record_cache_hit(
            stage="ai_broll_image",
            model="gemini-3.1-flash-lite-image",
            saved_usd=0.039,
            storage_root=storage_root,
        )

    updated = get_usage_summary("proj_demo", storage_root=storage_root)
    assert updated.project_call_count == 2  # 1 historical transcript + 1 live creative_director
    assert updated.project_cached_hits_count == 1
    stages = {s.stage: s for s in updated.by_stage}
    assert "creative_director" in stages
    assert stages["creative_director"].input_tokens == 10_000


def test_interactions_usage_extracts_thought_tokens_and_official_paid_rates() -> None:
    class _FakeInteractionUsage:
        total_input_tokens = 100_000
        total_cached_tokens = 20_000
        total_output_tokens = 4_000
        total_thought_tokens = 6_000
        total_tokens = 110_000

    class _FakeInteraction:
        usage = _FakeInteractionUsage()

    det = extract_sdk_usage_detailed(_FakeInteraction(), model="gemini-4-neon")
    assert det.estimated is False
    assert det.input_tokens == 100_000
    assert det.cached_input_tokens == 20_000
    assert det.output_tokens == 4_000
    assert det.thought_tokens == 6_000

    # gemini-4-neon: 80k uncached @ $3.00 ($0.24) + 20k cached @ $0.15 ($0.003) + 10k (out+thought) @ $15.00 ($0.15)
    usd = compute_call_cost_usd(
        "gemini-4-neon",
        input_tokens=det.input_tokens,
        cached_input_tokens=det.cached_input_tokens,
        output_tokens=det.output_tokens,
        thought_tokens=det.thought_tokens,
    )
    assert abs(usd - 0.393) < 1e-6

    # gemini-4-hydrogen: 1M in @ $1.50 + 100k out @ $7.50 = $2.25
    hyd_usd = compute_call_cost_usd("gemini-4-hydrogen", input_tokens=1_000_000, output_tokens=100_000)
    assert abs(hyd_usd - 2.25) < 1e-6

    # Flex tier is exactly 50% of Standard Paid Tier!
    hyd_flex = compute_call_cost_usd(
        "gemini-4-hydrogen", input_tokens=1_000_000, output_tokens=100_000, service_tier="flex"
    )
    assert abs(hyd_flex - 1.125) < 1e-6


def test_spend_cap_enforcement_and_stage_estimates(tmp_path: Path) -> None:
    storage_root = tmp_path / "storage"
    cfg = update_billing_settings(
        {"service_tier": "flex", "project_spend_cap_inr": 10.0, "allow_paid_ai_broll": False},
        storage_root=storage_root,
    )
    assert cfg.service_tier == "flex"
    assert cfg.allow_paid_ai_broll is False

    # Under cap initially
    assert_within_spend_cap("proj_cap", storage_root=storage_root)

    # Record ~₹20 worth of tokens -> should trigger SpendCapExceededError
    record_api_usage(
        model="gemini-3.8-flash",
        input_tokens=200_000,
        output_tokens=50_000,
        service_tier="flex",
        project_id="proj_cap",
        stage="storyboard",
        storage_root=storage_root,
    )
    with pytest.raises(SpendCapExceededError):
        assert_within_spend_cap("proj_cap", storage_root=storage_root)

    ests = estimate_stage_costs(clip_count=12, short_count=3, storage_root=storage_root)
    assert any(e.stage == "shorts_planner" and e.service_tier == "flex" for e in ests)
    assert any(e.is_free_local and e.estimated_inr_with_gst == 0.0 for e in ests)
