"""Tests for strict Flex-only policy (900s timeout, zero SDK retries, never Standard) & parallel contact-sheet batching."""

from __future__ import annotations

import json
import subprocess
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from app.ai.base import AIProvider, UploadedMediaHandle
from app.ai.gemini_provider import GeminiAIProvider, fast_standard_tier_context
from app.core.cost_tracker import StudioBillingSettings
from app.core.queue import JobCancelledError
from app.services import folder_vault
from app.services.folder_vault import (
    _AIVaultBatchResponse,
    _AIVaultClipTagItem,
    load_folder_vault_index,
    scan_and_index_folder,
)


def _make_tiny_clip(dest: Path, duration: float = 2.5) -> Path:
    subprocess.run(
        [
            "ffmpeg",
            "-nostdin",
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            f"color=c=navy:s=160x240:r=15:d={duration}",
            "-f",
            "lavfi",
            "-i",
            f"anullsrc=r=44100:cl=stereo:d={duration}",
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-shortest",
            str(dest),
        ],
        check=True,
        capture_output=True,
    )
    return dest


def test_gemini_provider_tries_flex_first_then_falls_back_to_standard_safely(monkeypatch) -> None:
    """Verify SDK max_retries=0, Flex tried first, Standard fallback on 503/timeout, and 404 fast-fail."""
    real_provider = GeminiAIProvider(api_key="dummy_test_key")
    rc = real_provider._client.interactions.sdk_configuration.retry_config
    assert rc is not None and rc.max_retries == 0

    provider = object.__new__(GeminiAIProvider)
    provider.api_key = "test_key"
    provider.default_model = "gemini-3.5-flash-lite"

    monkeypatch.setattr(
        "app.ai.gemini_provider.get_billing_settings",
        lambda: StudioBillingSettings(service_tier="flex", thinking_level="low"),
    )
    monkeypatch.setattr("app.ai.gemini_provider.assert_within_spend_cap", lambda *a, **k: None)
    monkeypatch.setattr("app.ai.gemini_provider.record_api_usage", lambda **kw: None)
    t_box = [0.0]

    def _adv_mono():
        t_box[0] += 100.0
        return t_box[0]

    monkeypatch.setattr("app.ai.gemini_provider.time.monotonic", _adv_mono)

    # 1. Flex throws 503 high demand twice -> automatically falls back to Standard and succeeds!
    seen_tiers: list[str | None] = []
    seen_timeouts: list[float | None] = []

    class _Flex503ThenStdOk:
        def create(self, **kwargs):
            seen_tiers.append(kwargs.get("service_tier"))
            seen_timeouts.append(kwargs.get("timeout"))
            if kwargs.get("service_tier") == "flex":
                raise RuntimeError("Error code: 503 - service_unavailable: high demand")
            return SimpleNamespace(output_text='{"ok": true}', usage=None)

    provider._client = SimpleNamespace(interactions=_Flex503ThenStdOk())
    out_txt = provider._complete_json(
        system_prompt="sys",
        user_prompt="usr",
        json_schema={"title": "Demo", "type": "object"},
        model="gemini-3.5-flash-lite",
    )
    assert out_txt == '{"ok": true}'
    assert seen_tiers == ["flex", "flex", None]  # 2 Flex attempts -> 1 Standard fallback!
    assert seen_timeouts == [150.0, 150.0, 240.0]

    # Heavy Gemini 4 reasoning models get extended timeouts (Flex 240s, Standard 480s)
    h4_timeouts: list[float | None] = []

    class _H4Capture:
        def create(self, **kwargs):
            h4_timeouts.append(kwargs.get("timeout"))
            if kwargs.get("service_tier") == "flex":
                raise TimeoutError("Flex timed out")
            return SimpleNamespace(output_text='{"ok": true}', usage=None)

    provider._client = SimpleNamespace(interactions=_H4Capture())
    provider._complete_json(
        system_prompt="sys",
        user_prompt="usr",
        json_schema={"title": "Demo", "type": "object"},
        model="gemini-4-hydrogen",
    )
    assert h4_timeouts == [240.0, 480.0]

    # 2. Flex TimeoutError falls back IMMEDIATELY to Standard (no 2nd Flex wait!)
    timeout_tiers: list[str | None] = []

    class _FlexTimeoutThenStdOk:
        def create(self, **kwargs):
            timeout_tiers.append(kwargs.get("service_tier"))
            if kwargs.get("service_tier") == "flex":
                raise TimeoutError("The read operation timed out")
            return SimpleNamespace(output_text='{"ok": true}', usage=None)

    provider._client = SimpleNamespace(interactions=_FlexTimeoutThenStdOk())
    out2 = provider._complete_json(
        system_prompt="sys",
        user_prompt="usr",
        json_schema={"title": "Demo", "type": "object"},
        model="gemini-3.5-flash-lite",
    )
    assert out2 == '{"ok": true}'
    assert timeout_tiers == ["flex", None]

    # 3. fast_standard_tier_context uses Standard directly for tiny QA checks
    qa_tiers: list[str | None] = []

    class _CaptureTier:
        def create(self, **kwargs):
            qa_tiers.append(kwargs.get("service_tier"))
            return SimpleNamespace(output_text='{"ok": true}', usage=None)

    provider._client = SimpleNamespace(interactions=_CaptureTier())
    with fast_standard_tier_context():
        provider._complete_json(
            system_prompt="sys",
            user_prompt="usr",
            json_schema={"title": "Demo", "type": "object"},
            model="gemini-3.5-flash-lite",
        )
    assert qa_tiers == [None]

    # 4. Permanent 404 model-not-found fails fast in 1 attempt without wasting Standard call!
    not_found_calls = 0

    class _NotFoundInteractions:
        def create(self, **kwargs):
            nonlocal not_found_calls
            not_found_calls += 1
            raise RuntimeError("Error code: 404 - not_found: model no longer available")

    provider._client = SimpleNamespace(interactions=_NotFoundInteractions())
    with pytest.raises(RuntimeError, match="404"):
        provider._complete_json(
            system_prompt="sys",
            user_prompt="usr",
            json_schema={"title": "Demo", "type": "object"},
            model="gemini-2.5-flash",
        )
    assert not_found_calls == 1


def test_parallel_flex_contact_sheet_batching_packs_6_clips_per_call_and_caches(tmp_path: Path, monkeypatch) -> None:
    """8 working clips are packed into 2 parallel Flex contact-sheet batches (6 + 2) instead of 8 video uploads."""
    working = tmp_path / "working_shoot"
    working.mkdir()
    for i in range(8):
        _make_tiny_clip(working / f"clip_{i + 1:02d}.mp4", duration=2.5)

    class _StubLiveAI(AIProvider):
        def upload_media(self, file_path: Path, mime_type: str = "image/jpeg") -> UploadedMediaHandle:
            return UploadedMediaHandle(uri=str(file_path), mime_type=mime_type, provider_name="stub")

        def cleanup_media(self, handle: UploadedMediaHandle) -> None:
            return None

        def _complete_json(self, *, system_prompt, user_prompt, json_schema, model=None, media=None) -> str:
            return "{}"

    active_now = 0
    max_concurrent = 0
    batch_sizes: list[int] = []
    lock = threading.Lock()
    ai_first_start: float | None = None
    ai_last_end: float | None = None

    def _fake_vision_batch(_ai, *, user_prompt: str, **_kwargs) -> _AIVaultBatchResponse:
        nonlocal active_now, max_concurrent, ai_first_start, ai_last_end
        # Parse payload JSON block out of `user_prompt`
        j_str = user_prompt.split("```json\n", 1)[1].rsplit("\n```", 1)[0]
        items = json.loads(j_str)
        with lock:
            if ai_first_start is None:
                ai_first_start = time.monotonic()
            active_now += 1
            max_concurrent = max(max_concurrent, active_now)
            batch_sizes.append(len(items))
        time.sleep(0.20)
        with lock:
            active_now -= 1
            ai_last_end = time.monotonic()
        return _AIVaultBatchResponse(
            clips=[
                _AIVaultClipTagItem(
                    clip_id=it["clip_id"],
                    visual_summary=f"Batched summary for {it['filename']}",
                    domain_category="ev_auto_expo",
                    framing_quality_score=8,
                    usable_as_broll=True,
                    tags=["expo", "scooter"],
                )
                for it in items
            ]
        )

    monkeypatch.setattr(folder_vault, "_call_vision_with_fallback", _fake_vision_batch)
    monkeypatch.setattr(
        folder_vault,
        "get_settings",
        lambda: SimpleNamespace(ai_provider="gemini", storage_path=tmp_path),
    )

    progress_msgs: list[tuple[float, str]] = []
    idx1 = scan_and_index_folder(
        working,
        category="working",
        project_id="proj_batch1",
        provider=_StubLiveAI(),
        on_progress=lambda p, msg: progress_msgs.append((p, msg)),
    )

    assert idx1.total_clips == 8
    assert idx1.newly_analyzed_count == 8
    assert sorted(batch_sizes) == [2, 6]  # Exactly 2 Flex calls total for 8 clips!
    assert max_concurrent == 2  # Both Flex batches ran in parallel!
    assert ai_first_start is not None and ai_last_end is not None
    assert (ai_last_end - ai_first_start) < 0.36
    assert any("Flex contact-sheet batch" in m for _, m in progress_msgs)
    assert any("(2/2, Flex -50%)" in m for _, m in progress_msgs)

    # Re-scan skips all 8 cached clips with ZERO new AI calls!
    prev_batches = len(batch_sizes)
    idx2 = scan_and_index_folder(
        working,
        category="working",
        project_id="proj_batch1",
        provider=_StubLiveAI(),
    )
    assert idx2.cached_skipped_count == 8
    assert len(batch_sizes) == prev_batches


def test_incremental_checkpoint_preserves_completed_batch_on_cancellation(tmp_path: Path, monkeypatch) -> None:
    """If cancelled while batch 2 is running, all 6 clips from completed batch 1 stay cached in `folder_index.json`."""
    working = tmp_path / "working_cancel"
    working.mkdir()
    for i in range(8):
        _make_tiny_clip(working / f"take_{i + 1:02d}.mp4", duration=2.5)

    class _StubLiveAI(AIProvider):
        def upload_media(self, file_path: Path, mime_type: str = "image/jpeg") -> UploadedMediaHandle:
            return UploadedMediaHandle(uri=str(file_path), mime_type=mime_type, provider_name="stub")

        def cleanup_media(self, handle: UploadedMediaHandle) -> None:
            return None

        def _complete_json(self, *, system_prompt, user_prompt, json_schema, model=None, media=None) -> str:
            return "{}"

    def _cancel_on_small_batch(_ai, *, user_prompt: str, **_kwargs) -> _AIVaultBatchResponse:
        j_str = user_prompt.split("```json\n", 1)[1].rsplit("\n```", 1)[0]
        items = json.loads(j_str)
        if len(items) == 6:
            return _AIVaultBatchResponse(
                clips=[
                    _AIVaultClipTagItem(
                        clip_id=it["clip_id"],
                        visual_summary="Saved in batch 1",
                        usable_as_broll=True,
                    )
                    for it in items
                ]
            )
        time.sleep(0.15)
        raise JobCancelledError("Stopped by user")

    monkeypatch.setattr(folder_vault, "_call_vision_with_fallback", _cancel_on_small_batch)
    monkeypatch.setattr(
        folder_vault,
        "get_settings",
        lambda: SimpleNamespace(ai_provider="gemini", storage_path=tmp_path),
    )

    with pytest.raises(JobCancelledError):
        scan_and_index_folder(working, category="working", project_id="proj_c2", provider=_StubLiveAI())

    partial = load_folder_vault_index(working)
    assert partial is not None
    assert len(partial.clips) == 6
    assert all(c.ai_analyzed for c in partial.clips)
    assert all(c.visual_summary == "Saved in batch 1" for c in partial.clips)
