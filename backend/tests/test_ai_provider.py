"""Tests for AIProvider automatic schema-validation retry loop and MockAIProvider take ranking."""

from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import BaseModel, Field

from app.ai.base import AIProvider, AIValidationError, UploadedMediaHandle
from app.ai.mock_provider import MockAIProvider
from app.schemas.transcript import ClipTranscript, TranscriptDocument, WordTimestamp
from app.services.script_director import generate_script_proposal


class _TinySchema(BaseModel):
    score: int = Field(ge=1, le=10)
    label: str


class _FlakyProvider(AIProvider):
    def __init__(self, responses: list[str]) -> None:
        self._responses = responses
        self.calls = 0

    def upload_media(self, file_path: Path, mime_type: str = "video/mp4") -> UploadedMediaHandle:
        return UploadedMediaHandle(uri="mock://x", mime_type=mime_type, provider_name="flaky")

    def cleanup_media(self, handle: UploadedMediaHandle) -> None:
        return None

    def _complete_json(self, *, system_prompt, user_prompt, json_schema, model=None, media=None) -> str:
        idx = min(self.calls, len(self._responses) - 1)
        self.calls += 1
        return self._responses[idx]


def test_ai_provider_retries_on_validation_error_and_recovers():
    provider = _FlakyProvider(
        responses=[
            '{"score": 999, "label": "too_high"}',  # fails ge/le validation
            '```json\n{"score": 8, "label": "fixed"}\n```',  # valid on retry 2
        ]
    )
    out = provider.generate_structured(
        system_prompt="sys",
        user_prompt="usr",
        response_model=_TinySchema,
        max_retries=3,
    )
    assert provider.calls == 2
    assert out.score == 8
    assert out.label == "fixed"


def test_ai_provider_raises_after_exhausting_retries():
    provider = _FlakyProvider(responses=["not json", '{"score": -1}'])
    with pytest.raises(AIValidationError):
        provider.generate_structured(
            system_prompt="sys",
            user_prompt="usr",
            response_model=_TinySchema,
            max_retries=2,
        )
    assert provider.calls == 2


def test_script_director_groups_repeated_takes_and_ranks_clean_take_first():
    transcript = TranscriptDocument(
        project_id="proj_takes",
        clips=[
            ClipTranscript(
                asset_id="clip_1",
                duration_sec=10.0,
                words=[
                    # Take 1 with filler "Um"
                    WordTimestamp(id="w1", text="Um", start_sec=0.5, end_sec=0.8, confidence=0.7),
                    WordTimestamp(id="w2", text="welcome", start_sec=0.9, end_sec=1.3, confidence=0.88),
                    WordTimestamp(id="w3", text="to", start_sec=1.35, end_sec=1.5, confidence=0.9),
                    WordTimestamp(id="w4", text="the", start_sec=1.55, end_sec=1.7, confidence=0.9),
                    WordTimestamp(id="w5", text="studio.", start_sec=1.75, end_sec=2.2, confidence=0.9),
                    # Pause > 0.65s -> Take 2 (clean repeat)
                    WordTimestamp(id="w6", text="Welcome", start_sec=3.2, end_sec=3.6, confidence=0.98),
                    WordTimestamp(id="w7", text="to", start_sec=3.65, end_sec=3.8, confidence=0.98),
                    WordTimestamp(id="w8", text="the", start_sec=3.85, end_sec=4.0, confidence=0.98),
                    WordTimestamp(id="w9", text="studio.", start_sec=4.05, end_sec=4.5, confidence=0.98),
                    # Distinct next line
                    WordTimestamp(id="w10", text="Let's", start_sec=5.5, end_sec=5.9, confidence=0.96),
                    WordTimestamp(id="w11", text="start", start_sec=6.0, end_sec=6.4, confidence=0.96),
                    WordTimestamp(id="w12", text="editing.", start_sec=6.45, end_sec=7.0, confidence=0.96),
                ],
            )
        ],
    )

    proposal = generate_script_proposal(transcript, transcript_version=1, provider=MockAIProvider())
    assert len(proposal.segments) == 2
    first_seg = proposal.segments[0]
    assert len(first_seg.takes) == 2
    best = next(t for t in first_seg.takes if t.take_id == first_seg.selected_take_id)
    # Clean Take 2 (3.2–4.5s) must beat filler Take 1 (0.5–2.2s)
    assert best.start_sec == pytest.approx(3.2)
    assert best.rank == 1


def test_config_enforces_min_gemini_38_and_blocks_lite_models():
    from app.config import Settings, enforce_min_gemini_38_non_lite

    assert enforce_min_gemini_38_non_lite("gemini-3.5-flash-lite") == "gemini-3.8-flash"
    assert enforce_min_gemini_38_non_lite("gemini-3.8-flash-lite") == "gemini-3.8-flash"
    assert enforce_min_gemini_38_non_lite("gemini-2.5-flash") == "gemini-3.8-flash"
    assert enforce_min_gemini_38_non_lite("gemini-3.6-flash") == "gemini-3.8-flash"
    assert enforce_min_gemini_38_non_lite("gemini-3.8-flash") == "gemini-3.8-flash"
    assert enforce_min_gemini_38_non_lite("gemini-4-hydrogen") == "gemini-4-hydrogen"
    assert enforce_min_gemini_38_non_lite("gemini-4-neon") == "gemini-4-neon"

    s = Settings(
        gemini_model_transcribe="gemini-3.5-flash-lite",
        gemini_model_storyboard="gemini-2.5-flash",
        gemini_model_script_director="gemini-4-hydrogen",
    )
    assert s.gemini_model_transcribe == "gemini-3.8-flash"
    assert s.gemini_model_storyboard == "gemini-3.8-flash"
    assert s.gemini_model_script_director == "gemini-4-hydrogen"


def test_gemini_free_tier_first_with_automatic_paid_failover_and_cooldown():
    from types import SimpleNamespace
    from app.ai.gemini_provider import (
        GeminiAIProvider,
        _parse_free_tier_cooldown_sec,
        clear_free_tier_cooldowns,
        get_free_tier_cooldown_snapshot,
        is_free_tier_available_for_model,
    )
    from app.config import Settings

    # 1. Key-pair resolution supports both layouts seamlessly
    s1 = Settings(gemini_api_key="FREE_KEY", gemini_free_api_key="", gemini_paid_api_key="PAID_KEY")
    assert s1.resolved_gemini_keys == ("FREE_KEY", "PAID_KEY")
    s2 = Settings(gemini_free_api_key="FREE_KEY", gemini_api_key="PAID_KEY", gemini_paid_api_key="")
    assert s2.resolved_gemini_keys == ("FREE_KEY", "PAID_KEY")
    s3 = Settings(gemini_api_key="SINGLE_KEY", gemini_free_api_key="", gemini_paid_api_key="")
    assert s3.resolved_gemini_keys == (None, "SINGLE_KEY")

    # 2. Retry hint parsing ("Please retry in 45m36s")
    cd_sec = _parse_free_tier_cooldown_sec(
        "Rate limit exceeded for model gemini-3.8-flash (limit: 20 requests per day on Free Tier). Please retry in 45m36s."
    )
    assert 45 * 60 + 36 <= cd_sec <= 46 * 60

    # 3. Live failover behavior: Free tried first -> on 429 switches to Paid & cools down ONLY that model
    clear_free_tier_cooldowns()
    calls: list[tuple[str, str]] = []

    class _FakeInteractions:
        def __init__(self, tier_label: str, fail_models: set[str]):
            self.tier_label = tier_label
            self.fail_models = fail_models

        def create(self, **kwargs):
            mdl = kwargs["model"]
            calls.append((self.tier_label, mdl))
            if mdl in self.fail_models:
                raise RuntimeError(
                    f"Error code: 429 - Rate limit exceeded for model {mdl} "
                    f"(limit: 20 requests per day on Free Tier). Please retry in 45m36s."
                )
            return SimpleNamespace(
                output_text='{"score": 9, "label": "' + self.tier_label + '"}',
                usage=SimpleNamespace(input_tokens=100, output_tokens=20),
            )

    prov = GeminiAIProvider.__new__(GeminiAIProvider)
    prov.free_api_key = "FREE"
    prov.paid_api_key = "PAID"
    prov.api_key = "PAID"
    prov.default_model = "gemini-3.8-flash"
    prov._free_client = SimpleNamespace(interactions=_FakeInteractions("free", {"gemini-3.8-flash"}))
    prov._paid_client = SimpleNamespace(interactions=_FakeInteractions("paid", set()))
    prov._client = prov._paid_client

    # Call 1 (gemini-3.8-flash): tries Free -> hits 429 -> seamlessly succeeds on Paid!
    out1 = prov.generate_structured(
        system_prompt="sys",
        user_prompt="usr",
        response_model=_TinySchema,
        model="gemini-3.8-flash",
    )
    assert out1.label == "paid"
    assert calls == [("free", "gemini-3.8-flash"), ("paid", "gemini-3.8-flash")]
    assert not is_free_tier_available_for_model("gemini-3.8-flash")
    assert "gemini-3.8-flash" in get_free_tier_cooldown_snapshot()

    # Call 2 (gemini-3.8-flash): skips cooled-down Free key and goes straight to Paid!
    calls.clear()
    out2 = prov.generate_structured(
        system_prompt="sys",
        user_prompt="usr",
        response_model=_TinySchema,
        model="gemini-3.8-flash",
    )
    assert out2.label == "paid"
    assert calls == [("paid", "gemini-3.8-flash")]

    # Call 3 (different model gemini-4-hydrogen): STILL tries Free key first and succeeds at $0!
    calls.clear()
    out3 = prov.generate_structured(
        system_prompt="sys",
        user_prompt="usr",
        response_model=_TinySchema,
        model="gemini-4-hydrogen",
    )
    assert out3.label == "free"
    assert calls == [("free", "gemini-4-hydrogen")]
    clear_free_tier_cooldowns()
