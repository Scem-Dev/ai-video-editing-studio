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
