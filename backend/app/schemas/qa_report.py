"""Stage 5 QA Critic multimodal evaluation & RFC 6902 JSON Patch schemas."""

from __future__ import annotations

import re
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator


class RubricScores(BaseModel):
    visual_obstruction: float = Field(ge=0.0, le=10.0)
    timing_sync: float = Field(ge=0.0, le=10.0)
    pacing_fatigue: float = Field(ge=0.0, le=10.0)
    audio_balance: float = Field(ge=0.0, le=10.0)
    overall: float = Field(ge=0.0, le=10.0)


class QAIssue(BaseModel):
    issue_id: str
    timestamp_sec: float = Field(ge=0.0)
    category: Literal["visual_obstruction", "timing_sync", "pacing_fatigue", "audio_balance"]
    severity: Literal["critical", "major", "minor"]
    description: str


class JSONPatchOp(BaseModel):
    op: Literal["add", "remove", "replace"]
    path: str = Field(pattern=r"^/")
    value: Any = None

    @field_validator("path", mode="before")
    @classmethod
    def _normalize_rfc6902_pointer(cls, raw: Any) -> Any:
        if not isinstance(raw, str):
            return raw
        s = raw.strip()
        if not s:
            return "/events"
        # Strip accidental JSONPath or wrapper prefixes like `$.composition.events[4].y_norm` or `composition/events/4`
        s = re.sub(r"^\$\.?", "", s)
        s = re.sub(r"^/?composition(?=/|\.)", "", s)
        # Convert bracket/dot notation `events[4].position.y_norm` -> `events/4/position/y_norm`
        s = re.sub(r"\[(\d+)\]", r"/\1", s)
        s = s.replace(".", "/")
        s = re.sub(r"/+", "/", s)
        if not s.startswith("/"):
            s = "/" + s
        return s


class QAPatchProposal(BaseModel):
    patch_id: str
    issue_id: str
    reason: str
    operations: list[JSONPatchOp] = Field(min_length=1)


class QACritiqueReport(BaseModel):
    schema_version: str = "1.0"
    project_id: str
    composition_version_reviewed: int = Field(ge=1)
    iteration: int = Field(ge=1)
    scores: RubricScores
    approved_as_is: bool = False
    summary: str = ""
    issues: list[QAIssue] = Field(default_factory=list)
    patches: list[QAPatchProposal] = Field(default_factory=list)
