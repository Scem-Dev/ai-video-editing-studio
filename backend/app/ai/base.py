"""Swappable AIProvider interface with strict Pydantic structured-output validation and retries."""

from __future__ import annotations

import json
import re
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import TypeVar

from pydantic import BaseModel, ValidationError

T = TypeVar("T", bound=BaseModel)


@dataclass(frozen=True)
class UploadedMediaHandle:
    uri: str
    mime_type: str
    provider_name: str
    remote_id: str | None = None
    duration_sec: float = 0.0
    inline_b64: str | None = None
    local_path: str | None = None
    owner_key_tier: str = "paid"


class AIValidationError(RuntimeError):
    """Raised when an AI provider fails schema validation after all retry attempts."""


def extract_json_payload(raw_text: str) -> str:
    """Strip markdown code fences if a model wraps JSON inside ```json ... ```."""
    text = raw_text.strip()
    fence = re.search(r"```(?:json)?\s*([\s\S]*?)\s*```", text)
    if fence:
        return fence.group(1).strip()
    return text


class AIProvider(ABC):
    """Abstract interface for all multimodal & structured-output AI calls."""

    @abstractmethod
    def _complete_json(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        json_schema: dict,
        model: str | None = None,
        media: list[UploadedMediaHandle] | None = None,
    ) -> str:
        """Execute a single model turn expecting raw JSON conforming to `json_schema`."""
        raise NotImplementedError

    @abstractmethod
    def upload_media(self, file_path: Path, mime_type: str = "video/mp4") -> UploadedMediaHandle:
        raise NotImplementedError

    @abstractmethod
    def cleanup_media(self, handle: UploadedMediaHandle) -> None:
        raise NotImplementedError

    def generate_structured(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        response_model: type[T],
        model: str | None = None,
        media: list[UploadedMediaHandle] | None = None,
        max_retries: int = 3,
    ) -> T:
        """Call the provider and strictly validate output against `response_model`, retrying on error."""
        schema = response_model.model_json_schema()
        current_prompt = user_prompt
        last_error = ""

        for attempt in range(1, max_retries + 1):
            raw_text = self._complete_json(
                system_prompt=system_prompt,
                user_prompt=current_prompt,
                json_schema=schema,
                model=model,
                media=media,
            )
            cleaned = extract_json_payload(raw_text)
            try:
                parsed = json.loads(cleaned)
                return response_model.model_validate(parsed)
            except (json.JSONDecodeError, ValidationError) as exc:
                last_error = str(exc)
                if attempt < max_retries:
                    current_prompt = (
                        f"{user_prompt}\n\n"
                        f"PREVIOUS ATTEMPT ({attempt}) FAILED SCHEMA VALIDATION.\n"
                        f"Fix every error below and return ONLY valid JSON matching the schema:\n"
                        f"{last_error}"
                    )

        raise AIValidationError(
            f"AI output failed validation for {response_model.__name__} after {max_retries} attempts: {last_error}"
        )

    def analyze_video_structured(
        self,
        *,
        video_path: Path,
        system_prompt: str,
        user_prompt: str,
        response_model: type[T],
        model: str | None = None,
        max_retries: int = 3,
    ) -> T:
        handle = self.upload_media(video_path, mime_type="video/mp4")
        try:
            return self.generate_structured(
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                response_model=response_model,
                model=model,
                media=[handle],
                max_retries=max_retries,
            )
        finally:
            self.cleanup_media(handle)
