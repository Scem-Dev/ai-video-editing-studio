"""Local GPU LLM Provider via Ollama (`AIProvider` implementation, $0 API cost).

Automatically selects the best locally installed Ollama model for the host's GPU VRAM,
integrates with `VramStageScheduler` so 8 GB GPUs cleanly evict VRAM between stages,
and supports both structured JSON outputs and multimodal image frames.
"""

from __future__ import annotations

import base64
import json
import re
from pathlib import Path
from typing import Any

import httpx

from app.ai.base import AIProvider, UploadedMediaHandle
from app.config import get_settings
from app.core.hardware_profile import get_hardware_profile
from app.core.vram_scheduler import vram_scheduler

_THINK_TAG_RE = re.compile(r"<think>[\s\S]*?</think>", re.IGNORECASE)


def _strip_reasoning_tags(text: str) -> str:
    cleaned = _THINK_TAG_RE.sub("", text or "").strip()
    return cleaned


class OllamaAIProvider(AIProvider):
    """Local GPU/CPU structured-output provider backed by Ollama `/api/chat`."""

    def __init__(
        self,
        *,
        base_url: str | None = None,
        default_model: str | None = None,
        vision_model: str | None = None,
        timeout_sec: float = 120.0,
    ) -> None:
        settings = get_settings()
        hw = get_hardware_profile()
        self.base_url = (base_url or settings.ollama_base_url or "http://127.0.0.1:11434").rstrip("/")
        self.default_model = default_model or hw.active_local_llm or hw.recommended_local_llm or "qwen3.5:9b"
        self.vision_model = vision_model or hw.active_local_vision_llm or self.default_model
        self.num_ctx = int(hw.local_llm_context_len or 8192)
        self.timeout_sec = float(timeout_sec)

    def _resolve_model(self, requested: str | None, *, has_images: bool) -> str:
        # Ignore Gemini cloud model names when callers pass Settings.gemini_model_*
        if requested and not requested.lower().startswith("gemini"):
            return requested
        return self.vision_model if has_images else self.default_model

    def _complete_json(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        json_schema: dict,
        model: str | None = None,
        media: list[UploadedMediaHandle] | None = None,
    ) -> str:
        images_b64: list[str] = []
        for h in media or []:
            if h.inline_b64 and h.mime_type.startswith("image/"):
                images_b64.append(h.inline_b64)
            elif h.uri and Path(h.uri).is_file() and h.mime_type.startswith("image/"):
                images_b64.append(base64.b64encode(Path(h.uri).read_bytes()).decode("ascii"))

        chosen_model = self._resolve_model(model, has_images=bool(images_b64))
        vram_scheduler.acquire_stage("local_llm")
        keep_alive = vram_scheduler.ollama_keep_alive_for_host()

        user_msg: dict[str, Any] = {
            "role": "user",
            "content": (
                f"{user_prompt}\n\n"
                "Return ONLY valid JSON matching the requested schema. No markdown fences or prose."
            ),
        }
        if images_b64:
            user_msg["images"] = images_b64

        base_payload: dict[str, Any] = {
            "model": chosen_model,
            "stream": False,
            "think": False,
            "keep_alive": keep_alive,
            "options": {
                "temperature": 0.35,
                "num_ctx": self.num_ctx,
            },
            "messages": [
                {"role": "system", "content": system_prompt},
                user_msg,
            ],
        }

        # Prefer strict JSON Schema format; fall back to plain `"json"` if a schema keyword isn't supported
        for fmt in (json_schema, "json"):
            payload = {**base_payload, "format": fmt}
            for attempt in range(2):
                try:
                    with httpx.Client(timeout=self.timeout_sec) as client:
                        resp = client.post(f"{self.base_url}/api/chat", json=payload)
                    if resp.status_code == 200:
                        vram_scheduler.mark_ollama_model_loaded(chosen_model)
                        data = resp.json()
                        content = str(((data.get("message") or {}).get("content")) or "")
                        cleaned = _strip_reasoning_tags(content)
                        if cleaned:
                            return cleaned
                        break
                    if resp.status_code == 400 and fmt != "json":
                        break
                    resp.raise_for_status()
                except (httpx.RemoteProtocolError, httpx.ReadError, httpx.ConnectError):
                    if attempt == 0:
                        import time as _t

                        _t.sleep(1.5)
                        continue
                    raise
                except httpx.HTTPStatusError:
                    if fmt != "json":
                        break
                    raise

        raise RuntimeError(f"Ollama model '{chosen_model}' returned empty JSON response.")

    def upload_media(self, file_path: Path, mime_type: str = "image/jpeg") -> UploadedMediaHandle:
        b64: str | None = None
        if mime_type.startswith("image/") and file_path.is_file():
            b64 = base64.b64encode(file_path.read_bytes()).decode("ascii")
        return UploadedMediaHandle(
            uri=str(file_path),
            mime_type=mime_type,
            provider_name="ollama",
            remote_id=file_path.name,
            inline_b64=b64,
        )

    def cleanup_media(self, handle: UploadedMediaHandle) -> None:
        return None


def get_local_llm_provider(*, require_running: bool = True) -> OllamaAIProvider | None:
    """Return a ready `OllamaAIProvider` when local GPU LLM is enabled and available on this machine."""
    settings = get_settings()
    if not getattr(settings, "local_llm_enabled", True):
        return None
    hw = get_hardware_profile()
    if not hw.active_local_llm:
        return None
    if require_running and not hw.ollama_running:
        return None
    return OllamaAIProvider(
        base_url=settings.ollama_base_url,
        default_model=hw.active_local_llm,
        vision_model=hw.active_local_vision_llm,
    )
