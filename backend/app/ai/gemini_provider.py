"""Google Gemini AIProvider built on the current `google-genai` SDK (Files + Interactions API)."""

from __future__ import annotations

import base64
import time
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path
from typing import Any

from app.ai.base import AIProvider, UploadedMediaHandle
from app.config import get_settings
from app.core.cost_tracker import (
    assert_within_spend_cap,
    extract_sdk_usage_detailed,
    get_billing_settings,
    record_api_usage,
)
from app.core.ffmpeg_utils import probe_media

_PREFER_STANDARD_TIER: ContextVar[bool] = ContextVar("gemini_prefer_standard_tier", default=False)


@contextmanager
def fast_standard_tier_context() -> Iterator[None]:
    """Bypass slow Flex queue waits for tiny latency-critical calls (e.g., 1-image Pre-Render QA)."""
    tok = _PREFER_STANDARD_TIER.set(True)
    try:
        yield
    finally:
        _PREFER_STANDARD_TIER.reset(tok)


class GeminiAIProvider(AIProvider):
    def __init__(self, api_key: str | None = None, default_model: str | None = None) -> None:
        settings = get_settings()
        self.api_key = api_key or settings.gemini_api_key
        if not self.api_key or self.api_key == "your_gemini_api_key_here":
            raise ValueError("GEMINI_API_KEY is not configured. Set it in `.env` or use AI_PROVIDER=mock.")
        self.default_model = default_model or settings.gemini_model_script_director

        from google import genai

        self._client = genai.Client(api_key=self.api_key)

    def upload_media(self, file_path: Path, mime_type: str = "video/mp4") -> UploadedMediaHandle:
        # Fast inline path for compact images (keyframes / contact sheets): zero Files API roundtrips!
        if mime_type.startswith("image/") and file_path.is_file() and file_path.stat().st_size <= 4 * 1024 * 1024:
            b64 = base64.b64encode(file_path.read_bytes()).decode("ascii")
            return UploadedMediaHandle(
                uri=f"inline://{file_path.name}",
                mime_type=mime_type,
                provider_name="gemini",
                remote_id=None,
                duration_sec=0.0,
                inline_b64=b64,
            )

        dur_sec = 0.0
        try:
            dur_sec = float(probe_media(file_path).duration_sec or 0.0)
        except Exception:  # noqa: BLE001
            dur_sec = 0.0

        uploaded = self._client.files.upload(file=str(file_path))
        # Poll until uploaded video finishes server-side processing
        name = getattr(uploaded, "name", None)
        if name:
            for _ in range(60):
                meta = self._client.files.get(name=name)
                state = getattr(meta, "state", None)
                state_str = str(state).upper() if state is not None else "ACTIVE"
                if "ACTIVE" in state_str or "SUCCEEDED" in state_str:
                    uploaded = meta
                    break
                if "FAILED" in state_str:
                    raise RuntimeError(f"Gemini file processing failed for {file_path.name}")
                time.sleep(2.0)

        return UploadedMediaHandle(
            uri=uploaded.uri,
            mime_type=getattr(uploaded, "mime_type", None) or mime_type,
            provider_name="gemini",
            remote_id=getattr(uploaded, "name", None),
            duration_sec=dur_sec,
        )

    def cleanup_media(self, handle: UploadedMediaHandle) -> None:
        if handle.remote_id:
            try:
                self._client.files.delete(name=handle.remote_id)
            except Exception:  # noqa: BLE001
                pass

    def _complete_json(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        json_schema: dict,
        model: str | None = None,
        media: list[UploadedMediaHandle] | None = None,
    ) -> str:
        target_model = model or self.default_model
        input_items: list[dict[str, Any]] = []
        for item in media or []:
            if item.inline_b64:
                m_type = "image" if item.mime_type.startswith("image/") else "document"
                input_items.append({"type": m_type, "data": item.inline_b64, "mime_type": item.mime_type})
                continue
            media_type = (
                "video"
                if item.mime_type.startswith("video/")
                else (
                    "audio"
                    if item.mime_type.startswith("audio/")
                    else ("image" if item.mime_type.startswith("image/") else "document")
                )
            )
            input_items.append({"type": media_type, "uri": item.uri, "mime_type": item.mime_type})
        input_items.append({"type": "text", "text": user_prompt})

        assert_within_spend_cap()
        billing_cfg = get_billing_settings()
        use_flex = (billing_cfg.service_tier == "flex") and (not _PREFER_STANDARD_TIER.get())
        thinking_lvl = billing_cfg.thinking_level or "low"

        def _invoke_once(*, tier: str, include_thinking: bool) -> Any:
            kwargs: dict[str, Any] = {
                "model": target_model,
                "system_instruction": system_prompt,
                "input": input_items,
                "response_format": {
                    "type": "text",
                    "mime_type": "application/json",
                    "schema": json_schema,
                },
            }
            if tier == "flex":
                kwargs["service_tier"] = "flex"
            if include_thinking and thinking_lvl in ("low", "medium", "high"):
                kwargs["generation_config"] = {"thinking_level": thinking_lvl}
            return self._client.interactions.create(**kwargs)

        used_tier = "flex" if use_flex else "standard"
        interaction: Any = None
        if use_flex:
            last_err: Exception | None = None
            for attempt in range(3):
                try:
                    interaction = _invoke_once(tier="flex", include_thinking=True)
                    used_tier = "flex"
                    break
                except Exception as exc:  # noqa: BLE001
                    err_s = str(exc).lower()
                    if "thinking" in err_s or "generation_config" in err_s:
                        try:
                            interaction = _invoke_once(tier="flex", include_thinking=False)
                            used_tier = "flex"
                            break
                        except Exception as exc2:  # noqa: BLE001
                            last_err = exc2
                    else:
                        last_err = exc
                    if attempt < 2:
                        time.sleep(4.0 * (2**attempt))
            if interaction is None:
                try:
                    interaction = _invoke_once(tier="standard", include_thinking=True)
                    used_tier = "standard"
                except Exception as std_exc:  # noqa: BLE001
                    if "thinking" in str(std_exc).lower() or "generation_config" in str(std_exc).lower():
                        interaction = _invoke_once(tier="standard", include_thinking=False)
                        used_tier = "standard"
                    elif last_err is not None:
                        raise std_exc from last_err
                    else:
                        raise
        else:
            try:
                interaction = _invoke_once(tier="standard", include_thinking=True)
            except Exception as std_exc:  # noqa: BLE001
                if "thinking" in str(std_exc).lower() or "generation_config" in str(std_exc).lower():
                    interaction = _invoke_once(tier="standard", include_thinking=False)
                else:
                    raise

        text = getattr(interaction, "output_text", None)
        out_str = str(text) if text else ""

        audio_sec = sum(m.duration_sec for m in (media or []) if m.mime_type.startswith("audio/"))
        video_sec = sum(m.duration_sec for m in (media or []) if m.mime_type.startswith("video/"))
        img_cnt = sum(1 for m in (media or []) if m.mime_type.startswith("image/"))
        det = extract_sdk_usage_detailed(
            interaction,
            model=target_model,
            prompt_chars=len(system_prompt) + len(user_prompt) + len(str(json_schema)),
            output_chars=len(out_str),
            audio_seconds=audio_sec,
            video_seconds=video_sec,
            image_count=img_cnt,
        )
        # Always log usage BEFORE raising on empty output so billed thinking/prompt tokens are never hidden!
        record_api_usage(
            model=target_model,
            input_tokens=det.input_tokens,
            cached_input_tokens=det.cached_input_tokens,
            audio_input_tokens=det.audio_input_tokens,
            output_tokens=det.output_tokens,
            thought_tokens=det.thought_tokens,
            image_output_tokens=det.image_output_tokens,
            media_seconds=audio_sec + video_sec,
            service_tier=used_tier,
            estimated=det.estimated,
            note=f"Structured JSON ({json_schema.get('title', 'schema')}) [{used_tier}]"
            + (" [empty output]" if not text else ""),
        )
        if not text:
            raise RuntimeError("Gemini interaction returned empty output_text.")
        return out_str
