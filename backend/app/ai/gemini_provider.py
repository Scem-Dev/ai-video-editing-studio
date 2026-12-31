"""Google Gemini AIProvider built on the current `google-genai` SDK (Files + Interactions API).

Supports automatic **Free-Tier-First → Paid-Tier Failover**:
- When both a Free Tier key and a Paid Tier key are configured in `.env` (`GEMINI_FREE_API_KEY` +
  `GEMINI_API_KEY`, or `GEMINI_API_KEY` + `GEMINI_PAID_API_KEY`), every call tries the Free Tier key
  first (`$0` recorded cost) whenever that model is not in quota cooldown.
- As soon as a model hits a Free Tier quota/rate limit (`429` / `limit: 0` / daily cap), the provider
  records a per-model cooldown (parsing Google's `Please retry in XmYs` hint) and seamlessly fails over
  to the Paid Tier key (Flex `-50%` first → Standard fallback), transparently re-uploading any local
  media handle if needed so jobs never abort.
"""

from __future__ import annotations

import base64
import logging
import random
import re
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path
from typing import Any, TypeVar

from app.ai.base import AIProvider, UploadedMediaHandle
from app.config import get_settings
from app.core.api_key_manager import api_health_tracker
from app.core.cost_tracker import (
    assert_within_spend_cap,
    extract_sdk_usage_detailed,
    get_billing_settings,
    record_api_usage,
)
from app.core.ffmpeg_utils import probe_media
from app.core.queue import check_not_cancelled

logger = logging.getLogger(__name__)
_T = TypeVar("_T")

# Model-aware timeouts: heavy Gemini 4 reasoning models over 40+ clips can legitimately take 3-7 minutes,
# while Flash calls normally finish in 15-60s. Keeping Flex shorter lets stalled Flex calls fall back to Standard.
_FLEX_FLASH_TIMEOUT_SEC = 150.0
_STANDARD_FLASH_TIMEOUT_SEC = 240.0
_FLEX_REASONING_TIMEOUT_SEC = 240.0
_STANDARD_REASONING_TIMEOUT_SEC = 480.0

_PREFER_STANDARD_TIER: ContextVar[bool] = ContextVar("gemini_prefer_standard_tier", default=False)

# Per-model Free-Tier cooldown map: model_name -> monotonic deadline when Free Tier may be retried
_FREE_COOLDOWN_LOCK = threading.Lock()
_FREE_COOLDOWN_UNTIL: dict[str, float] = {}
_RETRY_HINT_RE = re.compile(r"retry\s+in\s+(?:(\d+)h)?(?:(\d+)m)?(?:(\d+(?:\.\d+)?)s)?", re.IGNORECASE)


def _timeout_for_model(model: str, *, tier: str) -> float:
    m = (model or "").lower()
    is_heavy = any(tok in m for tok in ("hydrogen", "neon", "argon", "carbon", "-pro"))
    if tier == "flex":
        return _FLEX_REASONING_TIMEOUT_SEC if is_heavy else _FLEX_FLASH_TIMEOUT_SEC
    return _STANDARD_REASONING_TIMEOUT_SEC if is_heavy else _STANDARD_FLASH_TIMEOUT_SEC


def _parse_free_tier_cooldown_sec(err_msg: str) -> float:
    low = (err_msg or "").lower()
    if "limit: 0" in low or "limit:0" in low:
        return 6.0 * 3600.0  # Permanently 0 quota on Free Tier -> skip Free for 6 hours
    m = _RETRY_HINT_RE.search(low)
    if m and any(m.groups()):
        hrs = float(m.group(1) or 0)
        mins = float(m.group(2) or 0)
        secs = float(m.group(3) or 0)
        total = hrs * 3600.0 + mins * 60.0 + secs
        if total >= 5.0:
            return min(24.0 * 3600.0, total + 15.0)
    if "per day" in low or "rpd" in low or "daily" in low:
        return 30.0 * 60.0
    return 65.0  # Per-minute RPM/TPM cap -> retry Free after ~1 minute


def is_free_tier_available_for_model(model: str) -> bool:
    key = (model or "").strip().lower()
    now = time.monotonic()
    with _FREE_COOLDOWN_LOCK:
        deadline = _FREE_COOLDOWN_UNTIL.get(key, 0.0)
        if deadline > now:
            return False
        if key in _FREE_COOLDOWN_UNTIL:
            _FREE_COOLDOWN_UNTIL.pop(key, None)
        return True


def mark_free_tier_cooldown(model: str, exc: Exception | str) -> float:
    key = (model or "").strip().lower()
    cooldown = _parse_free_tier_cooldown_sec(str(exc))
    with _FREE_COOLDOWN_LOCK:
        _FREE_COOLDOWN_UNTIL[key] = time.monotonic() + cooldown
    return cooldown


def clear_free_tier_cooldowns() -> None:
    with _FREE_COOLDOWN_LOCK:
        _FREE_COOLDOWN_UNTIL.clear()


def get_free_tier_cooldown_snapshot() -> dict[str, int]:
    now = time.monotonic()
    out: dict[str, int] = {}
    with _FREE_COOLDOWN_LOCK:
        for mdl, deadline in list(_FREE_COOLDOWN_UNTIL.items()):
            rem = int(round(deadline - now))
            if rem > 0:
                out[mdl] = rem
            else:
                _FREE_COOLDOWN_UNTIL.pop(mdl, None)
    return out


def _is_quota_or_rate_err(exc: Exception) -> bool:
    low = str(exc).lower()
    return any(
        tok in low
        for tok in (
            "429",
            "too_many_requests",
            "rate limit",
            "quota",
            "resource_exhausted",
            "free tier",
            "limit: 0",
            "limit:0",
        )
    )


def _is_not_found_err(exc: Exception) -> bool:
    low = str(exc).lower()
    return "404" in low or "not_found" in low or "no longer available" in low


def _is_zero_quota_err(exc: Exception) -> bool:
    low = str(exc).lower()
    return ("limit: 0" in low) or ("limit:0" in low)


def _is_transient_transport_err(exc: Exception) -> bool:
    """Detect dropped HTTP/2 keep-alive sockets & transient mid-request server disconnects."""
    cls_name = type(exc).__name__.lower()
    low = str(exc).lower()
    if any(tok in cls_name for tok in ("remoteprotocolerror", "readerror", "connecterror", "protocolerror", "connectionreset")):
        return True
    return any(
        tok in low
        for tok in (
            "server disconnected",
            "without sending a response",
            "remoteprotocolerror",
            "connection reset",
            "connection aborted",
            "broken pipe",
            "unexpected eof",
            "incomplete chunked read",
            "peer closed connection",
            "stream reset",
        )
    )


def _make_genai_client(api_key: str) -> Any:
    from google import genai
    from google.genai import types

    # Disable SDK-internal `max_retries=4` so a single timeout is NEVER silently multiplied 5x!
    return genai.Client(
        api_key=api_key,
        http_options=types.HttpOptions(retry_options=types.HttpRetryOptions(attempts=1)),
    )


def run_genai_with_free_then_paid(
    model_name: str,
    fn: Callable[[Any, str], _T],
) -> tuple[_T, str]:
    """Run a direct `google-genai` SDK callback `fn(client, key_tier)` trying Free Tier first, then Paid Tier.

    Returns `(result, used_key_tier)` where `used_key_tier` is `"free"` or `"paid"`.
    """
    settings = get_settings()
    free_key, paid_key = settings.resolved_gemini_keys
    if not free_key and not paid_key:
        api_health_tracker.record_missing_key()
        raise ValueError("GEMINI_API_KEY is not configured. Open API Keys in the app to save your key.")

    def _invoke_with_transport_retry(api_key: str, tier_label: str) -> _T:
        last_exc: Exception | None = None
        for attempt in range(3):
            check_not_cancelled()
            client = _make_genai_client(api_key)
            try:
                return fn(client, tier_label)
            except Exception as exc:  # noqa: BLE001
                last_exc = exc
                if _is_transient_transport_err(exc) and attempt + 1 < 3:
                    logger.warning(
                        "Gemini %s connection dropped for '%s' (attempt %d/3): %s — retrying on fresh client.",
                        tier_label,
                        model_name,
                        attempt + 1,
                        exc,
                    )
                    time.sleep(2.0 * (attempt + 1))
                    continue
                raise
        assert last_exc is not None
        raise last_exc

    if free_key and is_free_tier_available_for_model(model_name):
        try:
            res = _invoke_with_transport_retry(free_key, "free")
            api_health_tracker.record_api_success(key_slot="gemini_api_key")
            return res, "free"
        except Exception as exc:  # noqa: BLE001
            if _is_quota_or_rate_err(exc) and paid_key:
                cd = mark_free_tier_cooldown(model_name, exc)
                logger.info(
                    "Free Tier quota reached for '%s' (cooldown %ds) — switching seamlessly to Paid API key.",
                    model_name,
                    int(cd),
                )
            elif not paid_key:
                api_health_tracker.record_api_failure(exc, key_slot="gemini_api_key", model=model_name)
                raise

    if paid_key:
        try:
            res = _invoke_with_transport_retry(paid_key, "paid")
            api_health_tracker.record_api_success(key_slot="gemini_paid_api_key")
            return res, "paid"
        except Exception as exc:  # noqa: BLE001
            api_health_tracker.record_api_failure(exc, key_slot="gemini_paid_api_key", model=model_name)
            raise

    # Only free_key exists (cooled down, retry anyway so caller receives live status/error)
    try:
        res = _invoke_with_transport_retry(free_key or "", "free")
        api_health_tracker.record_api_success(key_slot="gemini_api_key")
        return res, "free"
    except Exception as exc:  # noqa: BLE001
        api_health_tracker.record_api_failure(exc, key_slot="gemini_api_key", model=model_name)
        raise


@contextmanager
def fast_standard_tier_context() -> Iterator[None]:
    """Bypass slow Flex queue waits for tiny latency-critical calls (e.g., 1-image Pre-Render QA)."""
    tok = _PREFER_STANDARD_TIER.set(True)
    try:
        yield
    finally:
        _PREFER_STANDARD_TIER.reset(tok)


class GeminiAIProvider(AIProvider):
    def __init__(
        self,
        api_key: str | None = None,
        default_model: str | None = None,
        *,
        free_api_key: str | None = None,
        paid_api_key: str | None = None,
    ) -> None:
        settings = get_settings()
        if api_key is not None or free_api_key is not None or paid_api_key is not None:
            self.free_api_key: str | None = free_api_key or None
            self.paid_api_key: str | None = paid_api_key or api_key or None
        else:
            self.free_api_key, self.paid_api_key = settings.resolved_gemini_keys

        self.api_key = self.paid_api_key or self.free_api_key or ""
        if not self.api_key or self.api_key == "your_gemini_api_key_here":
            api_health_tracker.record_missing_key()
            raise ValueError("GEMINI_API_KEY is not configured. Open API Keys in the app to save your key.")
        self.default_model = default_model or settings.gemini_model_script_director

        self._free_client: Any = _make_genai_client(self.free_api_key) if self.free_api_key else None
        self._paid_client: Any = _make_genai_client(self.paid_api_key) if self.paid_api_key else None
        # Backwards-compatible attribute for tests/callers inspecting `provider._client`
        self._client: Any = self._paid_client or self._free_client

    def _reset_client(self, tier: str) -> Any:
        """Rebuild a fresh `genai.Client` (new httpx pool) after a dropped keep-alive/HTTP2 socket."""
        if tier == "free" and self.free_api_key:
            self._free_client = _make_genai_client(self.free_api_key)
            if self._paid_client is None:
                self._client = self._free_client
            return self._free_client
        if self.paid_api_key:
            self._paid_client = _make_genai_client(self.paid_api_key)
            self._client = self._paid_client
            return self._paid_client
        if self.api_key:
            self._client = _make_genai_client(self.api_key)
            return self._client
        return self._client

    def _upload_to_client(
        self,
        client: Any,
        file_path: Path,
        mime_type: str,
        *,
        owner_tier: str,
    ) -> UploadedMediaHandle:
        from app.core.queue import JobCancelledError

        dur_sec = 0.0
        try:
            dur_sec = float(probe_media(file_path).duration_sec or 0.0)
        except Exception:  # noqa: BLE001
            dur_sec = 0.0

        active_client = client
        uploaded: Any = None
        last_err: Exception | None = None
        for attempt in range(3):
            check_not_cancelled()
            try:
                uploaded = active_client.files.upload(file=str(file_path))
                last_err = None
                break
            except Exception as exc:  # noqa: BLE001
                if isinstance(exc, JobCancelledError):
                    raise
                last_err = exc
                if not _is_transient_transport_err(exc) and "503" not in str(exc) and "timed out" not in str(exc).lower():
                    raise
                logger.warning(
                    "Gemini file upload interrupted for %s (attempt %d/3): %s — rebuilding HTTP client and retrying.",
                    file_path.name,
                    attempt + 1,
                    exc,
                )
                active_client = self._reset_client(owner_tier) or active_client
                time.sleep(2.0 * (attempt + 1))

        if uploaded is None and last_err is not None:
            raise last_err

        name = getattr(uploaded, "name", None)
        if name:
            for _ in range(60):
                check_not_cancelled()
                try:
                    meta = active_client.files.get(name=name)
                except Exception as poll_exc:  # noqa: BLE001
                    if isinstance(poll_exc, JobCancelledError):
                        raise
                    if _is_transient_transport_err(poll_exc):
                        active_client = self._reset_client(owner_tier) or active_client
                        time.sleep(1.5)
                        continue
                    raise
                state = getattr(meta, "state", None)
                state_str = str(state).upper() if state is not None else "ACTIVE"
                if "ACTIVE" in state_str or "SUCCEEDED" in state_str:
                    uploaded = meta
                    break
                if "FAILED" in state_str:
                    raise RuntimeError(f"Gemini file processing failed for {file_path.name}")
                for _ in range(4):
                    check_not_cancelled()
                    time.sleep(0.5)

        return UploadedMediaHandle(
            uri=uploaded.uri,
            mime_type=getattr(uploaded, "mime_type", None) or mime_type,
            provider_name="gemini",
            remote_id=getattr(uploaded, "name", None),
            duration_sec=dur_sec,
            local_path=str(file_path),
            owner_key_tier=owner_tier,
        )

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
                local_path=str(file_path),
                owner_key_tier="inline",
            )

        # Prefer Free Tier client for upload when configured and not cooled down; otherwise Paid client
        free_client = getattr(self, "_free_client", None)
        paid_client = getattr(self, "_paid_client", None)
        if free_client is not None and is_free_tier_available_for_model(self.default_model):
            try:
                return self._upload_to_client(free_client, file_path, mime_type, owner_tier="free")
            except Exception as exc:  # noqa: BLE001
                if paid_client is None or not _is_quota_or_rate_err(exc):
                    raise
        target_client = paid_client or self._client
        target_tier = "paid" if paid_client is not None else "free"
        return self._upload_to_client(target_client, file_path, mime_type, owner_tier=target_tier)

    def cleanup_media(self, handle: UploadedMediaHandle) -> None:
        if handle.remote_id:
            free_client = getattr(self, "_free_client", None)
            paid_client = getattr(self, "_paid_client", None)
            client = free_client if handle.owner_key_tier == "free" else (paid_client or self._client)
            if client is not None:
                try:
                    client.files.delete(name=handle.remote_id)
                except Exception:  # noqa: BLE001
                    pass

    def _build_input_items(
        self,
        *,
        user_prompt: str,
        media: list[UploadedMediaHandle] | None,
        client: Any,
        target_key_tier: str,
    ) -> tuple[list[dict[str, Any]], list[UploadedMediaHandle]]:
        """Build `interactions.create` input payload, re-uploading any remote media belonging to the other key tier."""
        input_items: list[dict[str, Any]] = []
        temp_reuploads: list[UploadedMediaHandle] = []

        for item in media or []:
            if item.inline_b64:
                m_type = "image" if item.mime_type.startswith("image/") else "document"
                input_items.append({"type": m_type, "data": item.inline_b64, "mime_type": item.mime_type})
                continue

            eff_item = item
            if (
                item.owner_key_tier in ("free", "paid")
                and item.owner_key_tier != target_key_tier
                and item.local_path
                and Path(item.local_path).is_file()
            ):
                eff_item = self._upload_to_client(
                    client,
                    Path(item.local_path),
                    item.mime_type,
                    owner_tier=target_key_tier,
                )
                temp_reuploads.append(eff_item)

            media_type = (
                "video"
                if eff_item.mime_type.startswith("video/")
                else (
                    "audio"
                    if eff_item.mime_type.startswith("audio/")
                    else ("image" if eff_item.mime_type.startswith("image/") else "document")
                )
            )
            input_items.append({"type": media_type, "uri": eff_item.uri, "mime_type": eff_item.mime_type})

        input_items.append({"type": "text", "text": user_prompt})
        return input_items, temp_reuploads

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
        billing_cfg = get_billing_settings()
        use_flex = (billing_cfg.service_tier == "flex") and (not _PREFER_STANDARD_TIER.get())
        thinking_lvl = billing_cfg.thinking_level or "low"

        def _is_capacity_spike(exc: Exception) -> bool:
            low = str(exc).lower()
            return any(
                tok in low
                for tok in (
                    "503",
                    "429",
                    "service_unavailable",
                    "unavailable",
                    "high demand",
                    "overloaded",
                    "resource_exhausted",
                    "rate limit",
                    "try again later",
                )
            )

        def _sleep_cancellable(seconds: float) -> None:
            end_t = time.monotonic() + max(0.0, seconds)
            while time.monotonic() < end_t:
                check_not_cancelled()
                time.sleep(min(0.5, max(0.0, end_t - time.monotonic())))

        def _invoke_once(client: Any, items: list[dict[str, Any]], *, tier: str, include_thinking: bool) -> Any:
            check_not_cancelled()
            kwargs: dict[str, Any] = {
                "model": target_model,
                "system_instruction": system_prompt,
                "input": items,
                "response_format": {
                    "type": "text",
                    "mime_type": "application/json",
                    "schema": json_schema,
                },
                "timeout": _timeout_for_model(target_model, tier=tier),
            }
            if tier == "flex":
                kwargs["service_tier"] = "flex"
            if include_thinking and thinking_lvl in ("low", "medium", "high"):
                kwargs["generation_config"] = {"thinking_level": thinking_lvl}
            return client.interactions.create(**kwargs)

        def _record_and_return(interaction: Any, *, used_tier: str, is_free_key: bool) -> str:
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
            tier_label = "free_tier" if is_free_key else used_tier
            record_api_usage(
                model=target_model,
                input_tokens=det.input_tokens,
                cached_input_tokens=det.cached_input_tokens,
                audio_input_tokens=det.audio_input_tokens,
                output_tokens=det.output_tokens,
                thought_tokens=det.thought_tokens,
                image_output_tokens=det.image_output_tokens,
                media_seconds=audio_sec + video_sec,
                explicit_usd=0.0 if is_free_key else None,
                service_tier=used_tier,
                estimated=det.estimated,
                note=f"Structured JSON ({json_schema.get('title', 'schema')}) [{tier_label}]"
                + (" [empty output]" if not text else ""),
            )
            api_health_tracker.record_api_success(
                key_slot="gemini_api_key" if is_free_key else "gemini_paid_api_key"
            )
            return out_str

        # --- STEP A: Always try Free Tier API key FIRST when configured & not in quota cooldown ($0!) ---
        free_client = getattr(self, "_free_client", None)
        paid_client_attr = getattr(self, "_paid_client", None)
        if free_client is not None and is_free_tier_available_for_model(target_model):
            free_items, free_temp = self._build_input_items(
                user_prompt=user_prompt,
                media=media,
                client=free_client,
                target_key_tier="free",
            )
            try:
                free_interaction: Any = None
                for f_attempt in range(3):
                    check_not_cancelled()
                    try:
                        free_interaction = _invoke_once(
                            free_client, free_items, tier="standard", include_thinking=True
                        )
                        break
                    except Exception as exc:  # noqa: BLE001
                        err_s = str(exc).lower()
                        if "thinking" in err_s or "generation_config" in err_s:
                            free_interaction = _invoke_once(
                                free_client, free_items, tier="standard", include_thinking=False
                            )
                            break
                        if _is_transient_transport_err(exc) and f_attempt + 1 < 3:
                            logger.warning(
                                "Gemini Free Tier connection dropped (model=%s, attempt=%d/3): %s — opening fresh HTTP client.",
                                target_model,
                                f_attempt + 1,
                                exc,
                            )
                            free_client = self._reset_client("free") or free_client
                            _sleep_cancellable(2.5 * (f_attempt + 1))
                            continue
                        raise
                return _record_and_return(free_interaction, used_tier="standard", is_free_key=True)
            except Exception as free_exc:  # noqa: BLE001
                from app.core.queue import JobCancelledError

                if isinstance(free_exc, JobCancelledError):
                    raise
                if _is_quota_or_rate_err(free_exc):
                    cd = mark_free_tier_cooldown(target_model, free_exc)
                    if paid_client_attr is not None:
                        logger.info(
                            "Free Tier quota reached for model=%s (cooldown %ds) — seamlessly switching to Paid API key.",
                            target_model,
                            int(cd),
                        )
                    else:
                        api_health_tracker.record_api_failure(
                            free_exc, key_slot="gemini_api_key", model=target_model
                        )
                        raise RuntimeError(
                            f"Free Tier quota reached for '{target_model}' and no Paid fallback key is configured. "
                            f"Open API Keys in the app to add a Paid fallback key for automatic Free -> Paid failover. Details: {free_exc}"
                        ) from free_exc
                elif paid_client_attr is None:
                    api_health_tracker.record_api_failure(
                        free_exc, key_slot="gemini_api_key", model=target_model
                    )
                    raise
                else:
                    logger.warning(
                        "Free Tier call failed for model=%s (%s) — falling back to Paid API key.",
                        target_model,
                        free_exc,
                    )
            finally:
                for tmp_h in free_temp:
                    self.cleanup_media(tmp_h)

        # --- STEP B: Paid Tier (or single primary key) with Flex (-50%) first -> Standard fallback ---
        paid_client = paid_client_attr or self._client
        assert_within_spend_cap()
        paid_items, paid_temp = self._build_input_items(
            user_prompt=user_prompt,
            media=media,
            client=paid_client,
            target_key_tier="paid",
        )
        try:
            def _call_tier(tier: str, *, max_attempts: int) -> tuple[Any | None, Exception | None]:
                nonlocal paid_client
                from app.core.queue import JobCancelledError

                tier_err: Exception | None = None
                for attempt in range(max_attempts):
                    check_not_cancelled()
                    try:
                        return _invoke_once(paid_client, paid_items, tier=tier, include_thinking=True), None
                    except Exception as exc:  # noqa: BLE001
                        if isinstance(exc, JobCancelledError):
                            raise
                        err_s = str(exc).lower()
                        if "thinking" in err_s or "generation_config" in err_s:
                            try:
                                return _invoke_once(paid_client, paid_items, tier=tier, include_thinking=False), None
                            except Exception as exc2:  # noqa: BLE001
                                if isinstance(exc2, JobCancelledError):
                                    raise
                                tier_err = exc2
                        else:
                            tier_err = exc

                        logger.warning(
                            "Gemini %s call failed (model=%s, attempt=%d/%d): %s",
                            tier,
                            target_model,
                            attempt + 1,
                            max_attempts,
                            tier_err,
                        )
                        if _is_transient_transport_err(tier_err):
                            # Rebuild fresh HTTP client so a dead keep-alive/HTTP2 socket is never reused
                            paid_client = self._reset_client("paid") or paid_client
                        if _is_not_found_err(tier_err) or _is_zero_quota_err(tier_err):
                            break
                        if "free tier" in str(tier_err).lower() and ("per day" in str(tier_err).lower() or "rpd" in str(tier_err).lower()):
                            # Daily Free Tier cap exhausted on single key — retrying in 5s won't help
                            break
                        if tier == "flex" and (
                            "timed out" in str(tier_err).lower() or isinstance(tier_err, TimeoutError)
                        ):
                            # Flex timed out -> immediately fall back to Standard instead of stalling twice
                            break
                        if attempt + 1 < max_attempts:
                            wait_s = (
                                (5.0 * (2**attempt) + random.uniform(0.5, 2.0))
                                if _is_capacity_spike(tier_err)
                                else (2.5 * (attempt + 1) if _is_transient_transport_err(tier_err) else 3.0)
                            )
                            _sleep_cancellable(wait_s)
                return None, tier_err

            used_tier = "flex" if use_flex else "standard"
            interaction: Any = None
            if use_flex:
                interaction, flex_err = _call_tier("flex", max_attempts=2)
                if interaction is not None:
                    used_tier = "flex"
                elif flex_err is not None and (_is_not_found_err(flex_err) or _is_zero_quota_err(flex_err)):
                    if _is_zero_quota_err(flex_err) and target_model != "gemini-3.8-flash":
                        logger.warning(
                            "Model '%s' has zero quota (limit: 0) on this API tier — falling back to 'gemini-3.8-flash'.",
                            target_model,
                        )
                        return self._complete_json(
                            system_prompt=system_prompt,
                            user_prompt=user_prompt,
                            json_schema=json_schema,
                            model="gemini-3.8-flash",
                            media=media,
                        )
                    api_health_tracker.record_api_failure(
                        flex_err, key_slot="gemini_paid_api_key", model=target_model
                    )
                    raise flex_err
                else:
                    logger.info(
                        "Falling back to Standard tier after Flex failed for model=%s: %s",
                        target_model,
                        flex_err,
                    )
                    interaction, std_err = _call_tier("standard", max_attempts=3)
                    if interaction is not None:
                        used_tier = "standard"
                    elif std_err is not None:
                        api_health_tracker.record_api_failure(
                            std_err, key_slot="gemini_paid_api_key", model=target_model
                        )
                        raise std_err from flex_err
                    elif flex_err is not None:
                        api_health_tracker.record_api_failure(
                            flex_err, key_slot="gemini_paid_api_key", model=target_model
                        )
                        raise flex_err
            else:
                interaction, std_err = _call_tier("standard", max_attempts=3)
                used_tier = "standard"
                if interaction is None and std_err is not None:
                    if _is_zero_quota_err(std_err) and target_model != "gemini-3.8-flash":
                        logger.warning(
                            "Model '%s' has zero quota (limit: 0) on this API tier — falling back to 'gemini-3.8-flash'.",
                            target_model,
                        )
                        return self._complete_json(
                            system_prompt=system_prompt,
                            user_prompt=user_prompt,
                            json_schema=json_schema,
                            model="gemini-3.8-flash",
                            media=media,
                        )
                    api_health_tracker.record_api_failure(
                        std_err, key_slot="gemini_paid_api_key", model=target_model
                    )
                    raise std_err

            return _record_and_return(interaction, used_tier=used_tier, is_free_key=False)
        finally:
            for tmp_h in paid_temp:
                self.cleanup_media(tmp_h)
