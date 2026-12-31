"""Persistent local Gemini API token & cost ledger (`storage/api_usage.jsonl`) for Google AI Studio."""

from __future__ import annotations

import asyncio
import contextvars
import json
import shutil
import threading
from collections.abc import AsyncIterator, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from app.config import get_settings

USD_TO_INR = 87.0
DEFAULT_GST_PCT = 18.0
CURRENT_PRICING_VERSION = 3

_LEDGER_LOCK = threading.Lock()
_USAGE_SUB_LOCK = threading.Lock()
_USAGE_SUBSCRIBERS: set[tuple[asyncio.AbstractEventLoop, asyncio.Queue[dict[str, Any]]]] = set()
_COST_CTX: contextvars.ContextVar[tuple[str | None, str]] = contextvars.ContextVar(
    "studio_api_cost_ctx",
    default=(None, "general"),
)


@dataclass(frozen=True)
class ModelRateSpec:
    needle: str
    in_per_1m: float
    out_per_1m: float
    cached_in_per_1m: float = 0.0
    audio_in_per_1m: float | None = None
    image_out_per_1m: float | None = None


# Official Google Gemini Developer API / AI Studio Standard Paid Tier rates (USD per 1M tokens)
# Verified against upstream `gemini-api-guides/pricing.md`:
# - Thinking tokens (`total_thought_tokens` / `thoughts_token_count`) are ALWAYS billed at `out_per_1m`.
# - Image output tokens (1,120 tok @ 1K = $0.0336; 1,680 tok @ 2K = $0.0504) are billed at $30.00 / 1M.
_OFFICIAL_MODEL_RATES: list[ModelRateSpec] = [
    ModelRateSpec("gemini-4-carbon", 5.00, 25.00, cached_in_per_1m=0.25),
    ModelRateSpec("carbon", 5.00, 25.00, cached_in_per_1m=0.25),
    ModelRateSpec("gemini-4-argon", 4.00, 20.00, cached_in_per_1m=0.20),
    ModelRateSpec("argon", 4.00, 20.00, cached_in_per_1m=0.20),
    ModelRateSpec("gemini-4-neon", 3.00, 15.00, cached_in_per_1m=0.15),
    ModelRateSpec("neon", 3.00, 15.00, cached_in_per_1m=0.15),
    ModelRateSpec("gemini-4-hydrogen", 1.50, 7.50, cached_in_per_1m=0.075),
    ModelRateSpec("hydrogen", 1.50, 7.50, cached_in_per_1m=0.075),
    ModelRateSpec("3.1-flash-lite-image", 0.25, 1.50, cached_in_per_1m=0.025, image_out_per_1m=30.00),
    # Official Gemini 3.1 Flash Image (Nano Banana 2): $0.50 in, $3.00 text out, $60/1M image ($0.0672/1K)
    ModelRateSpec("3.1-flash-image", 0.50, 3.00, cached_in_per_1m=0.05, image_out_per_1m=60.00),
    # Official Gemini 3 Pro Image: $2.00 in, $12.00 text/thinking out, $120.00/1M image out ($0.134/1K)
    ModelRateSpec("3-pro-image", 2.00, 12.00, cached_in_per_1m=0.20, image_out_per_1m=120.00),
    # Official Gemini Nano Banana 2.1: $1.50 in, $7.50 text out, $30/1M image ($0.0336/1K — half of 3.1!)
    ModelRateSpec("nano-banana", 1.50, 7.50, cached_in_per_1m=0.075, image_out_per_1m=30.00),
    # Official Gemini Omni 1.2 Flash (Video Gen / Image-to-Video): $1.50 in, $9 text out, $12/1M video (~$0.07/s @720p)
    ModelRateSpec("omni-1.2-flash", 1.50, 9.00, image_out_per_1m=12.00),
    ModelRateSpec("omni-1.1-flash", 1.50, 9.00, image_out_per_1m=12.00),
    ModelRateSpec("2.5-flash-image", 0.30, 2.50, cached_in_per_1m=0.03, image_out_per_1m=30.00),
    ModelRateSpec("3.5-transcribe-live", 3.50, 21.00),
    ModelRateSpec("3.5-transcribe", 2.00, 12.00),
    ModelRateSpec("3.5-flash-lite", 0.30, 2.50, cached_in_per_1m=0.03),
    ModelRateSpec("3.1-flash-lite", 0.25, 1.50, cached_in_per_1m=0.025, audio_in_per_1m=0.50),
    ModelRateSpec("2.5-flash-lite", 0.10, 0.40, cached_in_per_1m=0.01, audio_in_per_1m=0.30),
    ModelRateSpec("2.0-flash-lite", 0.075, 0.30),
    ModelRateSpec("flash-lite", 0.30, 2.50, cached_in_per_1m=0.03),
    # Gemini 3.8 Flash TTS: $0.50/1M text input, $9.00/1M audio output (~25 tok/sec -> ~₹0.07 per 3s clip!)
    ModelRateSpec("3.8-flash-tts", 0.50, 9.00, cached_in_per_1m=0.05),
    # Gemini 3.8 Flash & 3.6 Flash: $0.75 / $3.75 promotional Standard rate through Dec 31, 2026
    ModelRateSpec("3.8-flash", 0.75, 3.75, cached_in_per_1m=0.075),
    ModelRateSpec("3.7-flash", 0.75, 3.75, cached_in_per_1m=0.075),
    ModelRateSpec("3.6-flash", 0.75, 3.75, cached_in_per_1m=0.075),
    ModelRateSpec("flash", 0.75, 3.75, cached_in_per_1m=0.075),
    ModelRateSpec("pro", 2.00, 12.00, cached_in_per_1m=0.20),
]

# 1K image (1,120 image tokens @ $30/1M = $0.0336) + typical prompt & thinking tokens (~$0.0054) = ~$0.039
_DEFAULT_IMAGE_COST_USD = 0.039
_TOKENS_PER_1K_OUTPUT_IMAGE = 1120


@dataclass(frozen=True)
class DetailedSDKUsage:
    input_tokens: int = 0
    cached_input_tokens: int = 0
    audio_input_tokens: int = 0
    output_tokens: int = 0
    thought_tokens: int = 0
    image_output_tokens: int = 0
    estimated: bool = False


class APIUsageEntry(BaseModel):
    timestamp: str
    project_id: str | None = None
    stage: str = "general"
    model: str
    service_tier: str = "standard"
    input_tokens: int = 0
    cached_input_tokens: int = 0
    output_tokens: int = 0
    thought_tokens: int = 0
    media_seconds: float = 0.0
    images_generated: int = 0
    cost_usd: float = 0.0
    cost_inr: float = 0.0
    cost_inr_with_gst: float = 0.0
    cached: bool = False
    saved_usd: float = 0.0
    estimated: bool = False
    pricing_version: int = CURRENT_PRICING_VERSION
    note: str = ""


class StudioBillingSettings(BaseModel):
    service_tier: str = "flex"
    thinking_level: str = "low"
    allow_paid_ai_broll: bool = True
    project_spend_cap_inr: float = 0.0
    monthly_spend_cap_inr: float = 0.0


class StageCostEstimateItem(BaseModel):
    stage: str
    label: str
    model: str
    service_tier: str
    estimated_inr_with_gst: float
    is_free_local: bool = False


class SpendCapExceededError(RuntimeError):
    """Raised before an API call when the configured project or monthly INR spend cap is reached."""


class StageCostBreakdown(BaseModel):
    stage: str
    calls: int = 0
    cached_hits: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    thought_tokens: int = 0
    images_generated: int = 0
    cost_usd: float = 0.0
    cost_inr: float = 0.0
    cost_inr_with_gst: float = 0.0


class ModelCostBreakdown(BaseModel):
    model: str
    calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    thought_tokens: int = 0
    images_generated: int = 0
    cost_usd: float = 0.0
    cost_inr: float = 0.0
    cost_inr_with_gst: float = 0.0


class UsageSummaryOut(BaseModel):
    usd_to_inr_rate: float = USD_TO_INR
    gst_rate_pct: float = DEFAULT_GST_PCT
    active_service_tier: str = "flex"
    allow_paid_ai_broll: bool = False
    project_spend_cap_inr: float = 0.0
    monthly_spend_cap_inr: float = 0.0
    monthly_total_inr_with_gst: float = 0.0
    total_usd: float = 0.0
    total_inr: float = 0.0
    total_inr_with_gst: float = 0.0
    total_thought_tokens: int = 0
    call_count: int = 0
    cached_hits_count: int = 0
    estimated_saved_usd: float = 0.0
    estimated_saved_inr: float = 0.0
    has_historical_estimates: bool = False
    project_id: str | None = None
    project_total_usd: float = 0.0
    project_total_inr: float = 0.0
    project_total_inr_with_gst: float = 0.0
    project_thought_tokens: int = 0
    project_call_count: int = 0
    project_cached_hits_count: int = 0
    by_stage: list[StageCostBreakdown] = Field(default_factory=list)
    by_model: list[ModelCostBreakdown] = Field(default_factory=list)
    recent_calls: list[APIUsageEntry] = Field(default_factory=list)


@contextmanager
def api_cost_context(project_id: str | None, stage: str) -> Iterator[None]:
    """Bind `(project_id, stage)` to the current thread/task so nested AI calls log accurate attribution."""
    token = _COST_CTX.set((project_id, stage))
    try:
        yield
    finally:
        _COST_CTX.reset(token)


def get_current_cost_context() -> tuple[str | None, str]:
    return _COST_CTX.get()


def _effective_rates_currency() -> tuple[float, float]:
    try:
        s = get_settings()
        fx = float(getattr(s, "usd_to_inr_rate", USD_TO_INR) or USD_TO_INR)
        gst = float(getattr(s, "billing_tax_pct", DEFAULT_GST_PCT) or 0.0)
        return fx, max(0.0, gst)
    except Exception:  # noqa: BLE001
        return USD_TO_INR, DEFAULT_GST_PCT


def _spec_for_model(model: str, *, timestamp_iso: str | None = None) -> ModelRateSpec:
    m = model.lower()
    is_2027_plus = False
    if timestamp_iso:
        is_2027_plus = timestamp_iso[:4] >= "2027"
    else:
        is_2027_plus = datetime.now(UTC).year >= 2027

    for spec in _OFFICIAL_MODEL_RATES:
        if spec.needle in m:
            if is_2027_plus and spec.needle in ("3.8-flash", "3.6-flash"):
                return ModelRateSpec(spec.needle, 1.50, 7.50, cached_in_per_1m=0.15)
            return spec
    return ModelRateSpec("default", 1.50, 7.50, cached_in_per_1m=0.075)


def compute_call_cost_usd(
    model: str,
    *,
    input_tokens: int = 0,
    cached_input_tokens: int = 0,
    audio_input_tokens: int = 0,
    output_tokens: int = 0,
    thought_tokens: int = 0,
    image_output_tokens: int = 0,
    images_generated: int = 0,
    service_tier: str = "standard",
    timestamp_iso: str | None = None,
) -> float:
    spec = _spec_for_model(model, timestamp_iso=timestamp_iso)
    # Official Gemini Flex Inference API is priced at exactly 50% of Standard Paid Tier!
    tier_mult = 0.5 if (service_tier or "standard").strip().lower() == "flex" else 1.0

    # Image generation models: use exact image + text/thinking token rates when available, or model-specific 1K fallback
    if spec.image_out_per_1m is not None and images_generated > 0:
        if input_tokens == 0 and output_tokens == 0 and thought_tokens == 0 and image_output_tokens == 0:
            per_img = (_TOKENS_PER_1K_OUTPUT_IMAGE / 1_000_000.0) * spec.image_out_per_1m + 0.0035
            return round(images_generated * per_img, 6)
        eff_img_tok = image_output_tokens if image_output_tokens > 0 else images_generated * _TOKENS_PER_1K_OUTPUT_IMAGE
        in_cost = (max(0, input_tokens) / 1_000_000.0) * spec.in_per_1m
        txt_out_cost = (max(0, output_tokens + thought_tokens) / 1_000_000.0) * spec.out_per_1m
        img_out_cost = (max(0, eff_img_tok) / 1_000_000.0) * spec.image_out_per_1m
        return round(in_cost + txt_out_cost + img_out_cost, 6)

    total_in = max(0, input_tokens)
    cached_in = min(total_in, max(0, cached_input_tokens))
    uncached_in = max(0, total_in - cached_in)

    audio_in = min(uncached_in, max(0, audio_input_tokens))
    standard_in = max(0, uncached_in - audio_in)
    audio_rate = spec.audio_in_per_1m if spec.audio_in_per_1m is not None else spec.in_per_1m

    usd = (
        (standard_in / 1_000_000.0) * spec.in_per_1m
        + (audio_in / 1_000_000.0) * audio_rate
        + (cached_in / 1_000_000.0) * spec.cached_in_per_1m
        + (max(0, output_tokens + thought_tokens) / 1_000_000.0) * spec.out_per_1m
    ) * tier_mult
    if images_generated > 0:
        usd += images_generated * _DEFAULT_IMAGE_COST_USD
    return round(usd, 6)


def _get_int_field(obj: Any, *names: str) -> int | None:
    for name in names:
        val = obj.get(name) if isinstance(obj, dict) else getattr(obj, name, None)
        if val is not None:
            try:
                return int(val)
            except (TypeError, ValueError):
                continue
    return None


def _sum_modality_tokens(items: Any, target_modality: str) -> int:
    if not items or not isinstance(items, list):
        return 0
    total = 0
    needle = target_modality.lower()
    for it in items:
        mod = it.get("modality") if isinstance(it, dict) else getattr(it, "modality", None)
        tok = it.get("tokens") if isinstance(it, dict) else getattr(it, "tokens", None)
        if tok is None:
            tok = it.get("token_count") if isinstance(it, dict) else getattr(it, "token_count", None)
        if mod is not None and needle in str(mod).lower() and tok is not None:
            try:
                total += int(tok)
            except (TypeError, ValueError):
                pass
    return total


def extract_sdk_usage_detailed(
    sdk_obj: Any,
    *,
    model: str = "",
    prompt_chars: int = 0,
    output_chars: int = 0,
    audio_seconds: float = 0.0,
    video_seconds: float = 0.0,
    image_count: int = 0,
) -> DetailedSDKUsage:
    """Extract exact input, cached, audio, output, image, and THINKING tokens from `google-genai` responses."""
    usage = getattr(sdk_obj, "usage", None) or getattr(sdk_obj, "usage_metadata", None)
    if usage is not None:
        # Supports BOTH Interactions API (`total_input_tokens`, `total_output_tokens`, `total_thought_tokens`)
        # AND GenerateContent API (`prompt_token_count`, `candidates_token_count`, `thoughts_token_count`).
        raw_in = _get_int_field(usage, "total_input_tokens", "input_tokens", "prompt_token_count")
        tool_in = _get_int_field(usage, "total_tool_use_tokens", "tool_use_prompt_token_count") or 0
        cached_in = _get_int_field(usage, "total_cached_tokens", "cached_content_token_count") or 0
        raw_out = _get_int_field(usage, "total_output_tokens", "output_tokens", "candidates_token_count")
        thought_tok = _get_int_field(usage, "total_thought_tokens", "thoughts_token_count", "reasoning_tokens") or 0
        total_all = _get_int_field(usage, "total_tokens", "total_token_count")

        in_mods = (
            usage.get("input_tokens_by_modality")
            if isinstance(usage, dict)
            else getattr(usage, "input_tokens_by_modality", None)
        ) or (
            usage.get("prompt_tokens_details")
            if isinstance(usage, dict)
            else getattr(usage, "prompt_tokens_details", None)
        )
        out_mods = (
            usage.get("output_tokens_by_modality")
            if isinstance(usage, dict)
            else getattr(usage, "output_tokens_by_modality", None)
        ) or (
            usage.get("candidates_tokens_details")
            if isinstance(usage, dict)
            else getattr(usage, "candidates_tokens_details", None)
        )

        audio_in = _sum_modality_tokens(in_mods, "audio")
        img_out = _sum_modality_tokens(out_mods, "image")

        if raw_in is not None or raw_out is not None or total_all is not None:
            eff_in = max(0, (raw_in or 0) + tool_in)
            eff_out = max(0, (raw_out or 0) - img_out)
            # If `total_tokens` exceeds `eff_in + eff_out + img_out + thought_tok`, capture hidden reasoning tokens!
            if total_all is not None and thought_tok == 0:
                unaccounted = total_all - (eff_in + eff_out + img_out)
                if unaccounted > 0:
                    thought_tok = unaccounted
            return DetailedSDKUsage(
                input_tokens=eff_in,
                cached_input_tokens=min(eff_in, max(0, cached_in)),
                audio_input_tokens=min(eff_in, max(0, audio_in)),
                output_tokens=eff_out,
                thought_tokens=max(0, thought_tok),
                image_output_tokens=max(0, img_out),
                estimated=False,
            )

    # Fallback estimator (only when running offline / mock without SDK usage metadata)
    est_in = (
        max(1, prompt_chars // 4)
        + int(round(audio_seconds * 32.0))
        + int(round(video_seconds * 258.0))
        + int(image_count * 258)
    )
    est_out = max(1, output_chars // 4) if output_chars > 0 else 0
    m_low = model.lower()
    est_thought = 0
    if est_out > 0 and any(k in m_low for k in ("neon", "hydrogen", "argon", "carbon")):
        est_thought = int(round(est_out * 1.4))
    elif est_out > 0 and "flash" in m_low and "image" not in m_low:
        est_thought = int(round(est_out * 0.5))

    return DetailedSDKUsage(
        input_tokens=est_in,
        audio_input_tokens=int(round(audio_seconds * 32.0)),
        output_tokens=est_out,
        thought_tokens=est_thought,
        estimated=True,
    )


def extract_sdk_usage(
    sdk_obj: Any,
    *,
    prompt_chars: int = 0,
    output_chars: int = 0,
    audio_seconds: float = 0.0,
    video_seconds: float = 0.0,
) -> tuple[int, int, bool]:
    """Backwards-compatible tuple `(input_tokens, output_plus_thought_tokens, was_estimated)`."""
    det = extract_sdk_usage_detailed(
        sdk_obj,
        prompt_chars=prompt_chars,
        output_chars=output_chars,
        audio_seconds=audio_seconds,
        video_seconds=video_seconds,
    )
    return det.input_tokens, det.output_tokens + det.thought_tokens, det.estimated


def _ledger_file(storage_root: Path | None = None) -> Path:
    root = (storage_root or get_settings().storage_path).resolve()
    root.mkdir(parents=True, exist_ok=True)
    return root / "api_usage.jsonl"


def _reconcile_legacy_entries_locked(ledger: Path, raw_lines: list[str]) -> list[APIUsageEntry]:
    """Upgrade v1 ledger lines (which missed `Interaction.usage`, thinking tokens, & Gemini 4/3.5 rates) once."""
    fx, gst_pct = _effective_rates_currency()
    gst_mult = 1.0 + (gst_pct / 100.0)
    entries: list[APIUsageEntry] = []
    needs_rewrite = False

    for raw in raw_lines:
        raw_s = raw.strip()
        if not raw_s:
            continue
        try:
            data = json.loads(raw_s)
            entry = APIUsageEntry.model_validate(data)
        except Exception:  # noqa: BLE001
            continue

        prev_ver = int(data.get("pricing_version", 1))
        if prev_ver < CURRENT_PRICING_VERSION:
            needs_rewrite = True
            if entry.cached:
                entry = entry.model_copy(
                    update={
                        "pricing_version": CURRENT_PRICING_VERSION,
                        "cost_inr_with_gst": 0.0,
                    }
                )
            else:
                in_tok = entry.input_tokens
                out_tok = entry.output_tokens
                thought_tok = entry.thought_tokens
                m_low = entry.model.lower()

                # Legacy v1 `interactions.create` calls fell through to `estimated=True` because
                # `extract_sdk_usage` checked `input_tokens` instead of `total_input_tokens`/`total_thought_tokens`.
                if entry.estimated and thought_tok == 0 and not entry.note.startswith("Historical"):
                    if entry.stage == "clip_intelligence" and in_tok < 1200:
                        in_tok += 6 * 258
                    if any(k in m_low for k in ("neon", "hydrogen", "argon", "carbon")):
                        thought_tok = int(round(out_tok * 1.45))
                    elif "flash" in m_low and "image" not in m_low:
                        thought_tok = int(round(out_tok * 0.55))

                usd = compute_call_cost_usd(
                    entry.model,
                    input_tokens=in_tok,
                    cached_input_tokens=entry.cached_input_tokens,
                    output_tokens=out_tok,
                    thought_tokens=thought_tok,
                    images_generated=entry.images_generated,
                    service_tier=entry.service_tier or "standard",
                    timestamp_iso=entry.timestamp,
                )
                inr = round(usd * fx, 4)
                entry = entry.model_copy(
                    update={
                        "input_tokens": in_tok,
                        "thought_tokens": thought_tok,
                        "cost_usd": usd,
                        "cost_inr": inr,
                        "cost_inr_with_gst": round(inr * gst_mult, 4),
                        "pricing_version": CURRENT_PRICING_VERSION,
                    }
                )
        elif entry.cost_inr_with_gst == 0.0 and entry.cost_inr > 0.0:
            entry = entry.model_copy(update={"cost_inr_with_gst": round(entry.cost_inr * gst_mult, 4)})

        entries.append(entry)

    if needs_rewrite and ledger.is_file():
        bak = ledger.with_suffix(".v1.bak.jsonl")
        if not bak.exists():
            try:
                shutil.copy2(ledger, bak)
            except OSError:
                pass
        with ledger.open("w", encoding="utf-8") as fh:
            for e in entries:
                fh.write(e.model_dump_json() + "\n")

    return entries


def _notify_usage_subscribers(entry: APIUsageEntry) -> None:
    """Broadcast a newly recorded AI cost entry immediately to all live SSE UI subscribers (thread-safe)."""
    with _USAGE_SUB_LOCK:
        subs = list(_USAGE_SUBSCRIBERS)
    if not subs:
        return
    payload = entry.model_dump(mode="json")

    def _enqueue(q: asyncio.Queue[dict[str, Any]], item: dict[str, Any]) -> None:
        try:
            if q.full():
                try:
                    q.get_nowait()
                except asyncio.QueueEmpty:
                    pass
            q.put_nowait(item)
        except Exception:  # noqa: BLE001
            pass

    for loop, q in subs:
        if loop.is_closed():
            continue
        try:
            loop.call_soon_threadsafe(_enqueue, q, payload)
        except RuntimeError:
            continue


async def subscribe_usage_events(
    project_id: str | None = None,
    *,
    storage_root: Path | None = None,
    heartbeat_sec: float = 15.0,
) -> AsyncIterator[dict[str, Any]]:
    """Yield an initial usage snapshot, then push an updated summary the instant ANY AI reply is logged."""
    loop = asyncio.get_running_loop()
    queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue(maxsize=64)
    sub = (loop, queue)
    with _USAGE_SUB_LOCK:
        _USAGE_SUBSCRIBERS.add(sub)
    try:
        initial = get_usage_summary(project_id=project_id, storage_root=storage_root)
        yield {"type": "snapshot", "summary": initial.model_dump(mode="json")}

        while True:
            try:
                latest = await asyncio.wait_for(queue.get(), timeout=heartbeat_sec)
                # Coalesce rapid back-to-back AI calls that arrived in the same tick while keeping the newest entry
                while not queue.empty():
                    try:
                        latest = queue.get_nowait()
                    except asyncio.QueueEmpty:
                        break
                summary = get_usage_summary(project_id=project_id, storage_root=storage_root)
                yield {
                    "type": "update",
                    "latest_entry": latest,
                    "summary": summary.model_dump(mode="json"),
                }
            except TimeoutError:
                yield {"type": "heartbeat"}
    finally:
        with _USAGE_SUB_LOCK:
            _USAGE_SUBSCRIBERS.discard(sub)


def record_generate_content_usage(
    response: Any,
    *,
    model: str,
    stage: str,
    prompt_chars: int = 0,
    output_chars: int = 0,
    image_count: int = 0,
    service_tier: str = "standard",
    project_id: str | None = None,
    note: str = "",
) -> APIUsageEntry:
    """Extract token usage from a direct `client.models.generate_content(...)` response and log immediately."""
    det = extract_sdk_usage_detailed(
        response,
        model=model,
        prompt_chars=prompt_chars,
        output_chars=output_chars,
        image_count=image_count,
    )
    return record_api_usage(
        model=model,
        input_tokens=det.input_tokens,
        cached_input_tokens=det.cached_input_tokens,
        audio_input_tokens=det.audio_input_tokens,
        output_tokens=det.output_tokens,
        thought_tokens=det.thought_tokens,
        image_output_tokens=det.image_output_tokens,
        service_tier=service_tier,
        project_id=project_id,
        stage=stage,
        estimated=det.estimated,
        note=note,
    )


def _append_entry(entry: APIUsageEntry, storage_root: Path | None = None) -> None:
    ledger = _ledger_file(storage_root)
    with _LEDGER_LOCK:
        if not ledger.exists():
            _bootstrap_historical_locked(ledger.parent, ledger)
        with ledger.open("a", encoding="utf-8") as fh:
            fh.write(entry.model_dump_json() + "\n")
    _notify_usage_subscribers(entry)


def record_api_usage(
    *,
    model: str,
    input_tokens: int = 0,
    cached_input_tokens: int = 0,
    audio_input_tokens: int = 0,
    output_tokens: int = 0,
    thought_tokens: int = 0,
    image_output_tokens: int = 0,
    media_seconds: float = 0.0,
    images_generated: int = 0,
    explicit_usd: float | None = None,
    service_tier: str = "standard",
    project_id: str | None = None,
    stage: str | None = None,
    estimated: bool = False,
    note: str = "",
    storage_root: Path | None = None,
) -> APIUsageEntry:
    ctx_proj, ctx_stage = get_current_cost_context()
    eff_proj = project_id if project_id is not None else ctx_proj
    eff_stage = stage or ctx_stage or "general"
    fx, gst_pct = _effective_rates_currency()
    now_iso = datetime.now(UTC).isoformat()
    norm_tier = "flex" if (service_tier or "").strip().lower() == "flex" else "standard"

    usd = (
        round(max(0.0, float(explicit_usd)), 6)
        if explicit_usd is not None
        else compute_call_cost_usd(
            model,
            input_tokens=input_tokens,
            cached_input_tokens=cached_input_tokens,
            audio_input_tokens=audio_input_tokens,
            output_tokens=output_tokens,
            thought_tokens=thought_tokens,
            image_output_tokens=image_output_tokens,
            images_generated=images_generated,
            service_tier=norm_tier,
            timestamp_iso=now_iso,
        )
    )
    inr = round(usd * fx, 4)
    inr_gst = round(inr * (1.0 + gst_pct / 100.0), 4)

    entry = APIUsageEntry(
        timestamp=now_iso,
        project_id=eff_proj,
        stage=eff_stage,
        model=model,
        service_tier=norm_tier,
        input_tokens=max(0, int(input_tokens)),
        cached_input_tokens=max(0, int(cached_input_tokens)),
        output_tokens=max(0, int(output_tokens)),
        thought_tokens=max(0, int(thought_tokens)),
        media_seconds=round(max(0.0, float(media_seconds)), 2),
        images_generated=max(0, int(images_generated)),
        cost_usd=usd,
        cost_inr=inr,
        cost_inr_with_gst=inr_gst,
        cached=False,
        saved_usd=0.0,
        estimated=estimated,
        pricing_version=CURRENT_PRICING_VERSION,
        note=note[:180],
    )
    _append_entry(entry, storage_root=storage_root)
    return entry


def record_cache_hit(
    *,
    stage: str,
    model: str,
    saved_usd: float,
    project_id: str | None = None,
    media_seconds: float = 0.0,
    note: str = "",
    storage_root: Path | None = None,
) -> APIUsageEntry:
    ctx_proj, _ = get_current_cost_context()
    eff_proj = project_id if project_id is not None else ctx_proj
    entry = APIUsageEntry(
        timestamp=datetime.now(UTC).isoformat(),
        project_id=eff_proj,
        stage=stage,
        model=model,
        media_seconds=round(max(0.0, float(media_seconds)), 2),
        cost_usd=0.0,
        cost_inr=0.0,
        cost_inr_with_gst=0.0,
        cached=True,
        saved_usd=round(max(0.0, float(saved_usd)), 6),
        estimated=False,
        pricing_version=CURRENT_PRICING_VERSION,
        note=note[:180],
    )
    _append_entry(entry, storage_root=storage_root)
    return entry


def _iso_from_mtime(path: Path) -> str:
    try:
        return datetime.fromtimestamp(path.stat().st_mtime, tz=UTC).isoformat()
    except OSError:
        return datetime.now(UTC).isoformat()


def _bootstrap_historical_locked(root: Path, ledger: Path) -> None:
    """Reconstruct historical Gemini API calls once from existing artifacts & AI B-roll PNGs on disk."""
    settings = get_settings()
    fx, gst_pct = _effective_rates_currency()
    gst_mult = 1.0 + (gst_pct / 100.0)
    entries: list[APIUsageEntry] = []

    projects_dir = root / "projects"
    if projects_dir.is_dir():
        for proj_dir in sorted(projects_dir.iterdir()):
            if not proj_dir.is_dir():
                continue
            proj_id = proj_dir.name
            art_dir = proj_dir / "artifacts"
            if not art_dir.is_dir():
                continue

            tr_chars = 1800
            a_roll_dur = 20.0
            for mc_file in sorted(art_dir.glob("master_cut_v*.json")):
                try:
                    mc_data = json.loads(mc_file.read_text(encoding="utf-8"))
                    a_roll_dur = float(mc_data.get("total_duration_sec") or a_roll_dur)
                except Exception:  # noqa: BLE001
                    pass

            for art_file in sorted(art_dir.glob("*.json")):
                fname = art_file.name
                try:
                    raw_txt = art_file.read_text(encoding="utf-8")
                    data = json.loads(raw_txt)
                except Exception:  # noqa: BLE001
                    continue

                out_tok = max(80, len(raw_txt) // 4)
                ts = _iso_from_mtime(art_file)

                if fname.startswith("transcript_v"):
                    tr_chars = len(raw_txt)
                    clips = data.get("clips") if isinstance(data, dict) else []
                    for clip in clips or []:
                        dur = float(clip.get("duration_sec") or 15.0)
                        words = clip.get("words") or []
                        in_t = 220 + int(round(dur * 32.0))
                        out_t = max(60, len(words) * 7)
                        model = settings.gemini_model_transcribe
                        usd = compute_call_cost_usd(model, input_tokens=in_t, output_tokens=out_t, timestamp_iso=ts)
                        inr = round(usd * fx, 4)
                        entries.append(
                            APIUsageEntry(
                                timestamp=ts,
                                project_id=proj_id,
                                stage="transcribe",
                                model=model,
                                input_tokens=in_t,
                                output_tokens=out_t,
                                media_seconds=round(dur, 2),
                                cost_usd=usd,
                                cost_inr=inr,
                                cost_inr_with_gst=round(inr * gst_mult, 4),
                                estimated=True,
                                note=f"Historical estimate from {fname} ({clip.get('asset_id', 'clip')})",
                            )
                        )
                elif fname.startswith("script_proposal_v"):
                    in_t = 1100 + tr_chars // 4
                    th_t = int(round(out_tok * 1.2))
                    model = settings.gemini_model_script_director
                    usd = compute_call_cost_usd(
                        model, input_tokens=in_t, output_tokens=out_tok, thought_tokens=th_t, timestamp_iso=ts
                    )
                    inr = round(usd * fx, 4)
                    entries.append(
                        APIUsageEntry(
                            timestamp=ts,
                            project_id=proj_id,
                            stage="script_director",
                            model=model,
                            input_tokens=in_t,
                            output_tokens=out_tok,
                            thought_tokens=th_t,
                            cost_usd=usd,
                            cost_inr=inr,
                            cost_inr_with_gst=round(inr * gst_mult, 4),
                            estimated=True,
                            note=f"Historical estimate from {fname}",
                        )
                    )
                elif fname.startswith("shorts_plan_v"):
                    in_t = 1100 + tr_chars // 4
                    th_t = int(round(out_tok * 1.2))
                    model = settings.gemini_model_script_director
                    usd = compute_call_cost_usd(
                        model, input_tokens=in_t, output_tokens=out_tok, thought_tokens=th_t, timestamp_iso=ts
                    )
                    inr = round(usd * fx, 4)
                    entries.append(
                        APIUsageEntry(
                            timestamp=ts,
                            project_id=proj_id,
                            stage="shorts_planner",
                            model=model,
                            input_tokens=in_t,
                            output_tokens=out_tok,
                            thought_tokens=th_t,
                            cost_usd=usd,
                            cost_inr=inr,
                            cost_inr_with_gst=round(inr * gst_mult, 4),
                            estimated=True,
                            note=f"Historical estimate from {fname}",
                        )
                    )
                elif fname.startswith("storyboard_v"):
                    in_t = 2800 + int(round(a_roll_dur * 258.0))
                    th_t = int(round(out_tok * 1.4))
                    model = settings.gemini_model_storyboard
                    usd = compute_call_cost_usd(
                        model, input_tokens=in_t, output_tokens=out_tok, thought_tokens=th_t, timestamp_iso=ts
                    )
                    inr = round(usd * fx, 4)
                    entries.append(
                        APIUsageEntry(
                            timestamp=ts,
                            project_id=proj_id,
                            stage="storyboard",
                            model=model,
                            input_tokens=in_t,
                            output_tokens=out_tok,
                            thought_tokens=th_t,
                            media_seconds=round(a_roll_dur, 2),
                            cost_usd=usd,
                            cost_inr=inr,
                            cost_inr_with_gst=round(inr * gst_mult, 4),
                            estimated=True,
                            note=f"Historical estimate from {fname}",
                        )
                    )
                elif fname.startswith("composition_v"):
                    if isinstance(data, dict) and data.get("parent_version") is not None:
                        continue
                    in_t = 3800 + int(round(a_roll_dur * 258.0))
                    th_t = int(round(out_tok * 1.4))
                    model = settings.gemini_model_creative_director
                    usd = compute_call_cost_usd(
                        model, input_tokens=in_t, output_tokens=out_tok, thought_tokens=th_t, timestamp_iso=ts
                    )
                    inr = round(usd * fx, 4)
                    entries.append(
                        APIUsageEntry(
                            timestamp=ts,
                            project_id=proj_id,
                            stage="creative_director",
                            model=model,
                            input_tokens=in_t,
                            output_tokens=out_tok,
                            thought_tokens=th_t,
                            media_seconds=round(a_roll_dur, 2),
                            cost_usd=usd,
                            cost_inr=inr,
                            cost_inr_with_gst=round(inr * gst_mult, 4),
                            estimated=True,
                            note=f"Historical estimate from {fname}",
                        )
                    )
                elif fname.startswith("qa_report_v"):
                    in_t = 2600 + int(round(a_roll_dur * 258.0))
                    th_t = int(round(out_tok * 1.3))
                    model = settings.gemini_model_qa_critic
                    usd = compute_call_cost_usd(
                        model, input_tokens=in_t, output_tokens=out_tok, thought_tokens=th_t, timestamp_iso=ts
                    )
                    inr = round(usd * fx, 4)
                    entries.append(
                        APIUsageEntry(
                            timestamp=ts,
                            project_id=proj_id,
                            stage="qa_critic",
                            model=model,
                            input_tokens=in_t,
                            output_tokens=out_tok,
                            thought_tokens=th_t,
                            media_seconds=round(a_roll_dur, 2),
                            cost_usd=usd,
                            cost_inr=inr,
                            cost_inr_with_gst=round(inr * gst_mult, 4),
                            estimated=True,
                            note=f"Historical estimate from {fname}",
                        )
                    )

    stock_cache = root / "stock_cache"
    if stock_cache.is_dir():
        for png in sorted(stock_cache.glob("ai_broll_*.png")):
            model = settings.gemini_model_image
            usd = compute_call_cost_usd(model, images_generated=1)
            inr = round(usd * fx, 4)
            entries.append(
                APIUsageEntry(
                    timestamp=_iso_from_mtime(png),
                    project_id=None,
                    stage="ai_broll_image",
                    model=model,
                    images_generated=1,
                    cost_usd=usd,
                    cost_inr=inr,
                    cost_inr_with_gst=round(inr * gst_mult, 4),
                    estimated=True,
                    note=f"Historical cached AI B-roll image ({png.name})",
                )
            )

    entries.sort(key=lambda e: e.timestamp)
    with ledger.open("w", encoding="utf-8") as fh:
        for e in entries:
            fh.write(e.model_dump_json() + "\n")


def get_usage_summary(
    project_id: str | None = None,
    *,
    storage_root: Path | None = None,
) -> UsageSummaryOut:
    ledger = _ledger_file(storage_root)
    fx, gst_pct = _effective_rates_currency()
    gst_mult = 1.0 + (gst_pct / 100.0)

    with _LEDGER_LOCK:
        if not ledger.exists():
            _bootstrap_historical_locked(ledger.parent, ledger)
        lines = ledger.read_text(encoding="utf-8").splitlines() if ledger.exists() else []
        entries = _reconcile_legacy_entries_locked(ledger, lines)

    total_usd = sum(e.cost_usd for e in entries if not e.cached)
    saved_usd = sum(e.saved_usd for e in entries if e.cached)
    total_thoughts = sum(e.thought_tokens for e in entries if not e.cached)
    call_count = sum(1 for e in entries if not e.cached)
    cached_hits = sum(1 for e in entries if e.cached)
    has_est = any(e.estimated for e in entries)

    scoped = [e for e in entries if e.project_id == project_id] if project_id else entries
    proj_usd = sum(e.cost_usd for e in scoped if not e.cached) if project_id else total_usd
    proj_thoughts = sum(e.thought_tokens for e in scoped if not e.cached) if project_id else total_thoughts
    proj_calls = sum(1 for e in scoped if not e.cached) if project_id else call_count
    proj_cached = sum(1 for e in scoped if e.cached) if project_id else cached_hits

    stage_map: dict[str, StageCostBreakdown] = {}
    model_map: dict[str, ModelCostBreakdown] = {}

    for e in scoped:
        sb = stage_map.setdefault(e.stage, StageCostBreakdown(stage=e.stage))
        if e.cached:
            sb.cached_hits += 1
        else:
            sb.calls += 1
            sb.input_tokens += e.input_tokens
            sb.output_tokens += e.output_tokens
            sb.thought_tokens += e.thought_tokens
            sb.images_generated += e.images_generated
            sb.cost_usd = round(sb.cost_usd + e.cost_usd, 6)
            sb.cost_inr = round(sb.cost_usd * fx, 4)
            sb.cost_inr_with_gst = round(sb.cost_inr * gst_mult, 4)

            mb = model_map.setdefault(e.model, ModelCostBreakdown(model=e.model))
            mb.calls += 1
            mb.input_tokens += e.input_tokens
            mb.output_tokens += e.output_tokens
            mb.thought_tokens += e.thought_tokens
            mb.images_generated += e.images_generated
            mb.cost_usd = round(mb.cost_usd + e.cost_usd, 6)
            mb.cost_inr = round(mb.cost_usd * fx, 4)
            mb.cost_inr_with_gst = round(mb.cost_inr * gst_mult, 4)

    by_stage = sorted(stage_map.values(), key=lambda x: (x.cost_usd, x.calls, x.cached_hits), reverse=True)
    by_model = sorted(model_map.values(), key=lambda x: x.cost_usd, reverse=True)
    recent = list(reversed(scoped[-25:]))

    tot_inr = round(total_usd * fx, 4)
    prj_inr = round(proj_usd * fx, 4)
    month_prefix = datetime.now(UTC).strftime("%Y-%m")
    month_usd = sum(e.cost_usd for e in entries if not e.cached and (e.timestamp or "").startswith(month_prefix))
    month_inr_gst = round(month_usd * fx * gst_mult, 4)
    b_cfg = get_billing_settings(storage_root=storage_root)

    return UsageSummaryOut(
        usd_to_inr_rate=fx,
        gst_rate_pct=gst_pct,
        active_service_tier=b_cfg.service_tier,
        allow_paid_ai_broll=b_cfg.allow_paid_ai_broll,
        project_spend_cap_inr=b_cfg.project_spend_cap_inr,
        monthly_spend_cap_inr=b_cfg.monthly_spend_cap_inr,
        monthly_total_inr_with_gst=month_inr_gst,
        total_usd=round(total_usd, 6),
        total_inr=tot_inr,
        total_inr_with_gst=round(tot_inr * gst_mult, 4),
        total_thought_tokens=total_thoughts,
        call_count=call_count,
        cached_hits_count=cached_hits,
        estimated_saved_usd=round(saved_usd, 6),
        estimated_saved_inr=round(saved_usd * fx, 4),
        has_historical_estimates=has_est,
        project_id=project_id,
        project_total_usd=round(proj_usd, 6),
        project_total_inr=prj_inr,
        project_total_inr_with_gst=round(prj_inr * gst_mult, 4),
        project_thought_tokens=proj_thoughts,
        project_call_count=proj_calls,
        project_cached_hits_count=proj_cached,
        by_stage=by_stage,
        by_model=by_model,
        recent_calls=recent,
    )


def _billing_settings_file(storage_root: Path | None = None) -> Path:
    root = (storage_root or get_settings().storage_path).resolve()
    root.mkdir(parents=True, exist_ok=True)
    return root / "studio_billing_settings.json"


def get_billing_settings(storage_root: Path | None = None) -> StudioBillingSettings:
    """Return active runtime billing/Flex/spend-cap preferences (env defaults + UI overrides)."""
    s = get_settings()
    defaults = StudioBillingSettings(
        service_tier="flex" if str(getattr(s, "gemini_service_tier", "flex")).lower() == "flex" else "standard",
        thinking_level=str(getattr(s, "gemini_thinking_level", "low") or "low").lower(),
        allow_paid_ai_broll=bool(getattr(s, "allow_paid_ai_broll", False)),
        project_spend_cap_inr=max(0.0, float(getattr(s, "project_spend_cap_inr", 0.0) or 0.0)),
        monthly_spend_cap_inr=max(0.0, float(getattr(s, "monthly_spend_cap_inr", 0.0) or 0.0)),
    )
    path = _billing_settings_file(storage_root)
    if path.is_file():
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
            return StudioBillingSettings.model_validate({**defaults.model_dump(), **raw})
        except Exception:  # noqa: BLE001
            return defaults
    return defaults


def update_billing_settings(
    patch: dict[str, Any],
    *,
    storage_root: Path | None = None,
) -> StudioBillingSettings:
    cur = get_billing_settings(storage_root=storage_root).model_dump()
    for key in (
        "service_tier",
        "thinking_level",
        "allow_paid_ai_broll",
        "project_spend_cap_inr",
        "monthly_spend_cap_inr",
    ):
        if key in patch and patch[key] is not None:
            cur[key] = patch[key]
    if str(cur["service_tier"]).lower() not in ("flex", "standard"):
        cur["service_tier"] = "flex"
    else:
        cur["service_tier"] = str(cur["service_tier"]).lower()
    if str(cur["thinking_level"]).lower() not in ("low", "medium", "high"):
        cur["thinking_level"] = "low"
    else:
        cur["thinking_level"] = str(cur["thinking_level"]).lower()
    cur["project_spend_cap_inr"] = max(0.0, float(cur["project_spend_cap_inr"]))
    cur["monthly_spend_cap_inr"] = max(0.0, float(cur["monthly_spend_cap_inr"]))
    updated = StudioBillingSettings.model_validate(cur)
    path = _billing_settings_file(storage_root)
    path.write_text(updated.model_dump_json(indent=2), encoding="utf-8")
    return updated


def assert_within_spend_cap(
    project_id: str | None = None,
    *,
    storage_root: Path | None = None,
) -> None:
    """Enforce configured per-project and monthly INR spend caps (incl. GST) before issuing paid calls."""
    cfg = get_billing_settings(storage_root=storage_root)
    if cfg.project_spend_cap_inr <= 0 and cfg.monthly_spend_cap_inr <= 0:
        return
    ctx_proj, _ = get_current_cost_context()
    eff_proj = project_id if project_id is not None else ctx_proj
    summary = get_usage_summary(project_id=eff_proj, storage_root=storage_root)
    if cfg.project_spend_cap_inr > 0 and eff_proj and summary.project_total_inr_with_gst >= cfg.project_spend_cap_inr:
        raise SpendCapExceededError(
            f"Project API spend cap reached (₹{summary.project_total_inr_with_gst:.2f} / "
            f"₹{cfg.project_spend_cap_inr:.2f} incl. GST). Raise or clear the cap in Billing Settings to continue."
        )
    if cfg.monthly_spend_cap_inr > 0 and summary.monthly_total_inr_with_gst >= cfg.monthly_spend_cap_inr:
        raise SpendCapExceededError(
            f"Monthly API spend cap reached (₹{summary.monthly_total_inr_with_gst:.2f} / "
            f"₹{cfg.monthly_spend_cap_inr:.2f} incl. GST). Raise or clear the cap in Billing Settings to continue."
        )


def estimate_stage_costs(
    *,
    clip_count: int = 10,
    short_count: int = 3,
    avg_clip_sec: float = 45.0,
    storage_root: Path | None = None,
) -> list[StageCostEstimateItem]:
    """Return transparent upfront ₹ (incl. GST) Flex/Standard cost estimates for UI action buttons."""
    s = get_settings()
    cfg = get_billing_settings(storage_root=storage_root)
    tier = cfg.service_tier
    fx, gst_pct = _effective_rates_currency()
    mult = fx * (1.0 + gst_pct / 100.0)
    n_clips = max(1, clip_count)
    n_shorts = max(1, short_count)

    def _inr(model: str, in_tok: int, out_tok: int) -> float:
        usd = compute_call_cost_usd(model, input_tokens=in_tok, output_tokens=out_tok, service_tier=tier)
        return round(usd * mult, 2)

    # 1. Transcribe (Flash-Lite audio) + batched Clip Intel (3.8-flash)
    tr_inr = _inr(s.gemini_model_transcribe, int(n_clips * (260 + avg_clip_sec * 32)), n_clips * 420)
    intel_batches = max(1, (n_clips + 5) // 6)
    intel_inr = _inr(s.gemini_model_clip_intel, intel_batches * 2200, intel_batches * 1100)
    plan_inr = _inr(s.gemini_model_script_director, min(140_000, 3000 + n_clips * 900), 6500)
    sb_inr = _inr(s.gemini_model_storyboard, n_shorts * 18_500, n_shorts * 2800)
    cd_inr = _inr(s.gemini_model_creative_director, n_shorts * 20_000, n_shorts * 3200)
    qa_single_inr = _inr(s.gemini_model_qa_critic, 18_000, 2000)

    return [
        StageCostEstimateItem(
            stage="transcribe_and_intel",
            label=f"Transcribe & Index ({n_clips} clips, cached=₹0)",
            model=s.gemini_model_transcribe,
            service_tier=tier,
            estimated_inr_with_gst=round(tr_inr + intel_inr, 2),
        ),
        StageCostEstimateItem(
            stage="shorts_planner",
            label="Plan Viral Shorts",
            model=s.gemini_model_script_director,
            service_tier=tier,
            estimated_inr_with_gst=plan_inr,
        ),
        StageCostEstimateItem(
            stage="storyboard_selected",
            label=f"Generate Storyboards ({n_shorts} Short(s))",
            model=s.gemini_model_storyboard,
            service_tier=tier,
            estimated_inr_with_gst=sb_inr,
        ),
        StageCostEstimateItem(
            stage="compose_selected",
            label=f"Compose Motion & B-Roll ({n_shorts} Short(s))",
            model=s.gemini_model_creative_director,
            service_tier=tier,
            estimated_inr_with_gst=cd_inr,
        ),
        StageCostEstimateItem(
            stage="qa_single",
            label="AI QA Review (1 Favorite Short)",
            model=s.gemini_model_qa_critic,
            service_tier=tier,
            estimated_inr_with_gst=qa_single_inr,
        ),
        StageCostEstimateItem(
            stage="local_edit_rerender",
            label="Swap Graphic / B-Roll / Audio / Pause Trim / FCPXML",
            model="local_ffmpeg",
            service_tier="local",
            estimated_inr_with_gst=0.0,
            is_free_local=True,
        ),
    ]
