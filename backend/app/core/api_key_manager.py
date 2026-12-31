"""In-app API key persistence (`.env`), live API verification, and runtime API error alert tracking.

Designed for zero-friction onboarding right after cloning from GitHub:
- Saves entered API keys atomically to `<repo_root>/.env` (bootstrapping from `.env.example` if needed)
  and updates `os.environ` + clears `get_settings()` cache so keys take effect immediately without restart.
- Never overwrites an already-saved key unless the caller explicitly provides a new value or clears it.
- Never returns raw secret keys to the frontend — only masked previews (`AIza••••7fQ9`) and status metadata.
- Tracks live API key failures (invalid/revoked key, permission denied, exhausted quota, network errors)
  so the UI can immediately display an actionable notification banner.
"""

from __future__ import annotations

import logging
import os
import re
import threading
import uuid
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx

from app.config import REPO_ROOT, get_settings

logger = logging.getLogger(__name__)

_PLACEHOLDER_VALUES = frozenset(
    {
        "",
        "your_gemini_api_key_here",
        "your_paid_gemini_api_key_here",
        "your_free_gemini_api_key_here",
        "your_pexels_api_key_here",
        "your_pixabay_api_key_here",
    }
)

_ENV_LINE_RE = re.compile(r"^\s*(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(.*)$")


def _utc_now_iso() -> str:
    return datetime.now(UTC).isoformat()


def _clean_secret(val: str | None) -> str:
    s = (val or "").strip().strip('"').strip("'")
    return "" if s.lower() in _PLACEHOLDER_VALUES else s


def mask_secret(val: str | None) -> str | None:
    """Return a safe masked preview like `AIza••••6S_yA` without ever exposing the full secret."""
    s = _clean_secret(val)
    if not s:
        return None
    if len(s) <= 8:
        return f"{s[:2]}••••"
    return f"{s[:4]}••••{s[-4:]}"


def classify_gemini_api_error(exc_or_msg: Exception | str) -> tuple[str, str, str]:
    """Classify a Gemini API error into `(code, title, user_friendly_message)`."""
    raw = str(exc_or_msg or "").strip()
    low = raw.lower()

    if any(
        tok in low
        for tok in (
            "api_key_invalid",
            "api key not valid",
            "invalid api key",
            "invalid_api_key",
            "401",
            "unauthenticated",
            "credentials",
        )
    ):
        return (
            "invalid_key",
            "Gemini API Key Invalid",
            "Your Gemini API key was rejected by Google (invalid or revoked). Open API Keys to enter a valid key from Google AI Studio.",
        )

    if any(
        tok in low
        for tok in (
            "permission_denied",
            "403",
            "api has not been used",
            "service_disabled",
            "billing",
            "forbidden",
        )
    ):
        return (
            "permission_denied",
            "Gemini API Access Denied",
            "This API key does not have permission to call the Gemini API (or billing/API access is disabled on its Google Cloud project).",
        )

    if any(
        tok in low
        for tok in (
            "429",
            "resource_exhausted",
            "rate limit",
            "quota",
            "too_many_requests",
        )
    ):
        return (
            "quota_exceeded",
            "Gemini API Quota / Rate Limit Reached",
            "Your Gemini API key hit its rate or daily quota limit. Add an optional Paid fallback key in API Keys or wait for the quota window to reset.",
        )

    if any(
        tok in low
        for tok in (
            "timed out",
            "timeout",
            "connection",
            "connecterror",
            "server disconnected",
            "without sending a response",
            "remoteprotocolerror",
            "broken pipe",
            "unexpected eof",
            "getaddrinfo",
            "dns",
            "network",
            "unreachable",
            "name or service not known",
        )
    ):
        return (
            "network_error",
            "Connection Dropped by Gemini Server",
            "The server closed the connection mid-request (usually a temporary network or Google server hiccup). Retry the step — your API key is still saved.",
        )

    if any(tok in low for tok in ("503", "service_unavailable", "overloaded", "high demand")):
        return (
            "service_unavailable",
            "Gemini API Temporarily Busy",
            "Google Gemini servers are temporarily experiencing high demand (503). Your API key is fine — retry shortly.",
        )

    if "not configured" in low or "missing" in low or "no gemini api key" in low:
        return (
            "missing_key",
            "Gemini API Key Required",
            "No Gemini API key is saved yet. Enter your Google AI Studio API key so AI editing can run.",
        )

    short_raw = raw[:200] + ("..." if len(raw) > 200 else "")
    return (
        "api_error",
        "Gemini API Error",
        f"The Gemini API returned an error: {short_raw or 'Unknown error'}. Open API Keys to verify your key.",
    )


def verify_gemini_api_key(api_key: str, *, timeout_sec: float = 12.0) -> dict[str, Any]:
    """Perform a zero-token live check (`models.list`) to confirm whether a Gemini API key works."""
    cleaned = _clean_secret(api_key)
    if not cleaned:
        return {
            "ok": False,
            "code": "missing_key",
            "title": "Gemini API Key Missing",
            "message": "Please enter a Gemini API key before testing.",
        }

    try:
        from google import genai
        from google.genai import types

        http_opts = types.HttpOptions(timeout=int(timeout_sec * 1000))
        client = genai.Client(api_key=cleaned, http_options=http_opts)
        # Lightweight metadata call: verifies authentication & project access at $0 token cost
        pager = client.models.list(config={"page_size": 1})
        first_model = next(iter(pager), None)
        model_name = getattr(first_model, "name", None) if first_model is not None else None
        return {
            "ok": True,
            "code": "ok",
            "title": "Gemini API Connected",
            "message": "Verified! Your Gemini API key is active and ready to use.",
            "sample_model": str(model_name) if model_name else None,
        }
    except Exception as exc:  # noqa: BLE001
        code, title, msg = classify_gemini_api_error(exc)
        return {
            "ok": False,
            "code": code,
            "title": title,
            "message": msg,
            "detail": str(exc)[:260],
        }


def verify_pexels_api_key(api_key: str, *, timeout_sec: float = 8.0) -> dict[str, Any]:
    """Lightweight live check for an optional Pexels API key."""
    cleaned = _clean_secret(api_key)
    if not cleaned:
        return {"ok": False, "code": "missing_key", "title": "Pexels Key Empty", "message": "No Pexels key provided."}
    try:
        resp = httpx.get(
            "https://api.pexels.com/v1/curated",
            params={"per_page": 1},
            headers={"Authorization": cleaned},
            timeout=timeout_sec,
        )
        if resp.status_code == 200:
            return {"ok": True, "code": "ok", "title": "Pexels Connected", "message": "Pexels API key verified."}
        if resp.status_code in (401, 403):
            return {
                "ok": False,
                "code": "invalid_key",
                "title": "Pexels API Key Invalid",
                "message": "Pexels rejected this API key (HTTP 401/403). Double-check it or leave Pexels blank.",
            }
        return {
            "ok": False,
            "code": "api_error",
            "title": "Pexels API Error",
            "message": f"Pexels API returned HTTP {resp.status_code}.",
        }
    except Exception as exc:  # noqa: BLE001
        return {
            "ok": False,
            "code": "network_error",
            "title": "Could Not Reach Pexels",
            "message": f"Network error verifying Pexels key: {str(exc)[:180]}",
        }


def _format_env_value(value: str) -> str:
    """Format a `.env` value safely (quoting only when whitespace or `#` is present)."""
    val = value.strip()
    if not val:
        return ""
    if any(ch in val for ch in (" ", "\t", "#", '"', "'")):
        escaped = val.replace("\\", "\\\\").replace('"', '\\"')
        return f'"{escaped}"'
    return val


def update_env_file(
    updates: dict[str, str],
    *,
    env_path: Path | None = None,
    example_path: Path | None = None,
) -> Path:
    """Atomically update or create `.env` preserving comments, formatting, and untouched keys."""
    target = (env_path or (REPO_ROOT / ".env")).resolve()
    example = (example_path or (REPO_ROOT / ".env.example")).resolve()

    if target.is_file():
        lines = target.read_text(encoding="utf-8").splitlines()
    elif example.is_file():
        lines = example.read_text(encoding="utf-8").splitlines()
    else:
        lines = [
            "# AI Video Editing Studio — Local Environment Configuration (auto-managed by app)",
            "",
        ]

    remaining = dict(updates)
    new_lines: list[str] = []
    for line in lines:
        m = _ENV_LINE_RE.match(line)
        if m:
            key = m.group(1)
            if key in remaining:
                val = remaining.pop(key)
                new_lines.append(f"{key}={_format_env_value(val)}")
                continue
        new_lines.append(line)

    if remaining:
        if new_lines and new_lines[-1].strip():
            new_lines.append("")
        for key, val in remaining.items():
            new_lines.append(f"{key}={_format_env_value(val)}")

    content = "\n".join(new_lines) + "\n"
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target.with_name(f".env.tmp.{uuid.uuid4().hex[:8]}")
    tmp_path.write_text(content, encoding="utf-8")
    os.replace(tmp_path, target)

    # Sync process environment (when not inside pytest monkeypatch) and flush cached Pydantic Settings
    if not os.getenv("PYTEST_CURRENT_TEST"):
        for key, val in updates.items():
            os.environ[key] = val
    get_settings.cache_clear()
    return target


@dataclass
class ApiAlertRecord:
    id: str
    severity: str  # "error" | "warning" | "info"
    code: str
    title: str
    message: str
    key_slot: str = "gemini_api_key"
    model: str | None = None
    timestamp: str = ""
    dismissed: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "severity": self.severity,
            "code": self.code,
            "title": self.title,
            "message": self.message,
            "key_slot": self.key_slot,
            "model": self.model,
            "timestamp": self.timestamp,
            "dismissed": self.dismissed,
        }


class ApiHealthTracker:
    """Thread-safe tracker for API key verification state & live runtime API failure notifications."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._active_alert: ApiAlertRecord | None = None
        self._last_verified_ok: bool | None = None
        self._last_verified_at: str | None = None
        self._last_success_at: str | None = None
        self._last_error_at: str | None = None

    def record_api_success(self, *, key_slot: str = "gemini_api_key") -> None:
        now = _utc_now_iso()
        with self._lock:
            self._last_success_at = now
            self._last_verified_ok = True
            if self._active_alert and self._active_alert.key_slot in (key_slot, "gemini_api_key", "gemini_paid_api_key"):
                self._active_alert = None

    def record_verification_result(
        self,
        result: dict[str, Any],
        *,
        key_slot: str = "gemini_api_key",
    ) -> None:
        now = _utc_now_iso()
        ok = bool(result.get("ok"))
        with self._lock:
            self._last_verified_at = now
            self._last_verified_ok = ok
            if ok:
                self._last_success_at = now
                if self._active_alert is None or self._active_alert.key_slot == key_slot:
                    self._active_alert = None
            else:
                self._last_error_at = now
                code = str(result.get("code") or "api_error")
                sev = "warning" if code in ("quota_exceeded", "service_unavailable") else "error"
                self._active_alert = ApiAlertRecord(
                    id=f"alert_{uuid.uuid4().hex[:8]}",
                    severity=sev,
                    code=code,
                    title=str(result.get("title") or "API Key Error"),
                    message=str(result.get("message") or "The configured API key failed verification."),
                    key_slot=key_slot,
                    timestamp=now,
                    dismissed=False,
                )

    def record_api_failure(
        self,
        exc_or_msg: Exception | str,
        *,
        key_slot: str = "gemini_api_key",
        model: str | None = None,
    ) -> ApiAlertRecord:
        now = _utc_now_iso()
        code, title, message = classify_gemini_api_error(exc_or_msg)
        severity = "warning" if code in ("quota_exceeded", "service_unavailable", "network_error") else "error"
        rec = ApiAlertRecord(
            id=f"alert_{uuid.uuid4().hex[:8]}",
            severity=severity,
            code=code,
            title=title,
            message=message,
            key_slot=key_slot,
            model=model,
            timestamp=now,
            dismissed=False,
        )
        with self._lock:
            self._last_error_at = now
            if code in ("invalid_key", "permission_denied", "missing_key"):
                self._last_verified_ok = False
            self._active_alert = rec
        return rec

    def record_missing_key(self) -> ApiAlertRecord:
        return self.record_api_failure(
            "No Gemini API key configured",
            key_slot="gemini_api_key",
        )

    def clear_alert(self) -> None:
        with self._lock:
            self._active_alert = None

    def dismiss_alert(self) -> None:
        with self._lock:
            if self._active_alert is not None:
                self._active_alert.dismissed = True

    def reset_for_tests(self) -> None:
        with self._lock:
            self._active_alert = None
            self._last_verified_ok = None
            self._last_verified_at = None
            self._last_success_at = None
            self._last_error_at = None

    def snapshot(self, *, env_path: Path | None = None) -> dict[str, Any]:
        settings = get_settings()
        target_env = (env_path or (REPO_ROOT / ".env")).resolve()
        free_k, paid_k = settings.resolved_gemini_keys
        raw_primary = _clean_secret(settings.gemini_api_key)
        raw_free = _clean_secret(settings.gemini_free_api_key)
        raw_paid = _clean_secret(settings.gemini_paid_api_key)
        raw_pexels = _clean_secret(settings.pexels_api_key)
        raw_pixabay = _clean_secret(settings.pixabay_api_key)

        has_gemini = bool(free_k or paid_k)
        if free_k and paid_k:
            key_mode = "free_plus_paid"
        elif has_gemini:
            key_mode = "single_key"
        else:
            key_mode = "unconfigured"

        with self._lock:
            alert = self._active_alert
            last_ver_ok = self._last_verified_ok
            last_ver_at = self._last_verified_at
            last_ok_at = self._last_success_at
            last_err_at = self._last_error_at

        # Compute overall health status
        if not has_gemini:
            status = "missing"
            active_alert_dict = (
                alert.to_dict()
                if (alert is not None and not alert.dismissed)
                else {
                    "id": "missing_gemini_key",
                    "severity": "warning",
                    "code": "missing_key",
                    "title": "Gemini API Key Not Set",
                    "message": (
                        "Enter your free Google AI Studio Gemini API key to activate AI video editing. "
                        "It will be saved automatically to your local .env file."
                    ),
                    "key_slot": "gemini_api_key",
                    "model": None,
                    "timestamp": _utc_now_iso(),
                    "dismissed": False,
                }
            )
        elif alert is not None and not alert.dismissed:
            status = "quota_warning" if alert.severity == "warning" else "error"
            active_alert_dict = alert.to_dict()
        elif last_ver_ok is True:
            status = "ok"
            active_alert_dict = None
        else:
            status = "configured"
            active_alert_dict = None

        return {
            "status": status,
            "ai_provider": settings.ai_provider,
            "env_file_exists": target_env.is_file(),
            "env_file_name": target_env.name,
            "gemini_configured": has_gemini,
            "gemini_key_mode": key_mode,
            "keys": {
                "gemini_api_key": {
                    "configured": bool(raw_primary or raw_free),
                    "masked": mask_secret(raw_primary or raw_free),
                },
                "gemini_paid_api_key": {
                    "configured": bool(raw_paid),
                    "masked": mask_secret(raw_paid),
                },
                "pexels_api_key": {
                    "configured": bool(raw_pexels),
                    "masked": mask_secret(raw_pexels),
                },
                "pixabay_api_key": {
                    "configured": bool(raw_pixabay),
                    "masked": mask_secret(raw_pixabay),
                },
            },
            "last_verified_ok": last_ver_ok,
            "last_verified_at": last_ver_at,
            "last_success_at": last_ok_at,
            "last_error_at": last_err_at,
            "active_alert": active_alert_dict,
        }


api_health_tracker = ApiHealthTracker()


def save_and_verify_api_keys(
    *,
    gemini_api_key: str | None = None,
    gemini_paid_api_key: str | None = None,
    pexels_api_key: str | None = None,
    pixabay_api_key: str | None = None,
    ai_provider: str | None = None,
    clear_gemini_paid_api_key: bool = False,
    clear_pexels_api_key: bool = False,
    clear_pixabay_api_key: bool = False,
    verify: bool = True,
    save_if_unverified: bool = False,
    env_path: Path | None = None,
) -> dict[str, Any]:
    """Validate (when `verify=True`) and persist entered API keys into `.env` atomically.

    - Any field passed as `None` (or omitted) keeps its existing saved value untouched.
    - If `verify=True` and a newly entered Gemini key is invalid/rejected (`invalid_key` or `permission_denied`),
      the key is NOT saved unless `save_if_unverified=True`, and an active error notification is raised.
    - Automatically switches `AI_PROVIDER=gemini` when a valid Gemini key is saved and provider was `mock`/unset.
    """
    settings = get_settings()
    verification_results: dict[str, dict[str, Any]] = {}
    updates: dict[str, str] = {}

    new_primary = _clean_secret(gemini_api_key) if gemini_api_key is not None else None
    new_paid = _clean_secret(gemini_paid_api_key) if gemini_paid_api_key is not None else None
    new_pexels = _clean_secret(pexels_api_key) if pexels_api_key is not None else None
    new_pixabay = _clean_secret(pixabay_api_key) if pixabay_api_key is not None else None

    blocking_error: dict[str, Any] | None = None

    if verify:
        if new_primary:
            res_p = verify_gemini_api_key(new_primary)
            verification_results["gemini_api_key"] = res_p
            if not res_p["ok"]:
                api_health_tracker.record_verification_result(res_p, key_slot="gemini_api_key")
                if res_p["code"] in ("invalid_key", "permission_denied") and not save_if_unverified:
                    blocking_error = res_p
            else:
                api_health_tracker.record_verification_result(res_p, key_slot="gemini_api_key")

        if new_paid and blocking_error is None:
            res_paid = verify_gemini_api_key(new_paid)
            verification_results["gemini_paid_api_key"] = res_paid
            if not res_paid["ok"]:
                api_health_tracker.record_verification_result(res_paid, key_slot="gemini_paid_api_key")
                if res_paid["code"] in ("invalid_key", "permission_denied") and not save_if_unverified:
                    blocking_error = res_paid
            else:
                api_health_tracker.record_verification_result(res_paid, key_slot="gemini_paid_api_key")

        if new_pexels and blocking_error is None:
            res_px = verify_pexels_api_key(new_pexels)
            verification_results["pexels_api_key"] = res_px
            if not res_px["ok"] and res_px["code"] == "invalid_key" and not save_if_unverified:
                blocking_error = res_px

    if blocking_error is not None:
        return {
            "saved": False,
            "verified": False,
            "message": blocking_error.get("message") or "API key verification failed — not saved.",
            "verification_results": verification_results,
            "status": api_health_tracker.snapshot(env_path=env_path),
        }

    if new_primary:
        updates["GEMINI_API_KEY"] = new_primary
    if clear_gemini_paid_api_key:
        updates["GEMINI_PAID_API_KEY"] = ""
    elif new_paid:
        updates["GEMINI_PAID_API_KEY"] = new_paid
    if clear_pexels_api_key:
        updates["PEXELS_API_KEY"] = ""
    elif new_pexels:
        updates["PEXELS_API_KEY"] = new_pexels
    if clear_pixabay_api_key:
        updates["PIXABAY_API_KEY"] = ""
    elif new_pixabay:
        updates["PIXABAY_API_KEY"] = new_pixabay

    # Auto-activate `AI_PROVIDER=gemini` when user saves a Gemini key on a fresh setup
    if ai_provider is not None and ai_provider.strip().lower() in ("gemini", "ollama", "mock"):
        updates["AI_PROVIDER"] = ai_provider.strip().lower()
    elif (new_primary or new_paid) and (settings.ai_provider or "").strip().lower() in ("", "mock"):
        updates["AI_PROVIDER"] = "gemini"

    if updates:
        update_env_file(updates, env_path=env_path)

    # Clear cooldown cache for Free Tier when user rotates keys
    if new_primary or new_paid or clear_gemini_paid_api_key:
        try:
            from app.ai.gemini_provider import clear_free_tier_cooldowns

            clear_free_tier_cooldowns()
        except Exception:  # noqa: BLE001
            pass

    all_checked_ok = bool(verification_results) and all(v.get("ok") for v in verification_results.values())
    if all_checked_ok:
        msg = "API key verified and saved to .env — ready to use immediately!"
    elif verification_results:
        first_warn = next((v for v in verification_results.values() if not v.get("ok")), {})
        msg = f"Saved to .env, but check warning: {first_warn.get('message') or 'verification warning'}"
    elif updates:
        msg = "API settings saved to .env."
    else:
        msg = "No changes were entered; existing saved API keys were kept."

    return {
        "saved": bool(updates),
        "verified": all_checked_ok if verification_results else None,
        "message": msg,
        "verification_results": verification_results,
        "status": api_health_tracker.snapshot(env_path=env_path),
    }


def test_saved_api_keys(*, env_path: Path | None = None) -> dict[str, Any]:
    """Verify currently saved `.env` Gemini key(s) live and update notification state."""
    settings = get_settings()
    free_k, paid_k = settings.resolved_gemini_keys
    results: dict[str, dict[str, Any]] = {}

    if not free_k and not paid_k:
        rec = api_health_tracker.record_missing_key()
        return {
            "ok": False,
            "message": rec.message,
            "results": {},
            "status": api_health_tracker.snapshot(env_path=env_path),
        }

    overall_ok = True
    if free_k:
        r_free = verify_gemini_api_key(free_k)
        results["gemini_free_or_primary"] = r_free
        if not r_free["ok"]:
            overall_ok = False
    if paid_k:
        r_paid = verify_gemini_api_key(paid_k)
        results["gemini_paid_or_primary"] = r_paid
        if not r_paid["ok"]:
            overall_ok = False

    # If at least one key works when dual-key is configured, report ok (or surface the broken slot warning)
    any_ok = any(r.get("ok") for r in results.values())
    if overall_ok:
        api_health_tracker.record_verification_result(
            {"ok": True, "code": "ok", "title": "Gemini API Connected", "message": "All configured Gemini API keys are working."},
            key_slot="gemini_api_key",
        )
        msg = "All configured Gemini API keys are active and working!"
    elif any_ok:
        bad_slot, bad_res = next((k, v) for k, v in results.items() if not v.get("ok"))
        api_health_tracker.record_verification_result(bad_res, key_slot=bad_slot)
        msg = f"One key works, but {bad_slot} failed: {bad_res.get('message')}"
    else:
        first_bad = next(iter(results.values()))
        api_health_tracker.record_verification_result(first_bad, key_slot="gemini_api_key")
        msg = str(first_bad.get("message") or "Gemini API key verification failed.")

    return {
        "ok": overall_ok,
        "message": msg,
        "results": results,
        "status": api_health_tracker.snapshot(env_path=env_path),
    }
