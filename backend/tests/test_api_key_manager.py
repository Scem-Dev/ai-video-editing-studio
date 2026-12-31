"""Tests for in-app `.env` API key persistence, live validation, and failure notification alerts."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.config import get_settings
from app.core import api_key_manager as akm
from app.main import app


@pytest.fixture(autouse=True)
def _reset_tracker() -> None:
    akm.api_health_tracker.reset_for_tests()
    yield
    akm.api_health_tracker.reset_for_tests()
    get_settings.cache_clear()


def test_update_env_file_bootstraps_from_example_and_preserves_existing(tmp_path: Path) -> None:
    """First-run GitHub install without `.env` copies `.env.example`, writes new key, and preserves comments."""
    example = tmp_path / ".env.example"
    example.write_text(
        "# Studio config\nAI_PROVIDER=mock\nGEMINI_API_KEY=your_gemini_api_key_here\nPEXELS_API_KEY=\n",
        encoding="utf-8",
    )
    env_file = tmp_path / ".env"
    assert not env_file.exists()

    akm.update_env_file(
        {"GEMINI_API_KEY": "AIzaTestKey1234567890", "AI_PROVIDER": "gemini"},
        env_path=env_file,
        example_path=example,
    )
    text1 = env_file.read_text(encoding="utf-8")
    assert "# Studio config" in text1
    assert "AI_PROVIDER=gemini" in text1
    assert "GEMINI_API_KEY=AIzaTestKey1234567890" in text1

    # Subsequent update to PEXELS_API_KEY must NOT overwrite GEMINI_API_KEY
    akm.update_env_file({"PEXELS_API_KEY": "px_secret_9999"}, env_path=env_file, example_path=example)
    text2 = env_file.read_text(encoding="utf-8")
    assert "GEMINI_API_KEY=AIzaTestKey1234567890" in text2
    assert "PEXELS_API_KEY=px_secret_9999" in text2


def test_mask_secret_and_error_classification() -> None:
    assert akm.mask_secret("your_gemini_api_key_here") is None
    assert akm.mask_secret("") is None
    assert akm.mask_secret("AIzaSyABCDEF1234567890WXYZ") == "AIza••••WXYZ"

    code, title, _ = akm.classify_gemini_api_error("400 INVALID_ARGUMENT: API_KEY_INVALID")
    assert code == "invalid_key"
    assert "Invalid" in title

    code_q, _, _ = akm.classify_gemini_api_error("429 RESOURCE_EXHAUSTED: Rate limit exceeded")
    assert code_q == "quota_exceeded"

    code_n, _, _ = akm.classify_gemini_api_error("httpx.ConnectError: getaddrinfo failed")
    assert code_n == "network_error"


def test_save_blocks_invalid_key_and_raises_notification_until_valid_saved(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text("AI_PROVIDER=mock\nGEMINI_API_KEY=your_gemini_api_key_here\n", encoding="utf-8")

    def fake_verify(key: str, *, timeout_sec: float = 12.0) -> dict:
        if key == "AIzaValidKey9999":
            return {"ok": True, "code": "ok", "title": "Gemini API Connected", "message": "Verified!"}
        return {
            "ok": False,
            "code": "invalid_key",
            "title": "Gemini API Key Invalid",
            "message": "Your Gemini API key was rejected by Google.",
        }

    monkeypatch.setattr(akm, "verify_gemini_api_key", fake_verify)
    monkeypatch.setenv("GEMINI_API_KEY", "your_gemini_api_key_here")
    monkeypatch.setenv("GEMINI_FREE_API_KEY", "")
    monkeypatch.setenv("GEMINI_PAID_API_KEY", "")
    monkeypatch.setenv("AI_PROVIDER", "mock")
    get_settings.cache_clear()

    # 1. Invalid key must NOT be saved and must raise an active error alert
    bad_res = akm.save_and_verify_api_keys(gemini_api_key="AIzaBadKey0000", verify=True, env_path=env_file)
    assert bad_res["saved"] is False
    assert bad_res["verified"] is False
    assert "GEMINI_API_KEY=your_gemini_api_key_here" in env_file.read_text(encoding="utf-8")
    assert bad_res["status"]["active_alert"] is not None
    assert bad_res["status"]["active_alert"]["code"] == "invalid_key"

    # 2. Valid key saves to `.env`, switches AI_PROVIDER -> gemini, and clears error alert
    ok_res = akm.save_and_verify_api_keys(gemini_api_key="AIzaValidKey9999", verify=True, env_path=env_file)
    assert ok_res["saved"] is True
    assert ok_res["verified"] is True
    saved_txt = env_file.read_text(encoding="utf-8")
    assert "GEMINI_API_KEY=AIzaValidKey9999" in saved_txt
    assert "AI_PROVIDER=gemini" in saved_txt


def test_runtime_failure_notification_and_recovery() -> None:
    rec = akm.api_health_tracker.record_api_failure("401 UNAUTHENTICATED: invalid api key", model="gemini-3.8-flash")
    assert rec.code == "invalid_key"
    assert rec.severity == "error"

    akm.api_health_tracker.dismiss_alert()
    # Dismissed alert stays suppressed until next failure
    assert akm.api_health_tracker._active_alert is not None
    assert akm.api_health_tracker._active_alert.dismissed is True

    # Success clears alert completely
    akm.api_health_tracker.record_api_success()
    assert akm.api_health_tracker._active_alert is None


def test_health_api_keys_endpoints(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text("AI_PROVIDER=gemini\nGEMINI_API_KEY=AIzaLiveTestKey1234\n", encoding="utf-8")
    monkeypatch.setenv("GEMINI_API_KEY", "AIzaLiveTestKey1234")
    monkeypatch.setenv("GEMINI_FREE_API_KEY", "")
    monkeypatch.setenv("GEMINI_PAID_API_KEY", "")
    monkeypatch.setenv("AI_PROVIDER", "gemini")
    get_settings.cache_clear()

    monkeypatch.setattr(
        akm,
        "verify_gemini_api_key",
        lambda k, timeout_sec=12.0: {"ok": True, "code": "ok", "title": "Connected", "message": "OK"},
    )

    client = TestClient(app)

    r_get = client.get("/api/health/api-keys")
    assert r_get.status_code == 200
    body = r_get.json()
    assert body["gemini_configured"] is True
    assert body["keys"]["gemini_api_key"]["masked"] == "AIza••••1234"
    # Raw key MUST NEVER appear in JSON response
    assert "AIzaLiveTestKey1234" not in r_get.text

    r_test = client.post("/api/health/api-keys/test")
    assert r_test.status_code == 200
    assert r_test.json()["ok"] is True
    assert r_test.json()["status"]["status"] == "ok"


def test_server_disconnected_retries_with_fresh_client_and_classifies_as_network_warning(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`Server disconnected without sending a response.` must retry on a fresh HTTP client and never crash immediately."""
    import httpx
    from app.ai import gemini_provider as gp

    code, _, _ = akm.classify_gemini_api_error(httpx.RemoteProtocolError("Server disconnected without sending a response."))
    assert code == "network_error"

    monkeypatch.setenv("GEMINI_API_KEY", "AIzaRetryKey12345")
    monkeypatch.setenv("GEMINI_FREE_API_KEY", "")
    monkeypatch.setenv("GEMINI_PAID_API_KEY", "")
    get_settings.cache_clear()

    created_clients: list[object] = []

    def fake_make_client(key: str) -> object:
        obj = object()
        created_clients.append(obj)
        return obj

    monkeypatch.setattr(gp, "_make_genai_client", fake_make_client)
    monkeypatch.setattr(gp.time, "sleep", lambda _s: None)

    calls = {"n": 0}

    def flaky_fn(client: object, tier: str) -> str:
        calls["n"] += 1
        if calls["n"] == 1:
            raise httpx.RemoteProtocolError("Server disconnected without sending a response.")
        return "recovered_ok"

    res, tier = gp.run_genai_with_free_then_paid("gemini-3.8-flash", flaky_fn)
    assert res == "recovered_ok"
    assert calls["n"] == 2
    # Must have constructed a brand-new client on retry (not reused the dead socket!)
    assert len(created_clients) == 2
    assert created_clients[0] is not created_clients[1]
