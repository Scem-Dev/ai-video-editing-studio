"""Factory for resolving the active AIProvider from settings."""

from __future__ import annotations

from app.ai.base import AIProvider
from app.ai.gemini_provider import GeminiAIProvider
from app.ai.mock_provider import MockAIProvider
from app.ai.ollama_provider import OllamaAIProvider
from app.config import get_settings


def get_ai_provider(override: str | None = None) -> AIProvider:
    settings = get_settings()
    choice = (override or settings.ai_provider or "mock").strip().lower()
    if choice == "gemini":
        return GeminiAIProvider()
    if choice == "ollama":
        return OllamaAIProvider()
    if choice == "mock":
        return MockAIProvider()
    raise ValueError(f"Unsupported AI_PROVIDER '{choice}'. Expected 'gemini', 'ollama', or 'mock'.")
