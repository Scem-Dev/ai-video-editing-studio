---
trigger: always_on
description: "Canonical invariants for the AI-Driven Automatic Video Editing Studio"
---

@[Architecture Rules](../../ARCHITECTURE_RULES.md)

## Additional Implementation Guardrails
- Before creating any new effect under `/effects_registry/`, inspect existing effect folders first and extend/reuse them (e.g., `backdrop_word`, `frame_break`) instead of creating duplicates.
- Every new `remotion_2d` or `remotion_3d` plugin MUST also include a headless Python `renderer.py` fallback so text/graphics render reliably on Windows even without headless Chrome.
- After adding or modifying any Remotion plugin, run `npm run sync-registry` inside `renderer/` and `pytest tests/test_effect_registry.py` inside `backend/`.
- Mirror every Pydantic v2 schema change in `frontend/src/lib/schemas.ts` using Zod.
- **Gemini Model Floor Policy (Strict):** NEVER use `-lite` models (e.g. `*-flash-lite`) or any Gemini model version below `3.8` (e.g. `2.0`, `2.5`, `3.0`, `3.1`, `3.5`, `3.6`) as defaults, overrides, or fallbacks. Always use `gemini-3.8-flash` or higher (`gemini-4-*`). `Settings` in `backend/app/config.py` enforces this via `enforce_min_gemini_38_non_lite`.
