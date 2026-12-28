# Workspace AI-Maintenance Rules (ai-video-studio)

Always read `ARCHITECTURE_RULES.md` at the repository root before modifying schemas, effects, renderers, or AI agents.

## Mandatory Rules
1. **Zero-Touch Effects:** Never hardcode effect IDs, parameters, or prompts into core backend or Remotion files. Every effect MUST be a self-contained folder under `/effects_registry/<effect_id>/` containing `manifest.json` + `renderer.py` and/or `Component.tsx`.
2. **Immutable Versioned Artifacts:** Never overwrite `*_v{n}.json` or `*_v{n}.mp4` in `storage/projects/{project_id}/`. Always create `v{n+1}` and register it in SQLite `artifact_versions`. Never mutate `raw/` uploads.
3. **Strict Schemas & Retry:** All AI outputs MUST pass Pydantic v2 validation via `AIProvider` (with automatic retry on validation error), and all composition events MUST pass dynamic JSON Schema validation against their effect `manifest.json`. Keep `frontend/src/lib/schemas.ts` (Zod) synchronized with `backend/app/schemas/` (Pydantic).
4. **Safe Windows Subprocesses:** Never invoke FFmpeg/ffprobe/Node with `shell=True`. Use `backend/app/core/ffmpeg_utils.py` and normalized POSIX-style paths in filtergraphs.
5. **Secrets:** Never hardcode API keys. Use `.env` (documented in `.env.example`) loaded via `backend/app/config.py`.
6. **Verify Every Change:** After modifying schemas, registry, or renderers, run `pytest backend/tests/` and verify frontend/renderer TypeScript builds.
