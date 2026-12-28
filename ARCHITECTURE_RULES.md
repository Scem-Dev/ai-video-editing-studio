# Architecture & AI-Maintenance Rules — AI-Driven Automatic Video Editing Studio

> **Purpose:** This document is the canonical engineering contract for both human developers and future AI coding sessions. Follow every invariant below before adding new effects, AI agents, schemas, or renderers so existing pipelines never break.

---

## 1. Golden Invariants (Never Break These)

1. **Zero-Touch Effect Discovery:**
   - Every visual/audio/3D effect MUST live in its own directory under `/effects_registry/<effect_id>/`.
   - Each folder MUST contain a valid `manifest.json` conforming to `EffectManifestSchema` (`backend/app/schemas/effect_manifest.py`) plus its renderer implementation (`renderer.py` for `ffmpeg_cv` / `audio_fx` or `Component.tsx` for `remotion_2d` / `remotion_3d`, optionally both when a headless FFmpeg fallback is provided).
   - Adding a new effect folder MUST require **zero edits** to core orchestration, AI agent prompt templates, or backend routers.
   - The backend auto-discovers all manifests at runtime via `backend/app/services/effect_registry.py` and exposes them in Two-Tier format to AI agents (Tier 1 compact index for Storyboarding; Tier 2 full JSON Schema for Creative Direction & validation).
   - The Remotion renderer auto-registers all `Component.tsx` plugins via `renderer/scripts/sync-registry.mjs`.

2. **Immutable Versioned Artifacts:**
   - Every stage writes immutable JSON files to `storage/projects/{project_id}/artifacts/` and media files to `storage/projects/{project_id}/renders/`:
     - `transcript_v{n}.json` (Stage 2)
     - `script_proposal_v{n}.json` (Stage 2)
     - `approved_script_v{n}.json` (Stage 2 Human Gate)
     - `master_cut_v{n}.json` (Stage 3 Deterministic EDL)
     - `stitched_transcript_v{n}.json` (Stage 3 Remapped Word Timestamps)
     - `visual_analysis_v{n}.json` (Stage 3.5 Subject Tracking, Face Boxes, Matting Masks, Safe Zones)
     - `storyboard_v{n}.json` (Stage 4A Beat Sheet)
     - `composition_v{n}.json` (Stage 4B & Stage 5 Timeline Composition)
     - `qa_report_v{n}.json` (Stage 5 QA Critic Report + RFC 6902 Patches)
   - NEVER overwrite an existing `v{n}` artifact or render file. Always increment to `v{n+1}` and register it in SQLite `artifact_versions` so any stage can be re-run or rolled back independently.
   - NEVER modify or overwrite original uploaded files in `storage/projects/{project_id}/raw/`.

3. **Strict Schema Enforcement (Pydantic v2 + Zod):**
   - Every AI agent output MUST be validated against its Pydantic v2 schema (`backend/app/schemas/`).
   - Every `CompositionEvent.parameters` payload MUST be validated dynamically against the referenced effect's `manifest.json` `parameters_schema` (JSON Schema Draft 2020-12).
   - All AI calls go through `AIProvider.generate_structured(...)` or `AIProvider.analyze_video_structured(...)`, which implement automatic retry-on-validation-error (default up to 3 attempts, feeding exact validation errors back to the model).
   - Frontend types and Zod validators (`frontend/src/lib/schemas.ts`) MUST mirror backend Pydantic schemas.

4. **Safe Media & Cross-Platform Subprocess Handling:**
   - NEVER use `shell=True` with FFmpeg/ffprobe/Node commands. Always pass argument lists via `backend/app/core/ffmpeg_utils.py`.
   - Normalize Windows file paths (`as_posix()` + filter escaping) whenever embedding paths inside FFmpeg `filter_complex` expressions.
   - NEVER hardcode API keys or secrets. All credentials (`GEMINI_API_KEY`, `PEXELS_API_KEY`, `PIXABAY_API_KEY`) MUST be loaded via `backend/app/config.py` from `.env`.

5. **Swappable Interfaces:**
   - AI models MUST be accessed strictly through `AIProvider` (`backend/app/ai/base.py`). Default production implementation: `GeminiAIProvider` using `google-genai` SDK (`client.files.upload` + `client.interactions.create`). Automated tests use `MockAIProvider`.
   - Background tasks MUST be dispatched strictly through `TaskQueue` (`backend/app/core/queue.py`). Default local implementation: `LocalAsyncTaskQueue` backed by SQLite + SSE progress streams.

---

## 2. Timeline & Composition JSON Schemas

### 2.1 `MasterCutEDL` (`master_cut_v{n}.json`)
- Deterministic mapping from `source_asset_id` (`source_in_sec` -> `source_out_sec`) to stitched timeline (`timeline_in_sec` -> `timeline_out_sec`).
- Audio invariants: `crossfade_ms` in `[0, 100]` (default `20`), `target_lufs` default `-14.0`, `true_peak_db` default `-1.5`.
- Timeline invariant for clip `i > 0`:
  `clips[i].timeline_in_sec == clips[i-1].timeline_out_sec - (crossfade_ms / 1000.0)` (clamped >= 0).

### 2.2 `VisualAnalysis` (`visual_analysis_v{n}.json`)
- Sampled per-timestamp spatial telemetry from the stitched A-roll:
  - `frames[]`: `timestamp_sec`, `face_box_norm` (`[x, y, w, h]`), `eye_line_y_norm`, `subject_box_norm`, `subject_center_norm` (`[cx, cy]`), `safe_zones` (scored `left_third`, `right_third`, `top_band`, `lower_third`), `motion_energy`, `dominant_colors`.
  - `has_subject_mask`: boolean + path to cached alpha matte video/sequence when generated for depth-layered effects (`backdrop_word`, `frame_break`, `vertigo`, `shadow_puppet`, `paper_cut`, `green_screen`).

### 2.3 `Storyboard` (`storyboard_v{n}.json`)
- Narrative beat sheet generated from `{previous_words, spoken_words, upcoming_words}` + `visual_analysis_v{n}.json` + A-roll keyframes + Tier-1 Effects Index.
- Each beat defines `start_sec`, `end_sec`, `creative_intent`, `planned_effects[]` (with `trigger_word`, `anticipation_ms`, and `placement`), `planned_sfx[]`, and `music_mood`.

### 2.4 `Composition` (`composition_v{n}.json`)
- `schema_version`: `"1.0"`
- `composition_version`: monotonically increasing integer (`1`, `2`, ...)
- `parent_version`: `null` or previous version integer
- `audio_mix`: `music_track_id`, `music_base_db`, `duck_under_speech_db`, `sfx_events[]`
- `events[]`: each event MUST contain:
  - `event_id` (unique string)
  - `effect_id` (must exist in discovered `/effects_registry/`)
  - `track` (`video_fx` | `b_roll` | `behind_subject` | `motion_graphics` | `3d_objects` | `captions` | `transition` | `audio_sfx`)
  - `start_sec`, `end_sec` (`0 <= start_sec < end_sec <= total_duration_sec`)
  - `position`: `{ anchor, x_norm, y_norm, scale, rotation_deg }`
  - `parameters`: validated dynamically against `effects_registry/<effect_id>/manifest.json -> parameters_schema`
  - `justification`: human-readable creative rationale

### 2.5 `QACritiqueReport` (`qa_report_v{n}.json`)
- Evaluates actual rendered `final_v{n}.mp4` across:
  - `visual_obstruction` (0–10)
  - `timing_sync` (0–10)
  - `pacing_fatigue` (0–10)
  - `audio_balance` (0–10)
  - `overall` (0–10)
- Emits timestamped `issues[]` and RFC 6902 `patches[]` targeting `composition_v{n}.json`.
- Auto-Refine loop MUST cap iterations at `max_auto_refine_iterations` (default `2`, hard upper limit `5`).

---

## 3. Effect Plugin Interface Specification

To add a brand-new effect to the studio:

1. Create `/effects_registry/<your_effect_id>/manifest.json`:
   ```json
   {
     "id": "your_effect_id",
     "version": "1.0.0",
     "name": "Human Readable Name",
     "category": "typography | camera | ui_graphic | 3d_object | matting_depth | stylistic | b_roll | transition | audio",
     "engine": "ffmpeg_cv | remotion_2d | remotion_3d | audio_fx",
     "default_track": "motion_graphics",
     "ai_summary": "One-sentence Tier-1 summary of when to use this effect.",
     "ai_usage_guidelines": "Detailed Tier-2 instructions on timing, phrasing triggers, and avoiding visual clutter.",
     "tags": ["emphasis", "callout"],
     "visual_requirements": {
       "requires_face_track": false,
       "requires_subject_mask": false,
       "prefers_negative_space": true,
       "supports_3d": false
     },
     "recommended_sfx": ["whoosh_soft"],
     "constraints": {
       "min_duration_sec": 0.5,
       "max_duration_sec": 10.0,
       "mutually_exclusive_categories": []
     },
     "parameters_schema": {
       "type": "object",
       "properties": {},
       "required": []
     },
     "preview_metadata": {
       "accent_color": "#6366f1",
       "icon": "sparkles"
     }
   }
   ```
2. Implement the renderer entrypoint matching `engine`:
   - **`ffmpeg_cv`**: Add `renderer.py` exporting `build_filter_spec(event, context) -> FFmpegEffectSpec` (or `render_cv_clip(event, context) -> Path` for OpenCV/MediaPipe frame passes).
   - **`remotion_2d` / `remotion_3d`**: Add `Component.tsx` exporting default React component `({ event, visualAnalysis, fps, width, height }) => JSX.Element`. Run `npm run sync-registry` inside `renderer/` (also runs automatically before render). Optionally include `renderer.py` as a headless FFmpeg fallback.
3. Run `pytest backend/tests/test_effect_registry.py` to verify discovery and schema compliance.

---

## 4. AI Agent Prompt Contracts

All system prompts live in `backend/app/ai/prompts/`:
- **`script_director.md` (Stage 2):** Receives word-level `transcript_v{n}.json`. Must detect false starts, stumbles, filler words, awkward pauses, group repeated takes under `take_group_id`, rank them `1..N`, and preserve exact source word timestamps (never invent timestamps).
- **`storyboard_agent.md` (Stage 4A):** Receives `stitched_transcript_v{n}.json` (sliding window of spoken + upcoming words), `visual_analysis_v{n}.json`, sampled A-roll video/keyframes, and the **Tier-1 Effects Index**. Outputs `storyboard_v{n}.json` with beat timing, anticipation offsets, and spatial placement intent.
- **`creative_director.md` (Stage 4B):** Receives approved `storyboard_v{n}.json`, A-roll video/transcript, `visual_analysis_v{n}.json`, available B-roll/3D/SFX assets, and **Tier-2 Full Manifest Schemas** for selected effects. Outputs strictly valid `composition_v{n}.json`.
- **`qa_critic.md` (Stage 5):** Receives rendered `final_v{n}.mp4`, `composition_v{n}.json`, and `stitched_transcript_v{n}.json`. Outputs `qa_report_v{n}.json` with rubric scores, timestamped issues, and valid RFC 6902 JSON Patch operations. Never patch outside `CompositionSchema` or invent unregistered `effect_id`s.
