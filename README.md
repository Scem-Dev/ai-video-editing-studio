# AI-Driven Automatic Video Editing Studio

A local-first, full-stack AI video editing studio that transforms raw A-roll footage, external audio, and local B-roll/meme folders into polished, broadcast-ready horizontal (`16:9`) or vertical (`9:16`) videos. Built with **FastAPI**, **Next.js 15**, **Remotion + Three.js**, **FFmpeg/OpenCV**, **Faster-Whisper**, **Google Gemini (`google-genai`)**, and optional **Local GPU LLMs (Ollama)**.

Supports both a **5-stage human-in-the-loop editing studio** (with immutable versioned artifacts at every step) and a **1-Click Full Autopilot** mode with `720p` draft-first approval, `1080p`/`4K` master rendering, multi-short batching, and non-destructive **DaVinci Resolve (FCPXML + ProRes 4444 Alpha + `.cube` 3D LUT)** export.

---

## Key Capabilities

- **5-Stage Human-in-the-Loop Pipeline + 1-Click Autopilot**
  - Run each stage interactively with manual review and AI copilot refinements, or run end-to-end **Full Autopilot** with crash-resumable checkpoints, `720p` preview approval gates, and selective `1080p`/`4K` HQ rendering.
- **Zero-Touch Plugin Registry (`175` Built-In Effects + Trend Skill Forge)**
  - Every effect lives under `effects_registry/<effect_id>/` with a strict JSON Schema `manifest.json` and renderer (`renderer.py` and/or Remotion `Component.tsx`), including `kinetic_depth_prism`, `liquid_glass_morph`, `reel_kinetic_collage`, and `cold_viewer_context_banner`.
  - Auto-discovered at runtime by the backend and Remotion (`sync-registry.mjs`) with **Two-Tier AI exposure** (Tier-1 compact index for Storyboarding; Tier-2 full parameter schemas for Creative Direction & validation).
  - Includes an automated **Trend Skill Forge** (`trend_skill_forge.py`) that synthesizes and 3-stage sandbox-verifies new zero-touch effect plugins with automatic rollback on failure.
- **Cold-Viewer Context & Cloned-Voice Intro Bridges**
  - Detects Shorts whose opening lacks context for first-time viewers (`ColdViewerContextCard.tsx`) and adds either a zero-runtime opening story header (`cold_viewer_context_banner`) or a 3-second opening voiceover bridge in the speaker's own voice (`voice_bridge_service.py` via `gemini-3.8-flash-tts` or quick mic recording).
- **Hybrid Local GPU Creative Engine & Hardware Auto-Adaptation**
  - Automatically profiles host CPU, RAM, NVIDIA GPU/VRAM, `h264_nvenc`, CUDA Faster-Whisper, and Ollama local models (`hardware_profile.py`, `vram_scheduler.py`, `HardwareCreativeEnginePanel.tsx`).
  - Pairs Gemini Cloud Direction with local GPU LLMs (Ollama) at `$0` API cost and rotates across **10 Aesthetic DNA Worlds** (`hybrid_creative_copilot.py`) to eliminate repetitive visuals across consecutive videos.
- **Non-Destructive DaVinci Resolve Master Export**
  - Exports a complete editable package: multi-track **FCPXML 1.10**, `.srt` subtitles, original camera footage links, B-roll & AI visuals, individual **Apple ProRes 4444 transparent `.mov`** motion graphics overlays, separated voice/SFX/music `.wav` stems, and mathematically sampled **33×33×33 `.cube` 3D LUTs**.
- **Spatial Awareness & Depth-Layered Compositing**
  - Samples face bounding boxes, eye-line height, subject matting masks, negative-space safe zones, motion energy, and dominant colors so text, callouts, and behind-subject graphics never obstruct the speaker.
- **Studio Asset, In-App Key Management & Cost Telemetry**
  - **In-App API Key Manager** (`ApiKeyManager.tsx`, `api_key_manager.py`): save, test, and rotate Gemini (primary, Free, Paid) and stock keys directly in the UI with masked previews and live error banners—no manual `.env` editing needed.
  - **3-Folder Self-Contained Vault** with automatic **external drive letter remapping** (`drive_resolver.py`), **Brand Profiles**, **Faces Directory**, **Vector Vault**, **15-Video Graphic Diversity Rotation**, **Stage-Mic & Expo Crowd Broadcast Audio Enhancement**, and **Multilingual Support**.
  - **Dual-Key Gemini Failover** (Free → Paid tier auto-failover), strict **Gemini ≥ 3.8 non-lite model floor**, live **SSE API Cost Streaming** with spend caps, and hardware-calibrated **Job ETA Estimation** (`eta_estimator.py`).
- **Offline Mock Mode & Immutable Versioning**
  - Swap `AI_PROVIDER=mock` (or `AI_PROVIDER=ollama` for local GPU) to run pipelines and automated tests without consuming cloud quota. Every stage writes versioned artifacts (`v1`, `v2`, …) and never mutates original uploaded footage.

---

## Editing Pipeline Architecture

```mermaid
flowchart LR
    S1["Stage 1<br/>Upload, Vault & Audio Sync"]
    S2["Stage 2<br/>Transcribe & Script Director<br/>(Human Approval Gate)"]
    S3["Stage 3 & 3.5<br/>Deterministic EDL Stitch<br/>+ Spatial Visual Analysis"]
    S4A["Stage 4A<br/>AI Storyboard<br/>(Tier-1 Effect Index)"]
    S4B["Stage 4B<br/>Creative Director<br/>(Tier-2 Full Schemas)"]
    S5["Stage 5<br/>Hybrid Render + AI QA Critic<br/>(RFC 6902 Auto-Refine)"]
    EXP["Delivery<br/>MP4 (720p/1080p/4K)<br/>+ DaVinci Resolve FCPXML"]

    S1 --> S2 --> S3 --> S4A --> S4B --> S5 --> EXP
    S5 -. "QA Patches (capped)" .-> S4B
```

| Stage | Responsibility | Immutable Artifacts |
| --- | --- | --- |
| **Stage 1** | Multi-clip A-roll ingest, external folder vault streaming, external audio sync, audio enhancement presets (`stage_mic_hall`, etc.), B-roll & meme indexing | Raw media (untouched) + proxies |
| **Stage 2** | Word-level transcription (Gemini / Faster-Whisper), false-start/stumble/filler detection, repeated take grouping & ranking, multi-short planning, human approval | `transcript_v{n}.json`, `script_proposal_v{n}.json`, `approved_script_v{n}.json` |
| **Stage 3 & 3.5** | Deterministic EDL stitching with audio crossfades & loudness normalization (`-14.0 LUFS` / `-1.5 dBTP`), remapped word timestamps, face/subject/safe-zone/matting telemetry | `master_cut_v{n}.json`, `stitched_transcript_v{n}.json`, `visual_analysis_v{n}.json` |
| **Stage 4A** | Narrative beat sheet with trigger words, anticipation offsets, placement intent, SFX cues, and music mood | `storyboard_v{n}.json` |
| **Stage 4B** | Full multi-track timeline (`video_fx`, `b_roll`, `behind_subject`, `motion_graphics`, `3d_objects`, `captions`, `transition`, `audio_sfx`) validated against effect manifests | `composition_v{n}.json` |
| **Stage 5** | Hybrid rendering (Remotion 2D/3D + headless FFmpeg/OpenCV) + multimodal QA Critic scoring visual obstruction, timing sync, pacing fatigue, and audio balance with RFC 6902 patch loops | `qa_report_v{n}.json`, `final_v{n}.mp4` |

---

## Effects Registry (`175` Plugins)

All effects are auto-discovered from `effects_registry/<effect_id>/manifest.json`:

| Category | Count | Engine Breakdown |
| --- | ---: | --- |
| `ui_graphic` | 58 | **FFmpeg / OpenCV (`ffmpeg_cv`):** 121 |
| `stylistic` | 30 | **Remotion 2D (`remotion_2d`):** 39 |
| `typography` | 27 | **Remotion 3D / Three.js (`remotion_3d`):** 15 |
| `matting_depth` | 24 | |
| `3d_object` | 16 | |
| `camera` | 9 | |
| `transition` | 7 | |
| `b_roll` | 4 | |

> All `remotion_2d` and `remotion_3d` plugins also include headless Python `renderer.py` fallbacks so rendering works reliably on Windows even without headless Chrome (`RENDER_OVERLAY_BACKEND=auto | remotion | ffmpeg_fallback`).

---

## Tech Stack

- **Backend (`backend/`):** Python 3.11+, FastAPI, Uvicorn, Pydantic v2, SQLAlchemy + SQLite, `google-genai`, `faster-whisper`, OpenCV (`opencv-python-headless`), Pillow, NumPy, SciPy, `jsonschema`, FFmpeg/FFprobe, managed with `uv`.
- **Frontend (`frontend/`):** Next.js 15, React 19, TypeScript 5.7, Tailwind CSS v4, Zod, Lucide React.
- **Renderer (`renderer/`):** Remotion 4, React 18, Three.js, React Three Fiber (`@react-three/fiber`, `@remotion/three`).

---

## Prerequisites

Verify your environment with `python scripts/check_deps.py`:

- **Python** `>= 3.11`
- **`uv`** (recommended Python package manager)
- **Node.js** `>= 18` & **npm**
- **FFmpeg** and **FFprobe** on `PATH`

---

## Quick Start

### Option 1: Automated Setup with Antigravity (Recommended — Easiest)

Because this studio combines Python, Node.js, Remotion, FFmpeg, and optional GPU/CUDA/Ollama acceleration, the fastest and most reliable way to install it on any PC is using **Google Antigravity**:

1. **Install Antigravity** on your PC and download or clone this repository:
   ```bash
   git clone https://github.com/Scem-Dev/ai-video-editing-studio.git
   ```
2. **Open the `ai-video-editing-studio` folder in Antigravity.**
3. **Paste this setup prompt into Antigravity:**
   > *"Set up this project for my PC: check Python/Node/FFmpeg/GPU prerequisites, install backend/frontend/renderer dependencies, sync the Remotion effect registry, configure `.env`, verify the app boots cleanly, and create a one-click Desktop run icon so I can launch the app by double-clicking it."*
4. **Double-click the Desktop launcher icon** created for you—the Studio opens automatically at **http://127.0.0.1:3000**.

> **Tip for clean updates:** Keep PC-specific settings in `.env` and your launcher shortcut on your Desktop (outside the git repo) so future `git pull` updates stay conflict-free.

---

### Option 2: Manual Setup (CLI)

#### 1. Clone and configure environment

```bash
git clone https://github.com/Scem-Dev/ai-video-editing-studio.git
cd ai-video-editing-studio
cp .env.example .env
```

You can either enter your API keys right inside the **API Keys** panel once the app launches, or edit `.env` directly (project `.env` takes precedence over ambient shell variables):
- Set `AI_PROVIDER=gemini` and `GEMINI_API_KEY=...` for live Gemini editing (optionally add `GEMINI_FREE_API_KEY` + `GEMINI_PAID_API_KEY` for automatic Free → Paid quota failover),
- Set `AI_PROVIDER=ollama` to run with a local GPU LLM via Ollama, **or**
- Set `AI_PROVIDER=mock` to run offline without API quota.
- Optionally add `PEXELS_API_KEY` and/or `PIXABAY_API_KEY` for online stock B-roll (local stock folders work offline).

#### 2. Install dependencies

```bash
# Check system prerequisites
python scripts/check_deps.py

# Backend (Python / uv)
cd backend && uv sync && cd ..

# Frontend (Next.js)
cd frontend && npm install && cd ..

# Remotion Renderer (optional, for Remotion 2D/3D rendering & Studio preview)
cd renderer && npm install && npm run sync-registry && cd ..
```

#### 3. Start the Studio

**Windows (PowerShell):**
```powershell
# Recommended one-click launcher (starts backend venv + frontend, waits for readiness, opens browser):
powershell -ExecutionPolicy Bypass -File scripts/launch_studio.ps1

# Or dev runner with dependency checks:
powershell -ExecutionPolicy Bypass -File scripts/dev.ps1
powershell -ExecutionPolicy Bypass -File scripts/dev.ps1 -SkipChecks
```

**macOS / Linux:**
```bash
bash scripts/dev.sh
```

Or run services manually in separate terminals:
```bash
# Terminal 1 — FastAPI Backend (http://127.0.0.1:8000, docs at /docs)
cd backend && uv run uvicorn app.main:app --reload --reload-dir app --host 127.0.0.1 --port 8000

# Terminal 2 — Next.js Frontend (http://127.0.0.1:3000)
cd frontend && npm run dev
```

Open **http://127.0.0.1:3000** in your browser.

---

## How to Use the Studio

### 1. Configure API Keys (or Local GPU)
- Click **API Keys** in the top bar of the Studio to enter and test your **Gemini API key** (plus optional **Paid Fallback** key and Pexels/Pixabay keys). Keys are saved locally to `.env` (never committed to git) and take effect immediately without restarting.
- If you have an NVIDIA GPU with **Ollama** installed, check the **Hardware & Creative Engine** panel—the Studio automatically detects your GPU/VRAM, selects NVENC hardware encoding, and pairs your local LLM with Gemini for `$0` local creative polish passes.

### 2. Create a Project & Link Your 3 Vault Folders
Inside a project's **Setup & Folders** tab, pick up to three folders on your PC or external drive (original footage is **never modified or overwritten**):

| Folder | Required? | What to Put Inside | How the Studio Uses It |
| --- | --- | --- | --- |
| **Working Folder** *(Original Footage)* | **Yes** | Your raw A-roll camera clips for this shoot (and optional external mic audio) | Streams your clips directly without duplicating raw files to `C:`, stores project proxies/metadata alongside the shoot, and writes finished exports (`Final Edited`, `AI Check <20MB`, and optional DaVinci Resolve packages) inside it. Automatically remaps drive letters if you plug the external drive into a different USB port later. |
| **B-Roll Folder** | Optional | Your reusable library of product shots, cutaway clips, and local stock footage | Indexes clip metadata inside its own `_ai_studio_intel\` subfolder and automatically pulls matching B-roll across all projects offline—zero copying of raw files. |
| **Comedy / Meme Folder** | Optional *(Experimental — Not Yet Fully Tested)* | Short reaction clips or meme cutaways | Indexes into its own `_ai_studio_intel\` subfolder for comedic punctuation. **Note:** Meme-folder matching and timing have **not been fully tested yet**—leave this blank for the most predictable results, or test it experimentally. |

### 3. Tune Project Settings (Optional)
- **Audio Preset:** Pick `Stage Mic / Hall Broadcast` (default), `Expo / Event Voice Isolate` (removes PA & crowd noise while keeping light ambience), `Commercial Agency Broadcast Voice`, or `Studio Light Polish`—and audition a Before/After preview clip.
- **Brand & Style:** Add your Brand Profile, speaker/company context, subtitle style, editing intensity, aspect ratio (`9:16` vertical Shorts or `16:9` horizontal), and optional **Cold-Viewer Context / Cloned Voice Bridge**.

### 4. Run 1-Click Full Autopilot (or Use the 5-Stage Studio)
- **1-Click Full Autopilot (Fastest):** Generates `720p` draft previews first (with crash-resumable checkpoints and live ETA + INR cost tracking). Watch the drafts, check off the Shorts you love, and click **Render Approved in 1080p / 4K** (plus optional **DaVinci Resolve FCPXML** export).
- **5-Stage Human-in-the-Loop Studio:** Step through **Stage 1 (Ingest) → Stage 2 (Transcript, Script & Cold-Viewer Context Approval) → Stage 3 (Master Cut & Visual Analysis) → Stage 4 (Storyboard & Composition) → Stage 5 (Render & QA)** whenever you want manual creative control.

### 5. Need Help or Want to Customize? Ask Antigravity!
If you run into any issue, error message, slow render, or want to tweak how the app behaves on your PC, simply open this repo in **Antigravity** and ask directly—for example:
- *"My render failed on Stage 5—check the logs and fix it for my PC."*
- *"Check if my GPU and Ollama are being used properly, and optimize render speed."*
- *"I moved my Working Folder to a new drive and clips aren't loading—help me reconnect it."*
- *"Add a new custom title card effect to `effects_registry/` matching my brand colors."*

---

## Key Environment Variables

See [`.env.example`](.env.example) and [`backend/app/config.py`](backend/app/config.py) for all options:

| Variable | Default | Description |
| --- | --- | --- |
| `AI_PROVIDER` | `mock` / `gemini` | `gemini` (cloud `google-genai`), `ollama` (local GPU), or `mock` (offline/testing) |
| `GEMINI_API_KEY` | *(empty)* | Primary Google Gemini API key (never commit `.env`; `.env` overrides shell vars) |
| `GEMINI_FREE_API_KEY` / `GEMINI_PAID_API_KEY` | *(empty)* | Optional dual-key automatic Free → Paid failover when Free tier hits quota |
| `GEMINI_SERVICE_TIER` | `flex` | Gemini service tier (`flex` for discounted batch/flex processing) |
| `GEMINI_MODEL_*` | `gemini-3.8-flash` / `gemini-4-hydrogen` | Per-stage model overrides (`TRANSCRIBE`, `SCRIPT_DIRECTOR`, `STORYBOARD`, `CREATIVE_DIRECTOR`, `QA_CRITIC`, `IMAGE`, `VEO`); enforces `>= 3.8` non-lite floor |
| `LOCAL_LLM_ENABLED` / `HYBRID_CREATIVE_MODE` | `true` / `true` | Enable Ollama local GPU LLM creative copilot & hybrid cloud+local polish |
| `OLLAMA_BASE_URL` / `LOCAL_LLM_MODEL` | `http://127.0.0.1:11434` / `auto` | Ollama endpoint and local model (`auto` picks best model for detected VRAM) |
| `PEXELS_API_KEY` / `PIXABAY_API_KEY` | *(empty)* | Optional stock B-roll providers |
| `WHISPER_MODEL_SIZE` / `WHISPER_DEVICE` | `small` / `auto` | Local Faster-Whisper transcription settings (`auto`, `cuda`, `cpu`) |
| `RENDER_OVERLAY_BACKEND` | `auto` | Overlay renderer backend: `auto`, `remotion`, or `ffmpeg_fallback` |
| `DEFAULT_FPS` / `DEFAULT_WIDTH` / `DEFAULT_HEIGHT` | `30` / `1920` / `1080` | Default render frame rate and resolution |
| `DEFAULT_TARGET_LUFS` / `DEFAULT_AUDIO_CROSSFADE_MS` | `-14.0` / `35` | Broadcast loudness target and clip audio crossfade |
| `MAX_AUTO_REFINE_ITERATIONS` | `2` | Upper bound on Stage 5 AI QA auto-refine passes |
| `PROJECT_SPEND_CAP_INR` / `MONTHLY_SPEND_CAP_INR` | `0.0` | Optional cost guardrails (0 = unlimited) |

---

## Testing & Verification

```bash
# Run the full backend test suite (pytest)
cd backend && uv run pytest -v

# Verify effect registry discovery & manifest schema compliance
cd backend && uv run pytest tests/test_effect_registry.py

# End-to-end smoke test
python scripts/smoke_test.py

# Frontend & Renderer typechecks
cd frontend && npm run typecheck
cd renderer && npm run typecheck
```

---

## Adding a New Effect Plugin

Because of the **Zero-Touch Effect Discovery** architecture (see [`ARCHITECTURE_RULES.md`](ARCHITECTURE_RULES.md)), adding a new effect requires **no edits** to orchestration, AI prompt templates, or backend routers:

1. Create a folder `effects_registry/<your_effect_id>/`.
2. Add `manifest.json` matching `EffectManifestSchema` (`backend/app/schemas/effect_manifest.py`) with `id`, `version`, `name`, `category`, `engine`, `default_track`, `ai_summary`, `ai_usage_guidelines`, `visual_requirements`, `constraints`, and JSON Schema `parameters_schema`.
3. Add the renderer:
   - `renderer.py` for `ffmpeg_cv` / `audio_fx` (and as a headless fallback for Remotion effects).
   - `Component.tsx` for `remotion_2d` / `remotion_3d`.
4. Sync and verify:
   ```bash
   cd renderer && npm run sync-registry
   cd ../backend && uv run pytest tests/test_effect_registry.py
   ```

---

## Project Structure

```text
ai-video-editing-studio/
├── backend/
│   ├── app/
│   │   ├── ai/              # AIProvider abstraction, Gemini/Ollama/Mock providers & prompts
│   │   ├── assets/          # Bundled style-pack fonts, art, and reference assets
│   │   ├── core/            # FFmpeg utils, API key manager, hardware profiler, VRAM scheduler, ETA/cost tracker, drive resolver
│   │   ├── db/              # SQLAlchemy models & SQLite initialization
│   │   ├── routers/         # 18 FastAPI routers (projects, autopilot, script, vision, qa, etc.)
│   │   ├── schemas/         # Strict Pydantic v2 contracts (EDL, Storyboard, Composition, QA)
│   │   └── services/        # Pipeline services, Autopilot, Hybrid Copilot, Trend Skill Forge, Voice Bridge, DaVinci/FCPXML export
│   └── tests/               # 64 pytest suites covering pipeline, GPU engine, API keys, voice/context, effects & exports
├── frontend/
│   └── src/
│       ├── app/             # Next.js 15 App Router pages (Studio, Vector Vault, Skill QA Log)
│       ├── components/      # Stage 1–5 UIs, API Key Manager, Cloned Voice & Context cards, Hardware GPU Engine & Timeline Studio
│       └── lib/             # API client, live SSE usage hook & Zod schemas mirroring backend Pydantic models
├── renderer/
│   ├── scripts/             # sync-registry.mjs (auto-registers Remotion effect plugins)
│   └── src/                 # OverlayComposition, 2D motion primitives, 3D Three.js scene
├── effects_registry/        # 175 self-contained visual, typography, 3D & matting effect plugins
├── scripts/                 # check_deps.py, launch_studio.ps1, dev.ps1, dev.sh, smoke_test.py, asset installers
├── storage/                 # Local SQLite DB (ignored), vector_vault SVGs & media vault folders
├── ARCHITECTURE_RULES.md    # Engineering invariants & schema contracts
├── Makefile                 # Common check, setup, dev, test, smoke targets
└── .env.example             # Environment variable template
```

---

## Engineering Rules

Core architectural invariants—including zero-touch plugin discovery, immutable versioned artifacts, Pydantic v2 + Zod schema parity, and safe subprocess handling—are documented in [`ARCHITECTURE_RULES.md`](ARCHITECTURE_RULES.md).
