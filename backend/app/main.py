"""FastAPI entrypoint for AI-Driven Automatic Video Editing Studio."""

from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path
from urllib.parse import unquote

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from app.config import get_settings
from app.core.storage import StorageManager, verify_external_media_path
from app.db.database import init_db
from app.routers import (
    autopilot,
    brands,
    composition,
    diagnostics,
    effects,
    faces,
    health,
    intelligence,
    jobs,
    media,
    projects,
    qa,
    script,
    skills,
    storyboard,
    usage,
    vector_vault,
    vision,
)
from app.services.skill_evolution import prune_unused_skills_and_memories


@asynccontextmanager
async def lifespan(_app: FastAPI):
    import os
    from app.core.drive_resolver import reconcile_all_projects_drives
    from app.core.hardware_profile import run_hardware_auto_setup
    from app.core.queue import task_queue
    from app.db.database import SessionLocal
    from app.services.autopilot import mark_interrupted_autopilot_checkpoints
    from app.services.storage_cleanup import cleanup_stale_app_caches

    init_db()
    task_queue.recover_interrupted_jobs()
    storage = StorageManager()
    # Auto-detect & self-configure GPU tier, local Ollama LLM, and VRAM stage policy on every machine startup
    if not os.getenv("PYTEST_CURRENT_TEST"):
        try:
            run_hardware_auto_setup(storage_root=storage.root, start_ollama=True)
        except Exception:  # noqa: BLE001
            pass
    # Automatically detect & remap external hard drives whose Windows drive letter changed,
    # recover any interrupted Autopilot checkpoints from power loss / Windows crash,
    # and automatically purge orphaned folders, stale caches, & unused >60-day learned skills!
    with SessionLocal() as db:
        reconcile_res = reconcile_all_projects_drives(db)
        if reconcile_res.get("offline_projects"):
            from app.core.drive_resolver import discover_external_projects

            discover_external_projects(db, auto_register=False)
        mark_interrupted_autopilot_checkpoints(db, storage=storage)
        cleanup_stale_app_caches(db, storage_root=storage.root, max_temp_age_hours=1.0, max_cache_age_days=3.0)
    prune_unused_skills_and_memories(max_idle_days=60.0)
    yield


def create_app() -> FastAPI:
    settings = get_settings()
    app = FastAPI(
        title="AI-Driven Automatic Video Editing Studio",
        version="0.1.0",
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    app.include_router(health.router)
    app.include_router(projects.router)
    app.include_router(media.router)
    app.include_router(script.router)
    app.include_router(effects.router)
    app.include_router(vision.router)
    app.include_router(storyboard.router)
    app.include_router(composition.router)
    app.include_router(qa.router)
    app.include_router(jobs.router)
    app.include_router(usage.router)
    app.include_router(intelligence.router)
    app.include_router(skills.router)
    app.include_router(brands.router)
    app.include_router(faces.router)
    app.include_router(autopilot.router)
    app.include_router(diagnostics.router)
    app.include_router(vector_vault.router)

    # Serve proxies, synced clips, keyframes, and rendered videos locally
    storage_dir = settings.storage_path
    storage_dir.mkdir(parents=True, exist_ok=True)
    app.mount("/media", StaticFiles(directory=str(storage_dir)), name="media")

    @app.get("/api/media-ext")
    def stream_external_project_media(p: str = Query(...), sig: str = Query(...)):
        """HTTP Range-capable streaming for project files stored inside original external footage folders."""
        raw_path = Path(unquote(p)).resolve()
        if not verify_external_media_path(raw_path, sig) or not raw_path.is_file():
            raise HTTPException(status_code=404, detail="Media file not found")
        return FileResponse(path=str(raw_path))

    return app


app = create_app()
