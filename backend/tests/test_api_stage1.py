"""API integration tests for health, project CRUD, immutable artifacts, and Stage 1 upload."""

from __future__ import annotations

from pathlib import Path

import httpx
import pytest

from app.core.ffmpeg_utils import run_ffmpeg
from app.core.storage import StorageManager
from app.db.database import SessionLocal, init_db
from app.main import create_app


@pytest.mark.asyncio
async def test_health_and_stage1_upload_flow(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("STORAGE_ROOT", str(tmp_path / "storage"))
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{(tmp_path / 'test.db').as_posix()}")

    # Clear cached settings & rebind DB for isolated test run
    from app import config as cfg_mod
    from app.db import database as db_mod

    cfg_mod.get_settings.cache_clear()
    db_mod.engine = db_mod.build_engine()
    db_mod.SessionLocal.configure(bind=db_mod.engine)
    init_db(db_mod.engine)

    app = create_app()

    # Synthesize small 1.5s test video with tone audio
    clip = tmp_path / "sample.mp4"
    run_ffmpeg(
        [
            "-y",
            "-f",
            "lavfi",
            "-i",
            "color=c=navy:s=1280x720:d=1.5:r=30",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:duration=1.5",
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            str(clip),
        ]
    )

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        # Health check
        h = await client.get("/api/health")
        assert h.status_code == 200
        assert h.json()["status"] == "ok"
        assert h.json()["ffmpeg"]["ffmpeg_ok"] is True

        # Create project
        res = await client.post("/api/projects", json={"name": "Demo Talk", "audio_mode": "embedded"})
        assert res.status_code == 201
        project_id = res.json()["id"]

        # Upload raw video -> triggers proxy generation
        with clip.open("rb") as f:
            up = await client.post(
                f"/api/projects/{project_id}/media/upload",
                data={"role": "raw_video", "generate_proxy": "true"},
                files={"file": ("sample.mp4", f, "video/mp4")},
            )
        assert up.status_code == 201
        asset = up.json()
        assert asset["role"] == "raw_video"
        assert asset["proxy_url"] is not None
        assert asset["width"] == 1280
        assert asset["height"] == 720

        # List projects & inspect project
        proj_res = await client.get(f"/api/projects/{project_id}")
        assert proj_res.status_code == 200
        assert len(proj_res.json()["assets"]) == 1

        # Verify immutable artifact versioning increments cleanly
        storage = StorageManager(tmp_path / "storage")
        with SessionLocal() as db:
            v1 = storage.save_versioned_artifact(db, project_id, "transcript", {"hello": 1})
            v2 = storage.save_versioned_artifact(db, project_id, "transcript", {"hello": 2}, parent_version=1)
            assert v1.version == 1
            assert v2.version == 2
            loaded = storage.load_artifact_json(db, project_id, "transcript", version=1)
            assert loaded is not None and loaded[1]["hello"] == 1

    cfg_mod.get_settings.cache_clear()
