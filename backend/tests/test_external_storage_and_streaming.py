"""Tests for `_ai_studio_data` external folder routing, HMAC media streaming URLs, and low-RAM StreamingClipReader."""

from __future__ import annotations

from pathlib import Path
from urllib.parse import parse_qs, unquote, urlparse

import cv2
import numpy as np

from app.core.render_primitives import EffectRenderContext, StreamingClipReader
from app.core.storage import (
    StorageManager,
    compute_studio_subfolder_inside_original,
    register_project_workspace_dir,
    verify_external_media_path,
)


def test_studio_subfolder_inside_original_and_external_media_url(tmp_path: Path) -> None:
    orig_shoot_dir = tmp_path / "USB_Drive" / "Event_Shoot"
    orig_shoot_dir.mkdir(parents=True)

    studio_dir = compute_studio_subfolder_inside_original(orig_shoot_dir, "BNI Hyundai", "proj_d3ccc8c0bfa8")
    assert studio_dir.parent.name == "_ai_studio_data"
    assert studio_dir.parent.parent == orig_shoot_dir.resolve()
    assert "BNI_Hyundai" in studio_dir.name

    # Avoid double-nesting if called on an `_ai_studio_data` path
    again = compute_studio_subfolder_inside_original(studio_dir, "BNI Hyundai", "proj_d3ccc8c0bfa8")
    assert again == studio_dir

    storage = StorageManager(root=tmp_path / "c_drive_default_storage")
    register_project_workspace_dir("proj_ext_test", studio_dir)
    try:
        assert storage.renders_dir("proj_ext_test") == studio_dir / "renders"
        assert storage.proxies_dir("proj_ext_test") == studio_dir / "proxies"
        assert storage.temp_dir("proj_ext_test") == studio_dir / "_temp"
        assert storage.broll_cache_dir("proj_ext_test") == studio_dir / "broll_cache"

        ext_mp4 = storage.renders_dir("proj_ext_test") / "final_v1.mp4"
        ext_mp4.write_bytes(b"fake_mp4")
        url = storage.to_media_url(ext_mp4)
        assert url is not None and url.startswith("/api/media-ext?")

        parsed = urlparse(url)
        qs = parse_qs(parsed.query)
        decoded_p = Path(unquote(qs["p"][0]))
        sig = qs["sig"][0]
        assert verify_external_media_path(decoded_p, sig) is True
        assert verify_external_media_path(decoded_p, "bad_sig") is False
    finally:
        register_project_workspace_dir("proj_ext_test", None)


def test_streaming_clip_reader_reads_sequential_and_looped_frames_with_single_frame_ram(tmp_path: Path) -> None:
    clip = tmp_path / "mini_broll.mp4"
    writer = cv2.VideoWriter(str(clip), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (160, 120))
    for i in range(6):
        frame = np.full((120, 160, 3), i * 35, dtype=np.uint8)
        writer.write(frame)
    writer.release()

    reader = StreamingClipReader(clip, target_w=100, target_h=180)
    assert reader.is_valid()
    f0 = reader.read_at(0)
    f1 = reader.read_at(1)
    f_loop = reader.read_at(7)
    assert f0 is not None and f0.shape == (180, 100, 3)
    assert f1 is not None and f1.shape == (180, 100, 3)
    assert f_loop is not None

    ctx = EffectRenderContext(width=100, height=180, fps=10.0, duration_sec=1.0)
    ctx.cache["r1"] = reader
    ctx.close()
    assert not reader.is_valid()
    assert ctx.cache == {}


def test_delete_project_and_orphan_sweep_removes_disk_files_while_preserving_raw_footage(tmp_path: Path) -> None:
    from sqlalchemy.orm import sessionmaker

    from app.db.database import build_engine, init_db
    from app.db.models import Project

    db_file = tmp_path / "test_del.db"
    eng = build_engine(f"sqlite:///{db_file}")
    init_db(eng)
    SessionCls = sessionmaker(bind=eng)

    raw_shoot_folder = tmp_path / "External_Disk" / "My_Shoot"
    raw_shoot_folder.mkdir(parents=True)
    precious_camera_mp4 = raw_shoot_folder / "CAM01_master.mp4"
    precious_camera_mp4.write_bytes(b"precious_raw_camera_bytes" * 100)

    storage = StorageManager(root=tmp_path / "c_storage")
    studio_ws = compute_studio_subfolder_inside_original(raw_shoot_folder, "Test Delete", "proj_del12345")
    (studio_ws / "proxies").mkdir(parents=True)
    (studio_ws / "proxies" / "p1_proxy.mp4").write_bytes(b"proxy_bytes" * 200)

    # Simulate an orphaned C: folder from an earlier deleted project
    orphan_c = storage.root / "projects" / "proj_old_orphan"
    (orphan_c / "proxies").mkdir(parents=True)
    (orphan_c / "proxies" / "old.mp4").write_bytes(b"orphan_data" * 300)

    with SessionCls() as db:
        proj = Project(id="proj_keep999", name="Keep Me")
        db.add(proj)
        db.commit()
        keep_c = storage.root / "projects" / "proj_keep999"
        (keep_c / "proxies").mkdir(parents=True)

        # Delete `proj_del12345` storage -> removes `_ai_studio_data/Test_Delete_...` AND empty `_ai_studio_data`,
        # while `CAM01_master.mp4` stays 100% intact!
        freed = storage.delete_project_storage_files("proj_del12345", workspace_dir=studio_ws)
        assert freed > 0
        assert not studio_ws.exists()
        assert not (raw_shoot_folder / "_ai_studio_data").exists()
        assert precious_camera_mp4.is_file()

        # Sweep orphans -> deletes `proj_old_orphan` on C: while keeping active `proj_keep999`
        sweep = storage.purge_orphaned_project_dirs(db)
        assert "proj_old_orphan" in sweep["removed_project_dirs"]
        assert not orphan_c.exists()
        assert keep_c.is_dir()
    eng.dispose()
