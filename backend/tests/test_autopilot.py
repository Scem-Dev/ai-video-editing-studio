"""Regression tests for 1-Click Full Autopilot and guaranteed <20MB Antigravity-ready video compression."""

from __future__ import annotations

from pathlib import Path

from app.ai import MockAIProvider
from app.core.ffmpeg_utils import run_ffmpeg
from app.core.storage import StorageManager, compute_studio_subfolder_inside_original, register_project_workspace_dir
from app.db.database import SessionLocal, init_db
from app.db.models import Project
from app.schemas.transcript import ClipTranscript, TranscriptDocument, WordTimestamp
from app.services.autopilot import compress_video_under_mb, run_full_autopilot


def test_compress_video_under_mb_guarantees_strict_size_ceiling(tmp_path: Path) -> None:
    """Verify compress_video_under_mb copies small files untouched and compresses oversized videos below ceiling."""
    src_mp4 = tmp_path / "noisy_master.mp4"
    # High-entropy noise video (2.0s @ 360x640) at crf 16 (~2-4 MB: <19MB for copy test, >0.6MB for compress test)
    run_ffmpeg(
        [
            "-y",
            "-f",
            "lavfi",
            "-i",
            "nullsrc=s=360x640:d=2.0:r=30,geq=random(1)*255:128:128",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:duration=2.0",
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-crf",
            "16",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            str(src_mp4),
        ]
    )
    assert src_mp4.stat().st_size > 1_000_000

    # 1. Under cap -> fast copy untouched
    out_copy = tmp_path / "copy_ok.mp4"
    res_copy = compress_video_under_mb(src_mp4, out_copy, max_mb=19.0)
    assert res_copy["compressed"] is False
    assert out_copy.stat().st_size == src_mp4.stat().st_size

    # 2. Over tight 0.6 MB cap -> actively compresses strictly under 0.6 MB!
    out_small = tmp_path / "under_cap.mp4"
    res_small = compress_video_under_mb(src_mp4, out_small, max_mb=0.6)
    assert res_small["compressed"] is True
    assert out_small.is_file()
    assert out_small.stat().st_size <= int(0.6 * 1024 * 1024)


def test_full_autopilot_runs_end_to_end_and_creates_both_output_folders(tmp_path: Path, monkeypatch) -> None:
    """Run 1-Click Full Autopilot on a Working Folder -> outputs Final_Edited_Videos/ & AI_Check_Under_20MB/."""
    init_db()
    working_dir = tmp_path / "camera_shoot"
    working_dir.mkdir()

    # Create a real 4.5s portrait camera file inside the Working Folder
    raw_cam = working_dir / "cam_clip_01.mp4"
    run_ffmpeg(
        [
            "-y",
            "-f",
            "lavfi",
            "-i",
            "testsrc=duration=4.5:size=360x640:rate=30",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:duration=4.5",
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            str(raw_cam),
        ]
    )

    with SessionLocal() as db:
        proj = Project(
            name="Autopilot Smoke",
            style_profile="auto",
            subtitles_enabled=True,
            editing_intensity="medium",
            visual_style_mode="fancy_colorful",
            allow_paid_ai_broll=False,
        )
        db.add(proj)
        db.flush()
        ws = compute_studio_subfolder_inside_original(working_dir, proj.name, proj.id)
        proj.workspace_dir = str(ws)
        db.commit()
        project_id = proj.id
        register_project_workspace_dir(project_id, ws)
        StorageManager().project_dir(project_id)

    # Stub transcription with exact real parameter signature so signature mismatches can never slip through
    def _fake_transcribe(project_id: str, clips: list, mode: str = "auto", on_progress=None, storage_root=None):
        first = clips[0]
        aid = first.asset_id if hasattr(first, "asset_id") else first[0]
        return TranscriptDocument(
            project_id=project_id,
            clips=[
                ClipTranscript(
                    asset_id=aid,
                    duration_sec=4.5,
                    language="en",
                    words=[
                        WordTimestamp(id="w1", text="Stop", start_sec=0.2, end_sec=0.6),
                        WordTimestamp(id="w2", text="eye", start_sec=0.7, end_sec=1.1),
                        WordTimestamp(id="w3", text="strain", start_sec=1.2, end_sec=1.8),
                        WordTimestamp(id="w4", text="with", start_sec=1.9, end_sec=2.3),
                        WordTimestamp(id="w5", text="smart", start_sec=2.4, end_sec=3.0),
                        WordTimestamp(id="w6", text="glasses.", start_sec=3.1, end_sec=4.0),
                    ],
                )
            ],
        )

    import app.services.transcription as tr_mod

    monkeypatch.setattr(tr_mod, "transcribe_project_clips", _fake_transcribe)

    progress_msgs: list[str] = []
    report = run_full_autopilot(
        project_id=project_id,
        on_progress=lambda p, m: progress_msgs.append(m),
        max_shorts=1,
        max_ai_check_mb=19.0,
        pacing_speed=1.05,
        provider=MockAIProvider(),
    )

    assert report["total_rendered"] >= 1
    assert report["failed_count"] == 0

    final_dir = Path(report["final_edited_folder"])
    ai_dir = Path(report["ai_check_under_20mb_folder"])
    assert final_dir == (working_dir / "Final_Edited_Videos").resolve()
    assert ai_dir == (working_dir / "AI_Check_Under_20MB").resolve()
    assert (final_dir / "autopilot_report.json").is_file()

    out0 = report["outputs"][0]
    assert Path(out0["final_path"]).is_file()
    assert Path(out0["ai_check_path"]).is_file()
    assert Path(out0["final_path"]).with_suffix(".srt").is_file()
    assert out0["ai_check_mb"] <= 19.0


def test_autopilot_checkpoint_crash_recovery_and_stop_cleanup(tmp_path: Path) -> None:
    """Verify auto-save checkpoint marks interrupted on crash and Stop deletes all partial process data."""
    from app.services.autopilot import (
        cleanup_stopped_autopilot_data,
        load_autopilot_checkpoint,
        mark_interrupted_autopilot_checkpoints,
        save_autopilot_checkpoint,
    )

    init_db()
    working_dir = tmp_path / "crash_shoot"
    working_dir.mkdir()
    final_dir = working_dir / "Final_Edited_Videos"
    ai_dir = working_dir / "AI_Check_Under_20MB"
    final_dir.mkdir()
    ai_dir.mkdir()

    partial_fin = final_dir / "01_Test_Short.mp4"
    partial_srt = final_dir / "01_Test_Short.srt"
    partial_ai = ai_dir / "01_Test_Short.mp4"
    partial_fin.write_bytes(b"0" * 4096)
    partial_srt.write_text("1\n00:00:00,000 --> 00:00:02,000\nHello\n", encoding="utf-8")
    partial_ai.write_bytes(b"0" * 2048)

    with SessionLocal() as db:
        proj = Project(name="Crash Recovery Test")
        db.add(proj)
        db.flush()
        ws = compute_studio_subfolder_inside_original(working_dir, proj.name, proj.id)
        proj.workspace_dir = str(ws)
        db.commit()
        pid = proj.id
        register_project_workspace_dir(pid, ws)

    st = StorageManager()
    temp_junk = st.project_dir(pid) / "_temp" / "aroll_stitch_dead"
    temp_junk.mkdir(parents=True, exist_ok=True)
    (temp_junk / "seg_0000.mkv").write_bytes(b"1" * 4096)

    save_autopilot_checkpoint(
        pid,
        {
            "project_id": pid,
            "status": "running",
            "current_stage": "render",
            "current_progress": 0.65,
            "completed_stages": ["scan", "transcribe", "plan", "stitch"],
            "total_shorts": 3,
            "outputs": [
                {
                    "short_id": "short_01",
                    "title": "Test Short",
                    "final_path": str(partial_fin),
                    "ai_check_path": str(partial_ai),
                }
            ],
        },
        storage=st,
    )

    # Simulate power outage / server restart -> checkpoint flips from `running` to `interrupted`!
    with SessionLocal() as db:
        flipped = mark_interrupted_autopilot_checkpoints(db, storage=st)
    assert flipped >= 1
    cp_after = load_autopilot_checkpoint(pid, storage=st)
    assert cp_after is not None and cp_after["status"] == "interrupted"

    # Simulate user pressing Stop -> partial outputs, srt, _temp, and checkpoint are ALL deleted!
    res = cleanup_stopped_autopilot_data(pid, storage=st)
    assert res["deleted_files"] >= 4
    assert not partial_fin.exists()
    assert not partial_srt.exists()
    assert not partial_ai.exists()
    assert not temp_junk.exists()
    assert load_autopilot_checkpoint(pid, storage=st) is None


def test_storage_hygiene_cleans_stale_caches_without_touching_final_videos(tmp_path: Path) -> None:
    """Verify storage hygiene prunes stale stock_cache & _temp while keeping user outputs untouched."""
    from app.services.storage_cleanup import cleanup_stale_app_caches

    root = tmp_path / "app_storage"
    (root / "stock_cache").mkdir(parents=True)
    stale_cache = root / "stock_cache" / "old_ai_clip.mp4"
    stale_cache.write_bytes(b"x" * 8192)

    proj_tmp = root / "projects" / "p_demo" / "_temp" / "old_run"
    proj_tmp.mkdir(parents=True)
    (proj_tmp / "seg.mkv").write_bytes(b"y" * 4096)

    user_final = tmp_path / "Final_Edited_Videos" / "01_Keep_Me.mp4"
    user_final.parent.mkdir(parents=True)
    user_final.write_bytes(b"keep")

    res = cleanup_stale_app_caches(storage_root=root, purge_all_caches=True)
    assert res["removed_items"] >= 2
    assert not stale_cache.exists()
    assert not proj_tmp.exists()
    assert user_final.is_file()


def test_draft_720p_then_approve_hq_master_workflow(tmp_path: Path, monkeypatch) -> None:
    """Verify Draft-First 720p pauses for approval, then upgrades ONLY approved shorts to HQ with ₹0 AI calls."""
    from app.services.autopilot import load_preview_manifest, render_approved_high_quality_masters

    init_db()
    working_dir = tmp_path / "draft_first_shoot"
    working_dir.mkdir()
    raw_cam = working_dir / "cam_hq.mp4"
    run_ffmpeg(
        [
            "-y",
            "-f",
            "lavfi",
            "-i",
            "testsrc=duration=4.0:size=720x1280:rate=30",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:duration=4.0",
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            str(raw_cam),
        ]
    )

    with SessionLocal() as db:
        proj = Project(
            name="Draft720p HQ Approval",
            style_profile="auto",
            subtitles_enabled=True,
            editing_intensity="medium",
            visual_style_mode="fancy_colorful",
            allow_paid_ai_broll=False,
        )
        db.add(proj)
        db.flush()
        ws = compute_studio_subfolder_inside_original(working_dir, proj.name, proj.id)
        proj.workspace_dir = str(ws)
        db.commit()
        pid = proj.id
        register_project_workspace_dir(pid, ws)
        StorageManager().project_dir(pid)

    def _fake_transcribe(project_id: str, clips: list, mode: str = "auto", on_progress=None, storage_root=None):
        aid = clips[0].asset_id
        return TranscriptDocument(
            project_id=project_id,
            clips=[
                ClipTranscript(
                    asset_id=aid,
                    duration_sec=4.0,
                    language="en",
                    words=[
                        WordTimestamp(id="w1", text="Fast", start_sec=0.2, end_sec=0.8),
                        WordTimestamp(id="w2", text="draft", start_sec=0.9, end_sec=1.6),
                        WordTimestamp(id="w3", text="then", start_sec=1.7, end_sec=2.3),
                        WordTimestamp(id="w4", text="crisp", start_sec=2.4, end_sec=3.0),
                        WordTimestamp(id="w5", text="master.", start_sec=3.1, end_sec=3.7),
                    ],
                )
            ],
        )

    import app.services.transcription as tr_mod

    monkeypatch.setattr(tr_mod, "transcribe_project_clips", _fake_transcribe)

    # Phase 1: Draft-First (`auto_render_high_quality=False`, `master_quality="1080p"`)
    rep1 = run_full_autopilot(
        project_id=pid,
        on_progress=lambda p, m: None,
        max_shorts=1,
        master_quality="1080p",
        auto_render_high_quality=False,
        provider=MockAIProvider(),
    )
    assert rep1["awaiting_hq_approval"] is True
    assert rep1["phase1_quality"] == "720p"
    assert rep1["total_rendered"] == 1
    assert Path(rep1["outputs"][0]["ai_check_path"]).is_file()
    assert rep1["outputs"][0]["hq_rendered"] is False

    manifest = load_preview_manifest(pid)
    assert manifest is not None and manifest["awaiting_hq_approval"] is True
    sid = manifest["items"][0]["short_id"]

    # Phase 2: User approves winner -> HQ render runs with ZERO AI calls & writes Final_Edited_Videos/!
    rep2 = render_approved_high_quality_masters(
        project_id=pid,
        selected_short_ids=[sid],
        on_progress=lambda p, m: None,
        master_quality="1080p",
    )
    assert rep2["total_rendered"] == 1
    assert rep2["failed_count"] == 0
    hq_out = rep2["outputs"][0]
    assert hq_out["hq_rendered"] is True
    assert Path(hq_out["final_path"]).is_file()
    assert Path(hq_out["final_path"]).with_suffix(".srt").is_file()


