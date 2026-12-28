"""Tests for whole-shoot Auto-Count Multi-Short planning, story arcs, batch stitching, and per-short switching."""

from __future__ import annotations

from pathlib import Path

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from app.ai.mock_provider import MockAIProvider
from app.core.ffmpeg_utils import run_ffmpeg
from app.core.storage import StorageManager
from app.db.database import Base, init_db
from app.db.models import MediaAsset, Project
from app.routers.script import _compute_stitched_shorts_statuses, _execute_single_stitch
from app.schemas.edl import Resolution
from app.schemas.script import ApprovedScriptDocument
from app.schemas.storyboard import StoryboardBeat, StoryboardDocument
from app.schemas.transcript import ClipTranscript, SilenceSpan, TranscriptDocument, WordTimestamp
from app.services.shorts_planner import generate_shorts_plan


def _make_tiny_clip(path: Path, duration: float = 4.0) -> Path:
    run_ffmpeg(
        [
            "-y",
            "-f",
            "lavfi",
            "-i",
            f"color=c=navy:s=360x640:r=24:d={duration}",
            "-f",
            "lavfi",
            "-i",
            f"sine=frequency=330:duration={duration}",
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-c:a",
            "aac",
            str(path),
        ]
    )
    return path


def test_auto_count_shorts_plan_produces_complete_story_arcs() -> None:
    transcript = TranscriptDocument(
        project_id="proj_auto_shorts",
        clips=[
            ClipTranscript(
                asset_id="c1",
                duration_sec=35.0,
                silences=[SilenceSpan(start_sec=12.0, end_sec=13.5, duration_sec=1.5)],
                words=[
                    WordTimestamp(id="w1", text="Most", start_sec=0.2, end_sec=0.6),
                    WordTimestamp(id="w2", text="batteries", start_sec=0.6, end_sec=1.2),
                    WordTimestamp(id="w3", text="overheat.", start_sec=1.2, end_sec=2.0),
                    WordTimestamp(id="w4", text="Liquid", start_sec=3.0, end_sec=3.6),
                    WordTimestamp(id="w5", text="cooling", start_sec=3.6, end_sec=4.3),
                    WordTimestamp(id="w6", text="fixes", start_sec=4.3, end_sec=4.9),
                    WordTimestamp(id="w7", text="this.", start_sec=4.9, end_sec=5.5),
                ],
            ),
            ClipTranscript(
                asset_id="c2",
                duration_sec=40.0,
                silences=[],
                words=[
                    WordTimestamp(id="w8", text="Charging", start_sec=0.2, end_sec=0.8),
                    WordTimestamp(id="w9", text="to", start_sec=0.8, end_sec=1.1),
                    WordTimestamp(id="w10", text="eighty", start_sec=1.1, end_sec=1.7),
                    WordTimestamp(id="w11", text="percent", start_sec=1.7, end_sec=2.3),
                    WordTimestamp(id="w12", text="doubles", start_sec=2.3, end_sec=3.0),
                    WordTimestamp(id="w13", text="lifespan.", start_sec=3.0, end_sec=3.8),
                ],
            ),
        ],
    )

    # num_shorts=None + multi_tier_auto=True discovers 1m, 1.5m, and 2m complete stories together!
    plan = generate_shorts_plan(
        transcript,
        transcript_version=1,
        num_shorts=None,
        max_duration_sec=120,
        multi_tier_auto=True,
        provider=MockAIProvider(),
    )

    assert plan.target_short_count == 0
    assert plan.multi_tier_auto is True
    assert plan.total_raw_speech_sec > 60.0
    assert len(plan.shorts) >= 3
    for sh in plan.shorts:
        assert sh.has_complete_arc is True
        assert sh.duration_tier in ("1_min", "1_5_min", "2_min", "3_min")
        assert sh.tier_max_sec in (60, 90, 120, 180)
        assert sh.opening_setup
        assert sh.middle_story
        assert sh.closing_payoff
        assert sh.story_arc_summary
        assert sh.estimated_duration_sec <= float(sh.tier_max_sec)


def test_batch_stitch_and_per_short_stage_scoping(tmp_path: Path) -> None:
    db_file = tmp_path / "test_shorts.db"
    eng = create_engine(f"sqlite:///{db_file.as_posix()}", connect_args={"check_same_thread": False}, future=True)
    init_db(eng)
    Base.metadata.create_all(bind=eng)
    TestSession = sessionmaker(bind=eng, autoflush=False, autocommit=False, expire_on_commit=False)

    storage = StorageManager(root=tmp_path / "storage")
    clip_path = _make_tiny_clip(tmp_path / "raw_shoot.mp4", duration=4.0)

    with TestSession() as db:
        proj = Project(name="Shoot Batch Test", audio_mode="embedded", current_stage=2, status="transcribed")
        db.add(proj)
        db.commit()
        db.refresh(proj)
        proj_id = proj.id

        asset = MediaAsset(
            project_id=proj_id,
            role="raw_video",
            filename="raw_shoot.mp4",
            original_path=str(clip_path),
            duration_sec=4.0,
            width=360,
            height=640,
            fps=24.0,
            has_audio=True,
        )
        db.add(asset)
        db.commit()
        db.refresh(asset)

        tr = TranscriptDocument(
            project_id=proj_id,
            clips=[
                ClipTranscript(
                    asset_id=asset.id,
                    duration_sec=4.0,
                    words=[
                        WordTimestamp(id="w1", text="First", start_sec=0.2, end_sec=0.8),
                        WordTimestamp(id="w2", text="story.", start_sec=0.8, end_sec=1.5),
                        WordTimestamp(id="w3", text="Second", start_sec=2.1, end_sec=2.8),
                        WordTimestamp(id="w4", text="story.", start_sec=2.8, end_sec=3.6),
                    ],
                )
            ],
        )
        tr_rec = storage.save_versioned_artifact(db, proj_id, "transcript", tr)
        plan = generate_shorts_plan(
            tr, transcript_version=tr_rec.version, num_shorts=2, max_duration_sec=60, provider=MockAIProvider()
        )
        storage.save_versioned_artifact(db, proj_id, "shorts_plan", plan)
        assert len(plan.shorts) == 2

        # Stitch BOTH Shorts in sequence (simulating batch stitch-all) using isolated test session patch
        from unittest.mock import patch

        with patch("app.routers.script.SessionLocal", TestSession):
            for idx, sh in enumerate(plan.shorts):
                app_doc = ApprovedScriptDocument(
                    project_id=proj_id,
                    transcript_version=tr_rec.version,
                    segments=sh.segments,
                    remove_pauses_over_sec=0.45,
                    remove_filler_words=True,
                )
                app_rec = storage.save_versioned_artifact(db, proj_id, "approved_script", app_doc)
                _execute_single_stitch(
                    storage=storage,
                    project_id=proj_id,
                    approved_doc=app_doc,
                    approved_ver=app_rec.version,
                    transcript_doc=tr,
                    asset_paths={asset.id: clip_path},
                    asset_durations={asset.id: 4.0},
                    resolution=Resolution(width=360, height=640),
                    fps=24,
                    on_progress=lambda _p, _m: None,
                    short_id=sh.short_id,
                    short_title=sh.title,
                    set_active=(idx == 0),
                )

        db.expire_all()
        proj_refreshed = db.get(Project, proj_id)
        assert proj_refreshed is not None
        assert proj_refreshed.active_short_id == "short_01"
        assert proj_refreshed.active_master_cut_version == 1

        # Save a Storyboard ONLY for Short #1 (master_cut_version=1)
        sb1 = StoryboardDocument(
            project_id=proj_id,
            master_cut_version=1,
            beats=[
                StoryboardBeat(
                    beat_id="beat_01",
                    start_sec=0.0,
                    end_sec=1.2,
                    spoken_text="First story.",
                    creative_intent="Hook",
                )
            ],
        )
        storage.save_versioned_artifact(db, proj_id, "storyboard", sb1)

        statuses = _compute_stitched_shorts_statuses(db, storage, proj_refreshed, plan)
        assert len(statuses) == 2
        assert statuses[0].stage_progress == "storyboarded"
        assert statuses[0].is_active is True
        assert statuses[1].stage_progress == "stitched"
        assert statuses[1].is_active is False

        # Switch active Short to Short #2 (master_cut_version=2): Short #2 starts clean while Short #1 stays saved!
        proj_refreshed.active_short_id = "short_02"
        proj_refreshed.active_master_cut_version = 2
        db.commit()

        active_mc = storage.load_active_master_cut(db, proj_id)
        assert active_mc is not None and active_mc[0].version == 2
        assert storage.load_artifact_for_master_cut(db, proj_id, "storyboard", 2) is None
        assert storage.load_artifact_for_master_cut(db, proj_id, "storyboard", 1) is not None

        # Verify selected_short_ids filtering: selecting ONLY short_02 must NOT render short_01; empty [] returns []!
        import json

        proj_refreshed.selected_short_ids_json = json.dumps(["short_02"])
        db.commit()
        only_two = storage.resolve_selected_stitched_shorts(db, proj_id)
        assert [t["short_id"] for t in only_two] == ["short_02"]

        proj_refreshed.selected_short_ids_json = json.dumps([])
        db.commit()
        assert storage.resolve_selected_stitched_shorts(db, proj_id) == []

        # Explicit override parameter also strictly filters without falling back to all stitched shorts
        override_one = storage.resolve_selected_stitched_shorts(db, proj_id, selected_short_ids=["short_01"])
        assert [t["short_id"] for t in override_one] == ["short_01"]
