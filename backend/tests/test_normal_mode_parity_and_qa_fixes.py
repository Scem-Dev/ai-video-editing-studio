"""Regression tests for Normal Step-by-Step Mode Autopilot parity, Working-Folder <20MB delivery, and Tab 4 QA fixes."""

from __future__ import annotations

import json
from pathlib import Path

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from app.core.ffmpeg_utils import run_ffmpeg
from app.core.storage import StorageManager
from app.db.database import Base, init_db
from app.db.models import Project
from app.routers.composition import (
    GenerateCompositionRequest,
    RunSelectedShortsRequest,
    _resolve_effective_studio_options,
)
from app.routers.projects import update_project
from app.routers.qa import export_all_rendered_to_working_folders, list_qa_reports_and_renders
from app.schemas.composition import CompositionDocument
from app.schemas.media import ProjectUpdate, StudioOptions, parse_studio_options
from app.schemas.qa_report import QACritiqueReport, QAIssue, RubricScores
from app.schemas.transcript import ClipTranscript, TranscriptDocument, WordTimestamp
from app.services.export_delivery import deliver_rendered_video_to_working_folders


def _make_tiny_mp4(path: Path, duration: float = 2.0) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    run_ffmpeg(
        [
            "-y",
            "-f",
            "lavfi",
            "-i",
            f"color=c=teal:s=360x640:r=24:d={duration}",
            "-f",
            "lavfi",
            "-i",
            f"sine=frequency=440:duration={duration}",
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


def test_tab1_studio_options_persist_and_flow_into_tab3(tmp_path: Path) -> None:
    db_file = tmp_path / "test_opts.db"
    eng = create_engine(f"sqlite:///{db_file.as_posix()}", connect_args={"check_same_thread": False}, future=True)
    init_db(eng)
    Base.metadata.create_all(bind=eng)
    TestSession = sessionmaker(bind=eng, autoflush=False, autocommit=False, expire_on_commit=False)

    # Defaults on StudioOptions match Autopilot
    defaults = StudioOptions()
    assert defaults.master_quality == "1080p"
    assert defaults.auto_render_high_quality is False
    assert defaults.force_vertical_9_16 is True
    assert defaults.pacing_speed == 1.06
    assert defaults.enable_veo_broll is False
    assert defaults.enable_story_breather_pauses is False
    assert defaults.enable_split_screen_hook is False
    assert defaults.enable_follow_cta is True
    assert defaults.enable_visual_qa is True
    assert defaults.export_davinci_package is False
    assert defaults.subtitle_style_override == "auto"

    with TestSession() as db:
        proj = Project(name="Tab1 Inheritance Test", audio_mode="embedded")
        db.add(proj)
        db.commit()
        db.refresh(proj)

        # User toggles settings ONCE in Tab 1
        updated = update_project(
            proj.id,
            ProjectUpdate(
                studio_options={
                    "master_quality": "4k",
                    "auto_render_high_quality": False,
                    "pacing_speed": 1.1,
                    "enable_veo_broll": True,
                    "enable_split_screen_hook": True,
                    "enable_story_breather_pauses": True,
                    "export_davinci_package": True,
                    "subtitle_style_override": "cinematic_dual_font",
                }
            ),
            db=db,
        )
        assert updated.studio_options.master_quality == "4k"
        assert updated.studio_options.enable_veo_broll is True
        assert updated.studio_options.export_davinci_package is True

        # Tab 3 calls with empty body automatically inherit ALL Tab 1 settings!
        db.refresh(proj)
        parsed = parse_studio_options(proj)
        assert parsed.pacing_speed == 1.1
        eff_single = _resolve_effective_studio_options(proj, GenerateCompositionRequest())
        eff_batch = _resolve_effective_studio_options(proj, RunSelectedShortsRequest())
        for eff in (eff_single, eff_batch):
            assert eff.master_quality == "4k"
            assert eff.enable_veo_broll is True
            assert eff.enable_split_screen_hook is True
            assert eff.enable_story_breather_pauses is True
            assert eff.export_davinci_package is True
            assert eff.subtitle_style_override == "cinematic_dual_font"
        # Explicit per-call override still works if passed
        eff_override = _resolve_effective_studio_options(
            proj, GenerateCompositionRequest(enable_veo_broll=False)
        )
        assert eff_override.enable_veo_broll is False
        assert eff_override.export_davinci_package is True


def test_deliver_rendered_video_creates_master_under_20mb_and_srt(tmp_path: Path) -> None:
    working_dir = tmp_path / "client_shoot"
    rendered = _make_tiny_mp4(tmp_path / "final_v1.mp4", duration=2.0)
    transcript = TranscriptDocument(
        project_id="proj_deliv",
        clips=[
            ClipTranscript(
                asset_id="c1",
                duration_sec=2.0,
                silences=[],
                words=[
                    WordTimestamp(id="w1", text="Welcome", start_sec=0.1, end_sec=0.6),
                    WordTimestamp(id="w2", text="to", start_sec=0.6, end_sec=0.9),
                    WordTimestamp(id="w3", text="Skandaa", start_sec=0.9, end_sec=1.6),
                ],
            )
        ],
    )

    delivery = deliver_rendered_video_to_working_folders(
        rendered,
        title="Welcome to Skandaa",
        index=1,
        working_dir=working_dir,
        stitched_transcript=transcript,
        subtitles_enabled=True,
        subtitle_mode="english_clause",
        max_ai_check_mb=18.0,
    )

    final_path = Path(delivery["final_path"])
    ai_path = Path(delivery["ai_check_path"])
    assert final_path.is_file()
    assert ai_path.is_file()
    assert final_path.parent.name == "Final_Edited_Videos"
    assert ai_path.parent.name == "AI_Check_Under_20MB"
    assert delivery["ai_check_mb"] < 20.0
    assert final_path.with_suffix(".srt").is_file()
    assert ai_path.with_suffix(".srt").is_file()


def test_qa_reports_fallback_and_export_all_to_working_folders(tmp_path: Path, monkeypatch) -> None:
    db_file = tmp_path / "test_qa_parity.db"
    eng = create_engine(f"sqlite:///{db_file.as_posix()}", connect_args={"check_same_thread": False}, future=True)
    init_db(eng)
    Base.metadata.create_all(bind=eng)
    TestSession = sessionmaker(bind=eng, autoflush=False, autocommit=False, expire_on_commit=False)

    storage_root = tmp_path / "storage"
    working_dir = tmp_path / "working_shoot"
    ws_dir = working_dir / "_ai_studio_data" / "qa_parity_proj"
    ws_dir.mkdir(parents=True, exist_ok=True)
    storage = StorageManager(root=storage_root)
    monkeypatch.setattr("app.routers.qa.StorageManager", lambda: storage)

    with TestSession() as db:
        proj = Project(
            name="QA Parity Test",
            audio_mode="embedded",
            workspace_dir=str(ws_dir),
            active_short_id="short_1",
            active_master_cut_version=1,
            selected_short_ids_json=json.dumps(["short_2"]),
        )
        db.add(proj)
        db.commit()
        db.refresh(proj)

        # Short 1 is active in header dropdown, NOT rendered yet
        mc1 = storage.save_versioned_artifact(
            db,
            proj.id,
            "master_cut",
            {"schema_version": "1.0", "project_id": proj.id, "clips": []},
            metadata={"short_id": "short_1", "short_title": "Unrendered Active Short"},
        )
        # Short 2 IS rendered and has a QA report
        mc2 = storage.save_versioned_artifact(
            db,
            proj.id,
            "master_cut",
            {"schema_version": "1.0", "project_id": proj.id, "clips": []},
            metadata={"short_id": "short_2", "short_title": "Rendered Critiqued Short"},
        )
        assert mc1.version == 1
        assert mc2.version == 2

        rendered_mp4 = _make_tiny_mp4(storage.renders_dir(proj.id) / "final_v1.mp4", duration=2.0)
        comp_doc = CompositionDocument(
            project_id=proj.id,
            composition_version=1,
            master_cut_version=mc2.version,
            fps=30,
            resolution={"width": 360, "height": 640},
            events=[],
        )
        comp_rec = storage.save_versioned_artifact(
            db,
            proj.id,
            "composition",
            comp_doc,
            metadata={"output_path": str(rendered_mp4), "proxy_path": str(rendered_mp4), "event_count": 0},
        )
        qa_rep = QACritiqueReport(
            project_id=proj.id,
            composition_version_reviewed=comp_rec.version,
            iteration=1,
            scores=RubricScores(
                visual_obstruction=8.5,
                timing_sync=8.0,
                pacing_fatigue=8.2,
                audio_balance=9.0,
                overall=8.4,
            ),
            approved_as_is=False,
            summary="Good overall, minor subtitle timing nudge suggested.",
            issues=[
                QAIssue(
                    issue_id="iss_1",
                    timestamp_sec=0.5,
                    category="timing_sync",
                    severity="minor",
                    description="Subtitle enters 100ms early.",
                )
            ],
            patches=[],
        )
        storage.save_versioned_artifact(db, proj.id, "qa_report", qa_rep)

        # Bug #1 regression: active_short_id="short_1" is unrendered, so /qa/reports auto-falls back to short_2.
        res = list_qa_reports_and_renders(proj.id, db=db)
        assert res["viewed_short_id"] == "short_2"
        assert res["viewed_short_title"] == "Rendered Critiqued Short"
        assert len(res["rendered_versions"]) == 1
        assert len(res["reports"]) == 1
        assert res["reports"][0]["report"].scores.overall == 8.4
        assert len(res["candidate_shorts"]) == 1
        assert res["candidate_shorts"][0]["latest_qa_score"] == 8.4
        assert res["candidate_shorts"][0]["latest_qa_issues_count"] == 1
        assert res["export_folders"]["final_edited_folder"] == str(working_dir / "Final_Edited_Videos")
        assert res["export_folders"]["ai_check_under_20mb_folder"] == str(working_dir / "AI_Check_Under_20MB")

        # 1-click export-all-to-folders MUST write both Full Master and <20MB copies into Working Folder!
        exp = export_all_rendered_to_working_folders(proj.id, db=db)
        assert exp["exported_count"] == 1
        item = exp["items"][0]
        assert Path(item["final_path"]).is_file()
        assert Path(item["ai_check_path"]).is_file()
        assert item["ai_check_mb"] < 20.0

        # Re-fetching /qa/reports should now reflect persisted final_mb & ai_check_mb metadata
        res_after = list_qa_reports_and_renders(proj.id, db=db)
        assert res_after["rendered_versions"][0]["final_mb"] is not None
        assert res_after["rendered_versions"][0]["ai_check_mb"] is not None
