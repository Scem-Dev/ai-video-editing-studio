"""Regression tests for 4-attempt non-duplicate Visual QA skill replacement & persistent skill issue logging."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from app.core.ffmpeg_utils import run_ffmpeg
from app.schemas.composition import CompositionDocument, CompositionEvent, EventPosition
from app.schemas.edl import Resolution
from app.schemas.transcript import ClipTranscript, TranscriptDocument, TranslatedSegmentSpan
from app.services.effect_registry import EffectRegistry
from app.services.skill_issue_logger import (
    clear_resolved_skill_issues,
    get_skill_issue_log_paths,
    list_skill_issues,
    read_skill_issue_raw_text,
    resolve_all_for_skill,
    resolve_skill_issue,
)
from app.services.visual_qa_gate import (
    VisualQACriticResponse,
    VisualQATileVerdict,
    run_pre_render_visual_qa,
)


def _make_dummy_video(path: Path) -> None:
    img = path.parent / f"{path.stem}.png"
    cv2.imwrite(str(img), np.full((640, 360, 3), 48, dtype=np.uint8))
    run_ffmpeg(
        [
            "-y",
            "-loop",
            "1",
            "-i",
            str(img),
            "-t",
            "6.0",
            "-r",
            "10",
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-pix_fmt",
            "yuv420p",
            str(path),
        ]
    )


def test_visual_qa_replaces_failed_edit_with_non_duplicate_skill_and_passes(tmp_path: Path, monkeypatch) -> None:
    storage_root = tmp_path / "storage"
    work_dir = tmp_path / "working"
    work_dir.mkdir()
    vid = tmp_path / "aroll.mp4"
    _make_dummy_video(vid)

    monkeypatch.setattr("app.services.skill_issue_logger._resolve_diagnostics_dir", lambda _sr=None: storage_root)
    reg = EffectRegistry()

    # Composition already uses `ae_kinetic_title_slate` on ev_other, so replacement for ev_fail MUST NOT duplicate it!
    comp = CompositionDocument(
        project_id="proj_rep_ok",
        composition_version=1,
        master_cut_version=1,
        resolution=Resolution(width=360, height=640),
        fps=30.0,
        events=[
            CompositionEvent(
                event_id="ev_other",
                effect_id="ae_kinetic_title_slate",
                track="motion_graphics",
                start_sec=0.3,
                end_sec=2.0,
                position=EventPosition(anchor="full_frame", x_norm=0.5, y_norm=0.5),
                parameters={"kicker": "INTRO", "headline": "SMART FEATURES", "subtitle": ""},
            ),
            CompositionEvent(
                event_id="ev_fail",
                effect_id="rough_marker_underline",
                track="motion_graphics",
                start_sec=3.0,
                end_sec=5.0,
                position=EventPosition(anchor="top_band", x_norm=0.5, y_norm=0.14),
                parameters={"text": "SINGLE SMART SCREEN"},
            ),
        ],
    )
    tr = TranscriptDocument(
        project_id="proj_rep_ok",
        clips=[
            ClipTranscript(
                asset_id="a_roll",
                duration_sec=6.0,
                translated_segments=[
                    TranslatedSegmentSpan(
                        start_sec=2.8,
                        end_sec=5.2,
                        text="all controls on one single smart screen",
                        english_text="All controls on one single smart screen.",
                    )
                ],
            )
        ],
    )

    call_log: list[list[tuple[str, str]]] = []

    def _fake_critic(*, sheet_path, metrics, composition, provider):
        call_log.append([(m.event_id, m.effect_id) for m in metrics])
        verdicts = []
        for m in metrics:
            if m.event_id == "ev_fail" and m.effect_id == "rough_marker_underline":
                verdicts.append(
                    VisualQATileVerdict(
                        tile_index=m.tile_index,
                        event_id=m.event_id,
                        status="drop",
                        feedback="Highlighter marker clipped against bright window",
                    )
                )
            else:
                verdicts.append(
                    VisualQATileVerdict(
                        tile_index=m.tile_index,
                        event_id=m.event_id,
                        status="pass",
                        feedback="Crisp and well placed",
                    )
                )
        return VisualQACriticResponse(overall_score=9.2, summary="Checked", verdicts=verdicts), None

    monkeypatch.setattr("app.services.visual_qa_gate._run_gemini_visual_critic", _fake_critic)

    repaired_comp, report = run_pre_render_visual_qa(
        a_roll_path=vid,
        composition=comp,
        registry=reg,
        output_dir=tmp_path / "qa_out",
        stitched_transcript=tr,
        subtitles_enabled=False,
        max_rounds=5,
        max_replacement_attempts=4,
        use_ai_critic=True,
        project_name="VinFast Demo",
        video_title="01_VinFast",
        working_folder=work_dir,
    )

    assert report.rounds_run == 2
    assert report.dropped_count == 0
    ev_after = next(e for e in repaired_comp.events if e.event_id == "ev_fail")
    # Must be replaced with a DIFFERENT, NON-DUPLICATE skill (neither original nor `ae_kinetic_title_slate`!)
    assert ev_after.effect_id not in ("rough_marker_underline", "ae_kinetic_title_slate")

    # Verify persistent log + working folder `.txt` mirror + status upgraded to `replaced_and_passed`
    diag = list_skill_issues(storage_root=storage_root)
    assert diag["total_logged"] == 1
    assert diag["issues"][0]["failed_effect_id"] == "rough_marker_underline"
    assert diag["issues"][0]["replaced_with_effect_id"] == ev_after.effect_id
    assert diag["issues"][0]["outcome"] == "replaced_and_passed"
    assert (work_dir / "_ai_skill_issues_log.txt").is_file()
    assert "rough_marker_underline" in read_skill_issue_raw_text(storage_root=storage_root)


def test_visual_qa_exhausts_4_non_duplicate_attempts_then_drops_and_logs(tmp_path: Path, monkeypatch) -> None:
    storage_root = tmp_path / "storage_drop"
    work_dir = tmp_path / "working_drop"
    work_dir.mkdir()
    vid = tmp_path / "aroll_drop.mp4"
    _make_dummy_video(vid)

    monkeypatch.setattr("app.services.skill_issue_logger._resolve_diagnostics_dir", lambda _sr=None: storage_root)
    reg = EffectRegistry()

    comp = CompositionDocument(
        project_id="proj_rep_drop",
        composition_version=1,
        master_cut_version=1,
        resolution=Resolution(width=360, height=640),
        fps=30.0,
        events=[
            CompositionEvent(
                event_id="ev_doomed",
                effect_id="rough_marker_underline",
                track="motion_graphics",
                start_sec=1.0,
                end_sec=3.5,
                position=EventPosition(anchor="top_band", x_norm=0.5, y_norm=0.14),
                parameters={"text": "TEST HEADLINE"},
            )
        ],
    )

    tried_by_critic: list[str] = []

    def _always_reject_critic(*, sheet_path, metrics, composition, provider):
        verdicts = []
        for m in metrics:
            tried_by_critic.append(m.effect_id)
            verdicts.append(
                VisualQATileVerdict(
                    tile_index=m.tile_index,
                    event_id=m.event_id,
                    status="drop",
                    feedback=f"Rejected {m.effect_id} for test",
                )
            )
        return VisualQACriticResponse(overall_score=5.0, summary="Rejected", verdicts=verdicts), None

    monkeypatch.setattr("app.services.visual_qa_gate._run_gemini_visual_critic", _always_reject_critic)

    repaired_comp, report = run_pre_render_visual_qa(
        a_roll_path=vid,
        composition=comp,
        registry=reg,
        output_dir=tmp_path / "qa_out_drop",
        subtitles_enabled=False,
        max_rounds=5,
        max_replacement_attempts=4,
        use_ai_critic=True,
        project_name="VinFast Drop Test",
        video_title="02_Test",
        working_folder=work_dir,
    )

    # Round 1 (original) + 4 distinct replacement attempts = 5 distinct skills evaluated by AI Critic!
    assert report.rounds_run == 5
    assert len(tried_by_critic) == 5
    assert len(set(tried_by_critic)) == 5
    assert report.dropped_count == 1
    assert all(e.event_id != "ev_doomed" for e in repaired_comp.events)

    # Persistent log recorded all 4 retries + final drop so user can rectify!
    diag = list_skill_issues(storage_root=storage_root)
    assert diag["total_logged"] == 5
    outcomes = [it["outcome"] for it in diag["issues"]]
    assert "dropped_after_4_attempts" in outcomes
    assert diag["unresolved_total"] == 5

    # Test resolve & clear workflow
    first_id = diag["issues"][0]["issue_id"]
    assert resolve_skill_issue(first_id, note="Fixed spacing", storage_root=storage_root) is True
    assert resolve_all_for_skill("rough_marker_underline", note="Fixed swipe", storage_root=storage_root) >= 1
    removed = clear_resolved_skill_issues(storage_root=storage_root)
    assert removed >= 2
    jsonl_p, txt_p = get_skill_issue_log_paths(storage_root)
    assert jsonl_p.is_file() and txt_p.is_file()
