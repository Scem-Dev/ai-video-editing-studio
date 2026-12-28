"""Phase 5 tests: Storyboarding Agent (words + visual telemetry), Two-Tier Creative Director & retry healing."""

from __future__ import annotations

import json
from pathlib import Path

from app.ai.base import AIProvider, UploadedMediaHandle
from app.ai.mock_provider import MockAIProvider
from app.core.ffmpeg_utils import probe_media, run_ffmpeg
from app.schemas.transcript import ClipTranscript, TranscriptDocument, WordTimestamp
from app.services.creative_director import generate_composition
from app.services.effect_registry import EffectRegistry
from app.services.render_engine import render_composition
from app.services.storyboard_agent import generate_storyboard
from app.services.visual_analysis import analyze_video_visuals


class _SelfHealingDirectorProvider(AIProvider):
    """Returns an invalid effect parameter on attempt 1, then heals it on attempt 2."""

    def __init__(self) -> None:
        self.calls = 0

    def upload_media(self, file_path: Path, mime_type: str = "video/mp4") -> UploadedMediaHandle:
        return UploadedMediaHandle(uri="mock://v", mime_type=mime_type, provider_name="heal")

    def cleanup_media(self, handle: UploadedMediaHandle) -> None:
        return None

    def _complete_json(self, *, system_prompt, user_prompt, json_schema, model=None, media=None) -> str:
        self.calls += 1
        if self.calls == 1:
            # Invalid zoom_level (99.0 exceeds manifest max 1.45) -> triggers manifest retry!
            return json.dumps(
                {
                    "schema_version": "1.0",
                    "project_id": "p_heal",
                    "composition_version": 1,
                    "master_cut_version": 1,
                    "events": [
                        {
                            "event_id": "e1",
                            "effect_id": "locked_on",
                            "track": "video_fx",
                            "start_sec": 0.0,
                            "end_sec": 1.5,
                            "parameters": {"zoom_level": 99.0},
                        }
                    ],
                }
            )
        return json.dumps(
            {
                "schema_version": "1.0",
                "project_id": "p_heal",
                "composition_version": 1,
                "master_cut_version": 1,
                "events": [
                    {
                        "event_id": "e1",
                        "effect_id": "locked_on",
                        "track": "video_fx",
                        "start_sec": 0.0,
                        "end_sec": 1.5,
                        "parameters": {"zoom_level": 1.2},
                    }
                ],
            }
        )


def test_storyboard_to_creative_director_to_render_pipeline(tmp_path: Path):
    """Verify Stage 4A Storyboarding -> Stage 4B Creative Director -> Unified Render end-to-end."""
    a_roll = tmp_path / "a_roll.mp4"
    run_ffmpeg(
        [
            "-y",
            "-f",
            "lavfi",
            "-i",
            "testsrc=duration=4.2:size=640x360:rate=20",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:duration=4.2",
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            str(a_roll),
        ]
    )

    transcript = TranscriptDocument(
        project_id="proj_sb",
        clips=[
            ClipTranscript(
                asset_id="a_roll",
                duration_sec=4.2,
                words=[
                    WordTimestamp(id="w1", text="Stop", start_sec=0.1, end_sec=0.4),
                    WordTimestamp(id="w2", text="making", start_sec=0.45, end_sec=0.8),
                    WordTimestamp(id="w3", text="this", start_sec=0.85, end_sec=1.1),
                    WordTimestamp(id="w4", text="editing", start_sec=1.15, end_sec=1.5),
                    WordTimestamp(id="w5", text="mistake.", start_sec=1.55, end_sec=1.95),
                    WordTimestamp(id="w6", text="Our", start_sec=2.1, end_sec=2.35),
                    WordTimestamp(id="w7", text="AI", start_sec=2.4, end_sec=2.7),
                    WordTimestamp(id="w8", text="agent", start_sec=2.75, end_sec=3.1),
                    WordTimestamp(id="w9", text="builds", start_sec=3.15, end_sec=3.5),
                    WordTimestamp(id="w10", text="3D", start_sec=3.55, end_sec=3.8),
                    WordTimestamp(id="w11", text="scenes.", start_sec=3.85, end_sec=4.1),
                ],
            )
        ],
    )

    registry = EffectRegistry()
    va = analyze_video_visuals(a_roll, project_id="proj_sb", sample_fps=2.0)

    # 1. Stage 4A Storyboarding
    sb = generate_storyboard(
        project_id="proj_sb",
        master_cut_version=1,
        a_roll_path=a_roll,
        stitched_transcript=transcript,
        registry=registry,
        visual_analysis=va,
        visual_analysis_version=1,
        keyframes_dir=tmp_path / "kf",
        provider=MockAIProvider(),
    )
    assert len(sb.beats) == 2
    assert sb.beats[0].keyframe_path and Path(sb.beats[0].keyframe_path).is_file()
    # Semantic trigger: "mistake" / "Stop" -> reject_stamp; "AI agent" -> claude_ui
    beat0_ids = {p.effect_id for p in sb.beats[0].planned_effects}
    beat1_ids = {p.effect_id for p in sb.beats[1].planned_effects}
    assert "reject_stamp" in beat0_ids
    assert "claude_ui" in beat1_ids

    # 2. Stage 4B Creative Director
    comp = generate_composition(
        project_id="proj_sb",
        master_cut_version=1,
        a_roll_path=a_roll,
        storyboard=sb,
        storyboard_version=1,
        stitched_transcript=transcript,
        registry=registry,
        visual_analysis=va,
        provider=MockAIProvider(),
    )
    assert len(comp.events) >= 3
    assert registry.validate_composition(comp, total_duration_sec=4.2) == []

    # 3. Render composed video
    final_mp4 = tmp_path / "final_v1.mp4"
    render_composition(
        a_roll,
        comp,
        final_mp4,
        registry=registry,
        visual_analysis=va,
        stitched_transcript=transcript,
        overlay_backend="ffmpeg_fallback",
        sfx_root=tmp_path / "sfx",
    )
    info = probe_media(final_mp4)
    assert info.has_video and info.has_audio


def test_creative_director_retries_when_effect_manifest_validation_fails(tmp_path: Path):
    a_roll = tmp_path / "short.mp4"
    run_ffmpeg(
        [
            "-y",
            "-f",
            "lavfi",
            "-i",
            "color=c=black:s=320x180:d=2.0:r=15",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:duration=2.0",
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            str(a_roll),
        ]
    )
    registry = EffectRegistry()
    transcript = TranscriptDocument(project_id="p_heal", clips=[ClipTranscript(asset_id="a_roll", duration_sec=2.0)])
    sb = generate_storyboard(
        project_id="p_heal",
        master_cut_version=1,
        a_roll_path=a_roll,
        stitched_transcript=transcript,
        registry=registry,
        provider=MockAIProvider(),
    )
    healer = _SelfHealingDirectorProvider()
    comp = generate_composition(
        project_id="p_heal",
        master_cut_version=1,
        a_roll_path=a_roll,
        storyboard=sb,
        storyboard_version=1,
        stitched_transcript=transcript,
        registry=registry,
        provider=healer,
    )
    assert healer.calls == 2
    assert comp.events[0].parameters["zoom_level"] == 1.2
