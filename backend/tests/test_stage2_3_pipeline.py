"""End-to-end Phase 2 verification: synthetic multi-take clip -> transcribe -> analyze -> approve -> stitch A-roll."""

from __future__ import annotations

from pathlib import Path

from app.ai.mock_provider import MockAIProvider
from app.core.ffmpeg_utils import probe_media, run_ffmpeg
from app.schemas.edl import Resolution
from app.schemas.script import ApprovedScriptDocument
from app.services.edl_stitcher import build_master_cut_edl, remap_transcript_to_edl, render_a_roll
from app.services.script_director import generate_script_proposal
from app.services.transcription import transcribe_project_clips


def test_synthetic_multi_take_stage2_to_stage3_a_roll_stitch(tmp_path: Path):
    """Build a synthetic 6s multi-take talking-head clip with silences, stitch approved takes, verify LUFS & A/V."""
    raw_clip = tmp_path / "raw_takes.mp4"
    # Audio: 3 active tone bursts separated by 0.8s silences so silencedetect splits 3 distinct takes
    # [0.0-0.4 silence], [0.4-1.8 take1], [1.8-2.6 silence], [2.6-4.1 take2], [4.1-4.8 silence], [4.8-5.9 line2]
    run_ffmpeg(
        [
            "-y",
            "-f",
            "lavfi",
            "-i",
            "testsrc=duration=6.2:size=1280x720:rate=30",
            "-f",
            "lavfi",
            "-i",
            (
                "aevalsrc="
                "'0.25*sin(2*PI*330*t)*(between(t,0.4,1.8))"
                "+0.30*sin(2*PI*440*t)*(between(t,2.6,4.1))"
                "+0.28*sin(2*PI*520*t)*(between(t,4.8,5.9))'"
                ":s=48000:d=6.2"
            ),
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            str(raw_clip),
        ]
    )

    # 1. Stage 2: Word-level mock transcription + real FFmpeg silence detection
    transcript = transcribe_project_clips("proj_synth", [("clip_01", raw_clip)], mode="mock")
    assert len(transcript.clips) == 1
    assert len(transcript.clips[0].silences) >= 2
    assert len(transcript.clips[0].words) >= 10

    # 2. Stage 2: Script Director AI groups repeated Take 1 & Take 2, keeps Line 2
    proposal = generate_script_proposal(transcript, transcript_version=1, provider=MockAIProvider())
    assert len(proposal.segments) >= 2
    assert any(len(s.takes) >= 2 for s in proposal.segments)

    # 3. Human approval (tight padding + 20ms crossfade + -14 LUFS + denoise)
    approved = ApprovedScriptDocument(
        **proposal.model_dump(),
        approved_by_user=True,
        denoise_enabled=True,
        crossfade_ms=20,
        target_lufs=-14.0,
    )

    # 4. Stage 3: Deterministic EDL + Transcript Remapping + FFmpeg A-Roll Stitch
    raw_info = probe_media(raw_clip)
    edl = build_master_cut_edl(
        approved,
        approved_script_version=1,
        asset_durations={"clip_01": raw_info.duration_sec},
        fps=30,
        resolution=Resolution(width=1280, height=720),
    )
    stitched_transcript = remap_transcript_to_edl(transcript, edl)
    assert len(stitched_transcript.clips[0].words) > 0

    a_roll_mp4 = tmp_path / "a_roll_v1.mp4"
    a_roll_proxy = tmp_path / "a_roll_v1_proxy.mp4"
    stats = render_a_roll(
        edl,
        asset_paths={"clip_01": raw_clip},
        output_path=a_roll_mp4,
        proxy_path=a_roll_proxy,
    )

    assert a_roll_mp4.is_file()
    assert a_roll_proxy.is_file()
    out_probe = probe_media(a_roll_mp4)
    assert out_probe.has_video and out_probe.has_audio
    assert out_probe.width == 1280 and out_probe.height == 720
    # Stitched A-roll must be substantially shorter than raw 6.2s clip and match EDL duration closely
    assert out_probe.duration_sec < raw_info.duration_sec - 1.0
    assert abs(out_probe.duration_sec - edl.total_duration_sec) <= 0.15
    # Verify loudness normalization landed near -14 LUFS
    assert stats["measured_lufs"] is not None
    assert -18.5 <= stats["measured_lufs"] <= -10.5


def test_multiclip_mixed_fps_and_resolution_stitch_never_freezes(tmp_path: Path):
    """Regression test: stitching two distinct clips with different FPS/resolutions must advance frames in clip 2."""
    import cv2
    import numpy as np

    from app.schemas.script import ScriptSegment, TakeOption

    clip_a = tmp_path / "clip_a_24fps.mp4"
    clip_b = tmp_path / "clip_b_30fps.mp4"

    # Clip A: 24 fps, 640x360, solid-ish red test pattern
    run_ffmpeg(
        [
            "-y",
            "-f",
            "lavfi",
            "-i",
            "color=c=red:s=640x360:r=24:d=2.0",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=330:sample_rate=44100:duration=2.0",
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-ar",
            "48000",
            str(clip_a),
        ]
    )
    # Clip B: 30 fps, 854x480, moving testsrc2 pattern (changes every frame)
    run_ffmpeg(
        [
            "-y",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=s=854x480:r=30:d=2.5",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=520:sample_rate=48000:duration=2.5",
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-ar",
            "48000",
            str(clip_b),
        ]
    )

    approved = ApprovedScriptDocument(
        project_id="proj_nofreeze",
        transcript_version=1,
        cut_padding_preset="custom",
        cut_padding_ms=0,
        crossfade_ms=20,
        denoise_enabled=False,
        segments=[
            ScriptSegment(
                segment_id="s1",
                order=0,
                take_group_id="tg1",
                selected_take_id="t1",
                text="Clip A",
                takes=[
                    TakeOption(take_id="t1", asset_id="clip_a", start_sec=0.2, end_sec=1.6, rank=1, quality_score=0.9)
                ],
            ),
            ScriptSegment(
                segment_id="s2",
                order=1,
                take_group_id="tg2",
                selected_take_id="t2",
                text="Clip B",
                takes=[
                    TakeOption(take_id="t2", asset_id="clip_b", start_sec=0.2, end_sec=2.0, rank=1, quality_score=0.95)
                ],
            ),
        ],
    )
    edl = build_master_cut_edl(
        approved,
        approved_script_version=1,
        asset_durations={"clip_a": 2.0, "clip_b": 2.5},
        fps=30,
        resolution=Resolution(width=640, height=360),
    )

    out_mp4 = tmp_path / "a_roll_nofreeze.mp4"
    render_a_roll(
        edl,
        asset_paths={"clip_a": clip_a, "clip_b": clip_b},
        output_path=out_mp4,
    )

    cap = cv2.VideoCapture(str(out_mp4))
    assert cap.isOpened()

    def _read_at(sec: float) -> np.ndarray:
        cap.set(cv2.CAP_PROP_POS_MSEC, sec * 1000.0)
        ok, frame = cap.read()
        assert ok and frame is not None
        return frame

    # Clip 1 spans [0.0, 1.4]; Clip 2 spans [1.4, 3.2]
    f_clip1 = _read_at(0.5)
    f_clip2_a = _read_at(1.8)
    f_clip2_b = _read_at(2.6)
    cap.release()

    # Clip 2 must visibly transition away from Clip 1 (not stuck on Clip 1's red frame)
    diff_1_to_2 = float(np.mean(np.abs(f_clip1.astype(np.float32) - f_clip2_a.astype(np.float32))))
    assert diff_1_to_2 > 20.0, f"Clip 2 appears frozen on Clip 1 (MAD={diff_1_to_2:.2f})"

    # Clip 2 itself must animate/advance over time (not frozen on Clip 2's first frame)
    diff_within_2 = float(np.mean(np.abs(f_clip2_a.astype(np.float32) - f_clip2_b.astype(np.float32))))
    assert diff_within_2 > 5.0, f"Clip 2 appears frozen internally (MAD={diff_within_2:.2f})"
