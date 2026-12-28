#!/usr/bin/env python3
"""End-to-end 6-Stage Smoke Test using a synthetically generated FFmpeg talking-head clip + shifted audio.

Usage:
  python scripts/smoke_test.py             # Offline deterministic test (MockAIProvider)
  python scripts/smoke_test.py --live-ai   # Run with live GeminiAIProvider (requires GEMINI_API_KEY in .env)
"""

from __future__ import annotations

import argparse
import sys
import tempfile
import wave
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "backend"))

from app.ai import get_ai_provider  # noqa: E402
from app.core.ffmpeg_utils import probe_media, run_ffmpeg  # noqa: E402
from app.schemas.edl import Resolution  # noqa: E402
from app.schemas.script import ApprovedScriptDocument  # noqa: E402
from app.services.creative_director import generate_composition  # noqa: E402
from app.services.edl_stitcher import build_master_cut_edl, remap_transcript_to_edl, render_a_roll  # noqa: E402
from app.services.effect_registry import EffectRegistry  # noqa: E402
from app.services.ingestion import generate_video_proxy, sync_external_audio_to_video  # noqa: E402
from app.services.qa_critic import apply_qa_patches, evaluate_rendered_video  # noqa: E402
from app.services.render_engine import render_composition  # noqa: E402
from app.services.script_director import generate_script_proposal  # noqa: E402
from app.services.storyboard_agent import generate_storyboard  # noqa: E402
from app.services.transcription import transcribe_project_clips  # noqa: E402
from app.services.visual_analysis import analyze_video_visuals  # noqa: E402


def _write_wav(path: Path, samples: np.ndarray, sr: int = 16000) -> None:
    pcm16 = (np.clip(samples, -1.0, 1.0) * 32767.0).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm16.tobytes())


def _build_multi_take_audio(sr: int = 16000) -> np.ndarray:
    """6.0s audio with 3 speech-like bursts separated by silences (Take 1, Take 2, Line 2)."""
    rng = np.random.default_rng(2026)
    n = int(6.0 * sr)
    t = np.arange(n, dtype=np.float64) / sr
    sig = np.zeros(n, dtype=np.float64)
    for start, end, freq in [(0.4, 1.8, 330.0), (2.6, 4.1, 440.0), (4.8, 5.8, 520.0)]:
        i0, i1 = int(start * sr), int(end * sr)
        env = np.hanning(i1 - i0)
        sig[i0:i1] = (0.45 * np.sin(2 * np.pi * freq * t[i0:i1]) + 0.35 * rng.normal(0, 1, size=i1 - i0)) * env
    return (sig / (np.max(np.abs(sig)) + 1e-6) * 0.75).astype(np.float32)


def main() -> int:
    parser = argparse.ArgumentParser(description="End-to-end 6-stage AI Video Studio smoke test")
    parser.add_argument("--live-ai", action="store_true", help="Use live GeminiAIProvider instead of MockAIProvider")
    args = parser.parse_args()

    provider = get_ai_provider("gemini" if args.live_ai else "mock")
    registry = EffectRegistry(ROOT / "effects_registry")
    assert len(registry.list_effects()) >= 65, f"Expected >= 65 plugins, found {len(registry.list_effects())}"
    print(f"[OK] Loaded {len(registry.list_effects())} zero-touch effect plugins from /effects_registry/")

    with tempfile.TemporaryDirectory(prefix="ai_studio_smoke_") as tmp_str:
        tmp = Path(tmp_str)
        sr = 16000
        ext_samples = _build_multi_take_audio(sr=sr)
        # Delay scratch audio by +0.50s to exercise Stage 1 FFT cross-correlation sync
        shift_samples = int(0.50 * sr)
        scratch_samples = np.concatenate([np.zeros(shift_samples, dtype=np.float32), ext_samples])[: int(6.5 * sr)]

        scratch_wav = tmp / "scratch.wav"
        ext_wav = tmp / "external_hq.wav"
        raw_mp4 = tmp / "raw_1080p.mp4"
        _write_wav(scratch_wav, scratch_samples, sr=sr)
        _write_wav(ext_wav, ext_samples, sr=sr)

        # Synthesize 720p synthetic talking-head-like clip (studio background + moving subject box)
        run_ffmpeg(
            [
                "-y",
                "-f",
                "lavfi",
                "-i",
                "testsrc=duration=6.5:size=640x360:rate=24",
                "-i",
                str(scratch_wav),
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
                "-shortest",
                str(raw_mp4),
            ]
        )

        # Stage 1: Proxy + External Audio Sync
        proxy_mp4 = tmp / "raw_proxy.mp4"
        synced_mp4 = tmp / "synced.mp4"
        generate_video_proxy(raw_mp4, proxy_mp4, max_height=360)
        sync_est = sync_external_audio_to_video(raw_mp4, ext_wav, synced_mp4, sample_rate=sr)
        assert abs(sync_est.offset_ms - 500.0) <= 25.0, f"Unexpected sync offset: {sync_est.offset_ms}ms"
        print(f"[Stage 1 OK] External audio synced: offset={sync_est.offset_ms:+.1f}ms (conf={sync_est.confidence:.2f})")

        # Stage 2: Transcribe + Script Director AI
        transcript = transcribe_project_clips("proj_smoke", [("clip_01", synced_mp4)], mode="mock")
        proposal = generate_script_proposal(transcript, transcript_version=1, provider=provider)
        assert len(proposal.segments) >= 2
        print(f"[Stage 2 OK] Script Director proposed {len(proposal.segments)} clean segment(s)")

        # Stage 3: Human Approval -> Deterministic EDL -> A-Roll Stitch (-14 LUFS)
        approved = ApprovedScriptDocument(
            **proposal.model_dump(),
            approved_by_user=True,
            denoise_enabled=True,
            crossfade_ms=20,
            target_lufs=-14.0,
        )
        synced_info = probe_media(synced_mp4)
        edl = build_master_cut_edl(
            approved,
            approved_script_version=1,
            asset_durations={"clip_01": synced_info.duration_sec},
            fps=24,
            resolution=Resolution(width=640, height=360),
        )
        stitched_transcript = remap_transcript_to_edl(transcript, edl)
        a_roll_mp4 = tmp / "a_roll_v1.mp4"
        a_roll_stats = render_a_roll(edl, {"clip_01": synced_mp4}, a_roll_mp4)
        assert a_roll_mp4.is_file()
        print(
            f"[Stage 3 OK] Stitched A-Roll: {a_roll_stats['duration_sec']:.2f}s "
            f"(from {synced_info.duration_sec:.2f}s), measured={a_roll_stats['measured_lufs']} LUFS"
        )

        # Stage 3.5: Computer Vision Subject Tracking & Safe Zones
        va = analyze_video_visuals(a_roll_mp4, project_id="proj_smoke", sample_fps=2.0)
        assert len(va.frames) >= 2
        print(f"[Stage 3.5 OK] Visual analysis tracked {len(va.frames)} telemetry sample(s)")

        # Stage 4A: AI Storyboarding Agent
        storyboard = generate_storyboard(
            project_id="proj_smoke",
            master_cut_version=1,
            a_roll_path=a_roll_mp4,
            stitched_transcript=stitched_transcript,
            registry=registry,
            visual_analysis=va,
            visual_analysis_version=1,
            keyframes_dir=tmp / "keyframes",
            provider=provider,
        )
        assert len(storyboard.beats) >= 1
        print(f"[Stage 4A OK] Storyboard generated {len(storyboard.beats)} beat(s) with keyframes")

        # Stage 4B: Creative Director AI -> Composition v1 -> Unified 4-Engine Render
        comp_v1 = generate_composition(
            project_id="proj_smoke",
            master_cut_version=1,
            a_roll_path=a_roll_mp4,
            storyboard=storyboard,
            storyboard_version=1,
            stitched_transcript=stitched_transcript,
            registry=registry,
            visual_analysis=va,
            provider=provider,
        )
        final_v1 = tmp / "final_v1.mp4"
        v1_stats = render_composition(
            a_roll_mp4,
            comp_v1,
            final_v1,
            registry=registry,
            visual_analysis=va,
            stitched_transcript=stitched_transcript,
            overlay_backend="ffmpeg_fallback",
            sfx_root=tmp / "sfx",
        )
        assert probe_media(final_v1).has_video and probe_media(final_v1).has_audio
        print(f"[Stage 4B OK] Rendered final_v1.mp4 with {v1_stats['event_count']} effect(s) + ducked audio")

        # Stage 5: Multimodal QA Critic -> RFC 6902 Patch -> Re-Render final_v2.mp4 -> Re-Verify
        qa_v1 = evaluate_rendered_video(
            rendered_video_path=final_v1,
            composition=comp_v1,
            stitched_transcript=stitched_transcript,
            iteration=1,
            provider=provider,
        )
        assert qa_v1.scores.overall > 0
        if qa_v1.patches:
            comp_v2, applied, rejected = apply_qa_patches(
                comp_v1,
                qa_v1.patches,
                registry=registry,
                total_duration_sec=a_roll_stats["duration_sec"],
            )
            assert len(applied) >= 1 and not rejected
            final_v2 = tmp / "final_v2.mp4"
            render_composition(
                a_roll_mp4,
                comp_v2,
                final_v2,
                registry=registry,
                visual_analysis=va,
                stitched_transcript=stitched_transcript,
                overlay_backend="ffmpeg_fallback",
                sfx_root=tmp / "sfx",
            )
            qa_v2 = evaluate_rendered_video(
                rendered_video_path=final_v2,
                composition=comp_v2,
                stitched_transcript=stitched_transcript,
                iteration=2,
                provider=provider,
            )
            assert probe_media(final_v2).has_video and probe_media(final_v2).has_audio
            print(
                f"[Stage 5 OK] QA Self-Review applied {len(applied)} patch(es): "
                f"v1 score {qa_v1.scores.overall:.2f} -> v2 score {qa_v2.scores.overall:.2f} "
                f"(approved={qa_v2.approved_as_is})"
            )
        else:
            print(f"[Stage 5 OK] QA Critic approved v1 directly (score={qa_v1.scores.overall:.2f})")

    print("\n=== ALL 6 PIPELINE STAGES PASSED END-TO-END SMOKE TEST ===")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
