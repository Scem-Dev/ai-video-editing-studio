"""End-to-end Phase 3 render pipeline test across CV tracking, matting, 2D, 3D, B-roll, SFX & volume ducking."""

from __future__ import annotations

from pathlib import Path

from app.core.ffmpeg_utils import probe_media, run_ffmpeg
from app.schemas.composition import AudioMixConfig, CompositionDocument, CompositionEvent, EventPosition
from app.schemas.edl import Resolution
from app.schemas.transcript import ClipTranscript, TranscriptDocument, WordTimestamp
from app.services.effect_registry import EffectRegistry
from app.services.render_engine import render_composition
from app.services.visual_analysis import analyze_video_visuals


def test_unified_multi_engine_render_with_ducked_audio_and_sfx(tmp_path: Path):
    """Render a 4s composition combining tracking, matting, 2D captions/widgets, 3D object, B-roll & ducked audio."""
    a_roll = tmp_path / "a_roll_v1.mp4"
    run_ffmpeg(
        [
            "-y",
            "-f",
            "lavfi",
            "-i",
            "testsrc=duration=4.0:size=640x360:rate=24",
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
            str(a_roll),
        ]
    )

    va = analyze_video_visuals(a_roll, project_id="proj_ren", sample_fps=2.0)
    transcript = TranscriptDocument(
        project_id="proj_ren",
        clips=[
            ClipTranscript(
                asset_id="a_roll",
                duration_sec=4.0,
                words=[
                    WordTimestamp(id="w1", text="Automated", start_sec=0.2, end_sec=0.9),
                    WordTimestamp(id="w2", text="Studio", start_sec=1.0, end_sec=1.8),
                    WordTimestamp(id="w3", text="Pipeline", start_sec=2.0, end_sec=3.0),
                ],
            )
        ],
    )

    comp = CompositionDocument(
        project_id="proj_ren",
        composition_version=1,
        master_cut_version=1,
        fps=24,
        resolution=Resolution(width=640, height=360),
        audio_mix=AudioMixConfig(
            music_track_id="minimal_pulse_bed",
            music_base_db=-20.0,
            duck_under_speech_db=-10.0,
            target_lufs=-14.0,
        ),
        events=[
            CompositionEvent(
                event_id="ev_lock",
                effect_id="locked_on",
                track="video_fx",
                start_sec=0.0,
                end_sec=1.2,
                parameters={"zoom_level": 1.15},
            ),
            CompositionEvent(
                event_id="ev_backdrop",
                effect_id="backdrop_word",
                track="behind_subject",
                start_sec=0.2,
                end_sec=1.4,
                parameters={"text": "STUDIO"},
            ),
            CompositionEvent(
                event_id="ev_3d",
                effect_id="custom_3d_object",
                track="3d_objects",
                start_sec=1.2,
                end_sec=2.6,
                position=EventPosition(anchor="right_third", x_norm=0.8, y_norm=0.45),
                parameters={"shape": "coin", "color": "#f59e0b", "animation": "spin_y"},
            ),
            CompositionEvent(
                event_id="ev_widget",
                effect_id="glass_widgets",
                track="motion_graphics",
                start_sec=1.4,
                end_sec=2.8,
                parameters={"label": "EFFICIENCY", "value": "10X", "delta": "+900%"},
            ),
            CompositionEvent(
                event_id="ev_broll",
                effect_id="b_roll_overlay",
                track="b_roll",
                start_sec=2.8,
                end_sec=3.9,
                parameters={"search_keywords": "abstract studio"},
            ),
            CompositionEvent(
                event_id="ev_caps",
                effect_id="dynamic_captions",
                track="captions",
                start_sec=0.0,
                end_sec=3.9,
                parameters={"highlight_color": "#facc15"},
            ),
        ],
    )

    out_mp4 = tmp_path / "final_v1.mp4"
    registry = EffectRegistry()
    stats = render_composition(
        a_roll,
        comp,
        out_mp4,
        registry=registry,
        visual_analysis=va,
        stitched_transcript=transcript,
        overlay_backend="ffmpeg_fallback",
        sfx_root=tmp_path / "sfx_music",
    )

    assert out_mp4.is_file()
    info = probe_media(out_mp4)
    assert info.has_video and info.has_audio
    assert info.width == 640 and info.height == 360
    assert abs(info.duration_sec - 4.0) <= 0.25
    assert stats["event_count"] == 6
