"""Phase 4 tests: Stage-Mic broadcast dialogue enhancement + A/B preview + FCPXML 1.10 & `.srt` export."""

from __future__ import annotations

from pathlib import Path
from xml.etree import ElementTree as ET

from app.core.ffmpeg_utils import probe_media, run_ffmpeg
from app.schemas.composition import CompositionDocument, CompositionEvent
from app.schemas.edl import EDLClip, MasterCutEDL, Resolution
from app.schemas.transcript import ClipTranscript, TranscriptDocument, WordTimestamp
from app.services.audio_enhancer import build_dialogue_enhance_filter, render_audio_ab_preview
from app.services.fcpxml_exporter import build_fcpxml_timeline, build_srt_subtitles


def test_stage_mic_audio_enhancer_and_ab_preview(tmp_path: Path) -> None:
    assert build_dialogue_enhance_filter("off") is None
    hall_chain = build_dialogue_enhance_filter("stage_mic_hall")
    assert hall_chain is not None
    assert "highpass=f=85" in hall_chain
    assert "afftdn" in hall_chain
    assert "acompressor" in hall_chain

    clip = tmp_path / "stage_talk.mp4"
    run_ffmpeg(
        [
            "-y",
            "-f",
            "lavfi",
            "-i",
            "color=c=black:s=320x240:r=24:d=4.0",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:duration=4.0",
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-c:a",
            "aac",
            str(clip),
        ]
    )
    res = render_audio_ab_preview(clip, tmp_path / "prev", preset="stage_mic_hall", duration_sec=3.0)
    assert Path(str(res["before_path"])).is_file()
    assert Path(str(res["after_path"])).is_file()
    assert probe_media(Path(str(res["after_path"]))).has_audio is True


def test_fcpxml_110_and_srt_export_valid(tmp_path: Path) -> None:
    src_a = tmp_path / "clip_a.mp4"
    meme_b = tmp_path / "comedy_meme.mp4"
    src_a.write_bytes(b"fake")
    meme_b.write_bytes(b"fake")

    edl = MasterCutEDL(
        project_id="proj_exp",
        approved_script_version=1,
        fps=30,
        resolution=Resolution(width=1080, height=1920),
        total_duration_sec=5.0,
        clips=[
            EDLClip(
                cut_id="c1",
                segment_id="seg_001",
                order=0,
                source_asset_id="asset_1",
                source_in_sec=1.0,
                source_out_sec=6.0,
                timeline_in_sec=0.0,
                timeline_out_sec=5.0,
            )
        ],
    )
    comp = CompositionDocument(
        project_id="proj_exp",
        composition_version=1,
        master_cut_version=1,
        fps=30,
        resolution=Resolution(width=1080, height=1920),
        events=[
            CompositionEvent(
                event_id="ev_br1",
                effect_id="b_roll_overlay",
                track="b_roll",
                start_sec=1.5,
                end_sec=3.0,
                parameters={"media_path": str(meme_b), "insert_mode": "overlay_ducked_sfx", "broll_volume_db": -16.0},
            )
        ],
    )
    tr = TranscriptDocument(
        project_id="proj_exp",
        clips=[
            ClipTranscript(
                asset_id="stitched",
                duration_sec=5.0,
                words=[
                    WordTimestamp(id="w1", text="Welcome", start_sec=0.1, end_sec=0.5),
                    WordTimestamp(id="w2", text="to", start_sec=0.5, end_sec=0.7),
                    WordTimestamp(id="w3", text="BNI", start_sec=0.7, end_sec=1.1),
                    WordTimestamp(id="w4", text="Hyundai", start_sec=1.1, end_sec=1.6),
                ],
            )
        ],
    )

    srt = build_srt_subtitles(tr)
    assert "00:00:00," in srt
    assert "Welcome to BNI Hyundai" in srt

    xml_str = build_fcpxml_timeline(
        project_name="BNI Hyundai",
        edl=edl,
        composition=comp,
        asset_paths={"asset_1": src_a},
        stitched_transcript=tr,
    )
    assert 'version="1.10"' in xml_str
    parsed = ET.fromstring(xml_str.split("<!DOCTYPE fcpxml>\n", 1)[1])
    assert parsed.tag == "fcpxml"
    assert len(parsed.findall(".//asset-clip")) >= 2
