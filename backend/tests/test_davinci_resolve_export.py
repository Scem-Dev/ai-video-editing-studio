"""End-to-end tests for the DaVinci Resolve Non-Destructive Editable Package Exporter."""

from __future__ import annotations

import zipfile
from pathlib import Path
from xml.etree import ElementTree as ET

import cv2
import numpy as np

from app.core.ffmpeg_utils import probe_media, run_ffmpeg
from app.schemas.composition import AudioMixConfig, CompositionDocument, CompositionEvent, EventPosition, SFXEvent
from app.schemas.edl import EDLClip, MasterCutEDL, Resolution
from app.schemas.transcript import ClipTranscript, TranscriptDocument, WordTimestamp
from app.services.davinci_exporter import (
    export_davinci_resolve_package,
    export_studio_color_luts,
    zip_davinci_package,
)
from app.services.effect_registry import EffectRegistry


def _make_sample_video(path: Path, *, width: int = 360, height: int = 640, duration: float = 4.0) -> Path:
    run_ffmpeg(
        [
            "-y",
            "-f",
            "lavfi",
            "-i",
            f"color=c=0x1e3a5f:s={width}x{height}:r=24:d={duration}",
            "-f",
            "lavfi",
            "-i",
            f"sine=frequency=330:duration={duration}",
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            str(path),
        ]
    )
    return path


def test_studio_color_cube_luts_valid_33x33x33(tmp_path: Path) -> None:
    active_name, lut_files = export_studio_color_luts(tmp_path / "luts", visual_style_mode="ai_all_combined")
    assert active_name == "01_ACTIVE_Agency_Warm_Studio.cube"
    assert len(lut_files) == 3

    active_txt = (tmp_path / "luts" / active_name).read_text(encoding="utf-8").splitlines()
    assert any(ln.startswith("LUT_3D_SIZE 33") for ln in active_txt)
    triplets = [ln.split() for ln in active_txt if ln and ln[0].isdigit()]
    assert len(triplets) == 33 * 33 * 33
    # Verify values are normalized floats in [0, 1] and not raw identity
    mid_r, mid_g, mid_b = (float(x) for x in triplets[len(triplets) // 2])
    assert 0.0 <= mid_r <= 1.0 and 0.0 <= mid_g <= 1.0 and 0.0 <= mid_b <= 1.0
    assert (mid_r, mid_g, mid_b) != (0.5, 0.5, 0.5)


def test_full_davinci_resolve_package_multicut_and_single_aroll(tmp_path: Path) -> None:
    cam1 = _make_sample_video(tmp_path / "cam_original_01.mp4", duration=4.0)
    broll_dir = tmp_path / "broll_vault"
    (broll_dir / "AI_Generated_Images").mkdir(parents=True)
    ai_png = broll_dir / "AI_Generated_Images" / "office_desk_abcd1234.png"
    cv2.imwrite(str(ai_png), np.full((640, 360, 3), (60, 120, 180), dtype=np.uint8))
    broll_mp4 = _make_sample_video(tmp_path / "ai_broll_abcd1234_360x640_2.0s.mp4", duration=2.0)

    edl = MasterCutEDL(
        project_id="proj_dv",
        approved_script_version=1,
        fps=24,
        resolution=Resolution(width=360, height=640),
        total_duration_sec=3.5,
        clips=[
            EDLClip(
                cut_id="c1",
                segment_id="seg_1",
                order=0,
                source_asset_id="cam1",
                source_in_sec=0.2,
                source_out_sec=2.0,
                timeline_in_sec=0.0,
                timeline_out_sec=1.7,
                speed_ratio=1.06,
            ),
            EDLClip(
                cut_id="c2",
                segment_id="seg_2",
                order=1,
                source_asset_id="cam1",
                source_in_sec=2.1,
                source_out_sec=3.9,
                timeline_in_sec=1.7,
                timeline_out_sec=3.5,
                speed_ratio=1.0,
            ),
        ],
    )
    comp = CompositionDocument(
        project_id="proj_dv",
        composition_version=2,
        master_cut_version=1,
        fps=24,
        resolution=Resolution(width=360, height=640),
        adaptive_style={
            "visual_style_mode": "ai_all_combined",
            "color_palette_id": "ch_02_midnight_gold",
            "highlight_hex": "#F3C623",
        },
        audio_mix=AudioMixConfig(
            music_track_id="minimal_pulse_bed",
            music_base_db=-18.0,
            sfx_events=[
                SFXEvent(sfx_id="whoosh_soft", timestamp_sec=0.5, gain_db=-14.0),
                SFXEvent(sfx_id="agency_ui_pop", timestamp_sec=2.1, gain_db=-12.0),
            ],
        ),
        events=[
            CompositionEvent(
                event_id="evt_br_01",
                effect_id="b_roll_overlay",
                track="b_roll",
                start_sec=0.5,
                end_sec=1.6,
                position=EventPosition(anchor="full_frame", x_norm=0.5, y_norm=0.5),
                parameters={"media_path": str(broll_mp4), "insert_mode": "overlay_muted"},
            ),
            CompositionEvent(
                event_id="evt_mg_card",
                effect_id="ge_swiss_grid",
                track="motion_graphics",
                start_sec=1.7,
                end_sec=2.4,
                position=EventPosition(anchor="top_band", x_norm=0.5, y_norm=0.16),
                parameters={"chapter": "01", "headline": "CLEAR PLAN", "signal_note": "STEP 1"},
            ),
            CompositionEvent(
                event_id="evt_ae_slate",
                effect_id="ae_kinetic_title_slate",
                track="motion_graphics",
                start_sec=2.5,
                end_sec=3.2,
                position=EventPosition(anchor="full_frame", x_norm=0.5, y_norm=0.5),
                parameters={"kicker": "INSIGHT", "headline": "BUILD REAL TRUST"},
            ),
        ],
    )
    tr = TranscriptDocument(
        project_id="proj_dv",
        clips=[
            ClipTranscript(
                asset_id="stitched",
                duration_sec=3.5,
                words=[
                    WordTimestamp(id="w1", text="Build", start_sec=0.1, end_sec=0.5),
                    WordTimestamp(id="w2", text="real", start_sec=0.5, end_sec=0.9),
                    WordTimestamp(id="w3", text="business", start_sec=0.9, end_sec=1.4),
                    WordTimestamp(id="w4", text="trust", start_sec=1.4, end_sec=1.9),
                    WordTimestamp(id="w5", text="every", start_sec=2.0, end_sec=2.5),
                    WordTimestamp(id="w6", text="single", start_sec=2.5, end_sec=2.9),
                    WordTimestamp(id="w7", text="day", start_sec=2.9, end_sec=3.3),
                ],
            )
        ],
    )

    registry = EffectRegistry()
    pkg_dir = tmp_path / "DaVinci_Resolve_Exports" / "01_Test_MultiCut_DaVinci_Resolve"
    manifest = export_davinci_resolve_package(
        package_dir=pkg_dir,
        project_name="Test MultiCut",
        edl=edl,
        composition=comp,
        asset_paths={"cam1": cam1},
        a_roll_path=cam1,
        stitched_transcript=tr,
        registry=registry,
        broll_folder=broll_dir,
        render_alpha_overlays=True,
    )

    assert manifest["luts_count"] == 3
    assert manifest["broll_clips_count"] == 1
    assert manifest["ai_images_count"] == 1
    assert manifest["alpha_overlay_clips_count"] == 2
    assert manifest["sfx_files_count"] == 2
    assert manifest["has_music_bed"] is True
    assert manifest["has_enhanced_voice_stem"] is True

    # Verify transparent ProRes 4444 MOVs exist and are valid playable video streams
    movs = list((pkg_dir / "03_Motion_Graphics_Alpha_MOV").glob("*.mov"))
    assert len(movs) == 2
    for mv in movs:
        info = probe_media(mv)
        assert info.width == 360 and info.height == 640 and info.duration_sec > 0.3

    # Verify FCPXML structure: valid XML, multi-cut spine with timeMap, B-roll lane 1, Alpha MOV lane 2,
    # editable titles lane 4, SFX lane -1, music lane -2, voice stem lane -3, and LUT marker!
    fcpxml_path = Path(manifest["fcpxml_path"])
    root = ET.fromstring(fcpxml_path.read_text(encoding="utf-8"))
    assert root.attrib.get("version") == "1.10"
    spine_clips = root.findall(".//spine/asset-clip")
    assert len(spine_clips) == 2
    assert spine_clips[0].find("timeMap") is not None
    lanes = {el.attrib.get("lane") for el in root.findall(".//spine/asset-clip/asset-clip")}
    assert {"1", "2", "-1", "-2", "-3"}.issubset(lanes)
    titles = root.findall(".//spine/asset-clip/title")
    assert len(titles) >= 1 and titles[0].attrib.get("lane") == "4"
    markers = [m.attrib.get("value", "") for m in root.findall(".//marker")]
    assert any("[LUT]" in v for v in markers)

    # Verify ZIP archive creation
    zip_out = zip_davinci_package(pkg_dir, tmp_path / "bundle.zip")
    assert zip_out.is_file()
    with zipfile.ZipFile(zip_out, "r") as zf:
        names = zf.namelist()
        assert any(n.endswith("_DaVinci_Resolve.fcpxml") for n in names)
        assert any(n.endswith(".cube") for n in names)
        assert any(n.endswith(".mov") for n in names)
        assert any(n.endswith(".srt") for n in names)

    # Also verify Single Stitched A-Roll pipeline (`edl=None`, `original_a_roll_path=cam1`) works cleanly!
    pkg_single = tmp_path / "DaVinci_Resolve_Exports" / "02_Single_ARoll_DaVinci_Resolve"
    m_single = export_davinci_resolve_package(
        package_dir=pkg_single,
        project_name="Single Stitched A-Roll",
        edl=None,
        composition=comp,
        asset_paths={},
        a_roll_path=cam1,
        original_a_roll_path=cam1,
        stitched_transcript=tr,
        registry=registry,
        render_alpha_overlays=False,
    )
    root_s = ET.fromstring(Path(m_single["fcpxml_path"]).read_text(encoding="utf-8"))
    assert len(root_s.findall(".//spine/asset-clip")) == 1
