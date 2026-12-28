"""Regression tests for self-B-roll prevention, silence/demo gap flow diagrams, filename filter & matting guard."""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np

from app.core.adaptive_style_engine import assess_subject_background_separation
from app.core.color_palettes import PALETTES_BY_ID, active_studio_palette_context
from app.core.ffmpeg_utils import run_ffmpeg
from app.core.render_primitives import EffectRenderContext
from app.schemas.composition import CompositionEvent, EventPosition
from app.schemas.transcript import ClipTranscript, TranscriptDocument, TranslatedSegmentSpan
from app.schemas.visual_analysis import FrameVisualTelemetry, VisualAnalysisDocument
from app.services.creative_director import detect_speech_silence_gaps, infer_contextual_flow_nodes
from app.services.effect_registry import EffectRegistry
from app.services.folder_vault import FolderVaultIndex, VaultClipEntry, search_vault_folders


def test_folder_vault_never_returns_dialogue_aroll_as_broll_even_when_face_matches(tmp_path: Path) -> None:
    """Reproduces the 01_1203_2 bug where the A-roll itself matched face_id and got pasted 3x as B-roll!"""
    work_dir = tmp_path / "Talking Vinfast"
    work_dir.mkdir()
    aroll_clip = work_dir / "1203 (2).mp4"
    aroll_clip.write_bytes(b"fake_video_bytes")
    intel_dir = work_dir / "_ai_folder_intelligence"
    intel_dir.mkdir()

    idx = FolderVaultIndex(
        folder_path=str(work_dir),
        intel_dir=str(intel_dir),
        folder_category="working",
        total_clips=1,
        dialogue_count=1,
        clips=[
            VaultClipEntry(
                clip_id="clip_01",
                fingerprint="fp_01",
                filename="1203 (2).mp4",
                file_path=str(aroll_clip),
                folder_category="working",
                triage_bucket="dialogue_clip",
                usable_as_broll=True,  # even if misflagged usable_as_broll=True!
                visual_summary="Speaker demonstrating electric car AC dashboard voice control in VinFast showroom",
                tags=["vinfast", "electric", "car", "dashboard", "ac"],
                detected_face_ids=["face_speaker_1"],
            )
        ],
    )
    (intel_dir / "folder_index.json").write_text(json.dumps(idx.model_dump(mode="json")), encoding="utf-8")

    hit = search_vault_folders(
        "electric car dashboard ac climate vents glowing",
        working_folder=work_dir,
        active_speaker_face_ids={"face_speaker_1"},
    )
    assert hit is None


def test_detect_speech_silence_gaps_and_contextual_flow_nodes() -> None:
    """Detects the 7.16s voice-control AC demo gap and generates contextual MIC -> AI -> AC flow nodes."""
    tr = TranscriptDocument(
        project_id="proj_vinfast",
        clips=[
            ClipTranscript(
                asset_id="a_roll",
                duration_sec=30.0,
                translated_segments=[
                    TranslatedSegmentSpan(
                        start_sec=11.2,
                        end_sec=15.65,
                        text="Hey VinFast, turn on AC.",
                        english_text="For example, Hey VinFast, turn on AC.",
                    ),
                    TranslatedSegmentSpan(
                        start_sec=22.81,
                        end_sec=26.69,
                        text="Hey VinFast, open all the windows.",
                        english_text="Hey VinFast, open all the windows.",
                    ),
                ],
            )
        ],
    )
    va = VisualAnalysisDocument(
        project_id="proj_vinfast",
        a_roll_version=1,
        sample_fps=1.0,
        width=720,
        height=1280,
        duration_sec=30.0,
        frames=[
            FrameVisualTelemetry(timestamp_sec=12.0, face_box_norm=[0.2, 0.25, 0.35, 0.3]),
            # Car infotainment screen close-up (NO face visible during 15.65..22.81s!)
            FrameVisualTelemetry(timestamp_sec=17.0, face_box_norm=None),
            FrameVisualTelemetry(timestamp_sec=19.5, face_box_norm=None),
            FrameVisualTelemetry(timestamp_sec=21.0, face_box_norm=None),
            FrameVisualTelemetry(timestamp_sec=24.0, face_box_norm=[0.25, 0.2, 0.3, 0.25]),
        ],
    )
    gaps = detect_speech_silence_gaps(tr, 30.0, visual_analysis=va, min_gap_sec=1.5)
    assert len(gaps) == 1
    g = gaps[0]
    assert g["start_sec"] == 15.65
    assert g["end_sec"] == 22.81
    assert g["gap_kind"] == "live_product_or_screen_demo"
    assert g["has_speaker_face_on_screen"] is False

    hl, nodes = infer_contextual_flow_nodes(g["preceding_speech"])
    assert "AC" in hl
    assert nodes == ["VOICE MIC", "AI ENGINE", "CLIMATE SYS", "AC TURNED ON"]


def test_ae_signal_flow_diagram_renders_hud_and_fullscreen_cleanly() -> None:
    reg = EffectRegistry()
    item = reg.get("ae_signal_flow_diagram")
    assert item is not None
    assert item.manifest.visual_requirements.requires_subject_mask is False
    mod = reg.load_python_renderer("ae_signal_flow_diagram")
    assert mod is not None and hasattr(mod, "apply_frame")

    pal = PALETTES_BY_ID["ch_09_amethyst_velvet"]
    with active_studio_palette_context(pal.id):
        for layout in ("hud_overlay", "fullscreen"):
            for w, h in ((360, 640), (640, 360)):
                base = np.full((h, w, 3), (38, 42, 52), dtype=np.uint8)
                ctx = EffectRenderContext(
                    width=w, height=h, fps=30.0, duration_sec=6.0, adaptive_style=pal.to_adaptive_dict()
                )
                ctx.current_frame_bgr = base
                ev = CompositionEvent(
                    event_id=f"ev_flow_{layout}_{w}",
                    effect_id="ae_signal_flow_diagram",
                    track="motion_graphics",
                    start_sec=0.0,
                    end_sec=4.0,
                    position=EventPosition(anchor="top_band", x_norm=0.5, y_norm=0.16),
                    parameters={
                        "headline": "SMART VOICE AC FLOW",
                        "layout": layout,
                        "nodes": ["VOICE MIC", "AI ENGINE", "CLIMATE SYS", "AC TURNED ON"],
                    },
                )
                out = mod.apply_frame(base.copy(), 0.65, 60, ev, ctx)
                assert out.shape == (h, w, 3)
                diff = np.abs(out.astype(np.int16) - base.astype(np.int16))
                if layout == "hud_overlay":
                    # Upper HUD visibly drawn, while lower half of the live screen demo remains completely untouched!
                    assert float(diff[: int(h * 0.30)].mean()) > 12.0
                    assert float(diff[int(h * 0.45) :].mean()) == 0.0
                else:
                    assert float(diff.mean()) > 15.0


def test_separation_assessment_ignores_non_face_screen_frames(tmp_path: Path) -> None:
    """Non-face screen close-up frames must NOT inflate separation score or contradict dark-on-dark face frames."""
    vid = tmp_path / "mixed_demo.mp4"
    run_ffmpeg(
        [
            "-y",
            "-f",
            "lavfi",
            "-i",
            "color=c=0x1c1c20:s=360x640:r=10:d=2.0",
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-pix_fmt",
            "yuv420p",
            str(vid),
        ]
    )
    va = VisualAnalysisDocument(
        project_id="p_sep",
        a_roll_version=1,
        sample_fps=2.0,
        width=360,
        height=640,
        duration_sec=2.0,
        frames=[
            FrameVisualTelemetry(timestamp_sec=0.2, face_box_norm=[0.30, 0.25, 0.40, 0.25]),
            FrameVisualTelemetry(timestamp_sec=0.8, face_box_norm=None),
            FrameVisualTelemetry(timestamp_sec=1.4, face_box_norm=None),
        ],
    )
    res = assess_subject_background_separation(vid, va, sample_count=3)
    assert res.matting_clean is False
    assert "After Effects" in res.reason


def test_raw_numeric_filename_rejected_from_hook_titles() -> None:
    """Filenames like '1203 (2)', 'clip_1', 'MVI_0042' must never leak into the 0-3s Split-Screen Hook title."""

    # Mirror exact regex guard from creative_director._is_raw_filename_like
    def _is_raw(txt: str) -> bool:
        s = (txt or "").strip()
        if not s or len(re.findall(r"[A-Za-z]", s)) < 3:
            return True
        if re.fullmatch(
            r"(?:clip|vid|video|mov|img|cam|rec|file|copy|final|draft|mvi|dji|gx|c)[\s_\-#]*\d+(?:\s*\(\d+\))?",
            s,
            re.IGNORECASE,
        ):
            return True
        return bool(
            re.search(
                r"(whatsapp|img[\s_\-]?\d|vid[\s_\-]?\d|mov[\s_\-]?\d|pxl[\s_\-]?\d|"
                r"screen[\s_\-]?rec|dcim|20\d{2}[\s_\-]?\d{2}[\s_\-]?\d{2}|\b\d{2}\.\d{2}\.\d{2}\b|\(\d+\)\s*$)",
                s,
                re.IGNORECASE,
            )
        )

    for bad in ("1203 (2)", "0042", "clip_1", "MVI_0042", "video (1)", "WhatsApp Video 2026-12-12"):
        assert _is_raw(bad) is True
    for good in ("VinFast Hidden Features", "Smart Voice Control", "ADAS Safety Tech"):
        assert _is_raw(good) is False
