"""Regression tests for neural-matting gating, per-window head-motion guard, render-time swap, and visual fixes."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from app.core.adaptive_style_engine import assess_window_matting_safety
from app.core.ae_fullscreen_styles import _normalize_flow_icon, render_ae_signal_flow_diagram
from app.core.caption_curator import simplify_for_five_year_old
from app.core.color_palettes import PALETTES_BY_ID, active_studio_palette_context
from app.core.ffmpeg_utils import run_ffmpeg
from app.core.render_primitives import EffectRenderContext
from app.core.simple_colorful_presets_lib import draw_rough_circle_rgba
from app.schemas.composition import CompositionDocument, CompositionEvent, EventPosition
from app.schemas.edl import Resolution
from app.schemas.visual_analysis import FrameVisualTelemetry, VisualAnalysisDocument
from app.services.effect_registry import EffectRegistry
from app.services.folder_vault import FolderVaultIndex, VaultClipEntry, search_vault_folders
from app.services.render_engine import _apply_render_time_matting_safety_guard


def _make_clean_studio_video(path: Path, *, duration_sec: float = 2.0) -> None:
    """Create a bright studio background with a crisp dark silhouette in the center (high contrast separation)."""
    w, h, fps = 360, 640, 10
    frames_dir = path.parent / f"{path.stem}_frames"
    frames_dir.mkdir(exist_ok=True)
    frame = np.full((h, w, 3), (234, 238, 244), dtype=np.uint8)
    # Realistic clean studio silhouette aligned with face_box_norm=[0.35, 0.24, 0.30, 0.22]
    cv2.ellipse(frame, (180, 220), (52, 66), 0, 0, 360, (125, 160, 200), -1)
    cv2.ellipse(frame, (180, 172), (54, 28), 0, 180, 360, (24, 22, 20), -1)
    cv2.rectangle(frame, (100, 290), (260, 520), (55, 45, 40), -1)
    img_p = frames_dir / "still.png"
    cv2.imwrite(str(img_p), frame)
    run_ffmpeg(
        [
            "-y",
            "-loop",
            "1",
            "-i",
            str(img_p),
            "-t",
            f"{duration_sec:.2f}",
            "-r",
            str(fps),
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-pix_fmt",
            "yuv420p",
            str(path),
        ]
    )


def test_window_matting_safety_rejects_when_no_neural_model_installed(tmp_path: Path, monkeypatch) -> None:
    vid = tmp_path / "studio.mp4"
    _make_clean_studio_video(vid)
    monkeypatch.setattr("app.services.visual_analysis.has_neural_matting_backend", lambda: False)
    va = VisualAnalysisDocument(
        project_id="p1",
        a_roll_version=1,
        sample_fps=2.0,
        width=360,
        height=640,
        duration_sec=2.0,
        frames=[
            FrameVisualTelemetry(timestamp_sec=0.3, face_box_norm=[0.34, 0.22, 0.32, 0.22], motion_energy=0.04),
            FrameVisualTelemetry(timestamp_sec=1.0, face_box_norm=[0.34, 0.22, 0.32, 0.22], motion_energy=0.04),
            FrameVisualTelemetry(timestamp_sec=1.7, face_box_norm=[0.34, 0.22, 0.32, 0.22], motion_energy=0.04),
        ],
    )
    res = assess_window_matting_safety(vid, 0.2, 1.8, visual_analysis=va, require_neural_model=True)
    assert res.matting_clean is False
    assert "neural matting" in res.reason.lower()


def test_window_matting_safety_rejects_moving_head_even_with_neural_model(tmp_path: Path, monkeypatch) -> None:
    vid = tmp_path / "studio_move.mp4"
    _make_clean_studio_video(vid)
    monkeypatch.setattr("app.services.visual_analysis.has_neural_matting_backend", lambda: True)
    va = VisualAnalysisDocument(
        project_id="p2",
        a_roll_version=1,
        sample_fps=2.0,
        width=360,
        height=640,
        duration_sec=2.0,
        frames=[
            FrameVisualTelemetry(timestamp_sec=0.3, face_box_norm=[0.24, 0.22, 0.32, 0.22], motion_energy=0.06),
            FrameVisualTelemetry(timestamp_sec=1.0, face_box_norm=[0.35, 0.24, 0.32, 0.22], motion_energy=0.09),
            FrameVisualTelemetry(timestamp_sec=1.7, face_box_norm=[0.46, 0.26, 0.32, 0.22], motion_energy=0.11),
        ],
    )
    res = assess_window_matting_safety(vid, 0.2, 1.8, visual_analysis=va, require_neural_model=True)
    assert res.matting_clean is False
    assert "movement" in res.reason.lower() or "head" in res.reason.lower()


def test_window_matting_safety_passes_steady_high_contrast_subject_with_neural_model(
    tmp_path: Path, monkeypatch
) -> None:
    vid = tmp_path / "studio_steady.mp4"
    _make_clean_studio_video(vid)
    monkeypatch.setattr("app.services.visual_analysis.has_neural_matting_backend", lambda: True)
    va = VisualAnalysisDocument(
        project_id="p3",
        a_roll_version=1,
        sample_fps=2.0,
        width=360,
        height=640,
        duration_sec=2.0,
        frames=[
            FrameVisualTelemetry(timestamp_sec=0.3, face_box_norm=[0.35, 0.24, 0.30, 0.22], motion_energy=0.03),
            FrameVisualTelemetry(timestamp_sec=1.0, face_box_norm=[0.352, 0.241, 0.30, 0.22], motion_energy=0.04),
            FrameVisualTelemetry(timestamp_sec=1.7, face_box_norm=[0.351, 0.240, 0.30, 0.22], motion_energy=0.03),
        ],
    )
    res = assess_window_matting_safety(vid, 0.2, 1.8, visual_analysis=va, require_neural_model=True)
    assert res.matting_clean is True


def test_render_time_matting_safety_guard_swaps_cutouts_to_ae(tmp_path: Path, monkeypatch) -> None:
    vid = tmp_path / "render_guard.mp4"
    _make_clean_studio_video(vid)
    monkeypatch.setattr("app.services.visual_analysis.has_neural_matting_backend", lambda: False)
    reg = EffectRegistry()

    comp = CompositionDocument(
        project_id="proj_guard",
        composition_version=1,
        master_cut_version=1,
        resolution=Resolution(width=720, height=1280),
        fps=30.0,
        events=[
            CompositionEvent(
                event_id="ev_disc",
                effect_id="ec_behind_head_disc",
                track="behind_subject",
                start_sec=0.2,
                end_sec=1.8,
                position=EventPosition(anchor="behind_subject", x_norm=0.5, y_norm=0.35),
                parameters={"headline": "VOICE COMMAND"},
            ),
            CompositionEvent(
                event_id="ev_google",
                effect_id="ag_behind_head_google",
                track="behind_subject",
                start_sec=0.2,
                end_sec=1.8,
                position=EventPosition(anchor="behind_subject", x_norm=0.5, y_norm=0.35),
                parameters={"query": "Built-in Apps"},
            ),
            CompositionEvent(
                event_id="ev_flow",
                effect_id="ae_signal_flow_diagram",
                track="motion_graphics",
                start_sec=0.2,
                end_sec=1.8,
                position=EventPosition(anchor="top_band", x_norm=0.5, y_norm=0.16),
                parameters={"headline": "VOICE FLOW", "layout": "hud_overlay"},
            ),
        ],
    )
    guarded = _apply_render_time_matting_safety_guard(comp, vid, reg, visual_analysis=None)
    by_id = {e.event_id: e for e in guarded.events}
    assert by_id["ev_disc"].effect_id in ("ae_kinetic_title_slate", "ae_editorial_quote_card")
    assert by_id["ev_disc"].track == "motion_graphics"
    assert by_id["ev_disc"].position.anchor == "full_frame"
    assert by_id["ev_google"].effect_id in ("ae_kinetic_title_slate", "ae_editorial_quote_card")
    assert by_id["ev_google"].track == "motion_graphics"
    # Non-cutout AE flow stays intact!
    assert by_id["ev_flow"].effect_id == "ae_signal_flow_diagram"


def test_rough_circle_keeps_full_three_word_phrase() -> None:
    assert simplify_for_five_year_old("100% HANDS FREE", max_words=4) == "100% HANDS FREE"
    canvas = Image.new("RGBA", (360, 640), (0, 0, 0, 0))
    ctx = EffectRenderContext(width=360, height=640, fps=30.0, duration_sec=3.0)
    ctx.current_frame_bgr = np.full((640, 360, 3), 40, dtype=np.uint8)
    ev = CompositionEvent(
        event_id="ev_rc",
        effect_id="rough_circle_highlight",
        track="motion_graphics",
        start_sec=0.0,
        end_sec=3.0,
        position=EventPosition(anchor="top_band", x_norm=0.5, y_norm=0.16),
        parameters={"text": "100% HANDS FREE"},
    )
    draw_rough_circle_rgba(canvas, 0.5, 15, ev, ctx)
    assert np.array(canvas)[..., 3].max() > 180


def test_ae_signal_flow_icon_aliases_and_render() -> None:
    assert _normalize_flow_icon("cpu", "AI ENGINE") == "ai"
    assert _normalize_flow_icon("climate", "AC") == "ac"
    assert _normalize_flow_icon("sensor", "ADAS") == "radar"
    assert _normalize_flow_icon("unknown_custom_token", "AC TURNED ON") == "check"

    pal = PALETTES_BY_ID["ch_09_amethyst_velvet"]
    with active_studio_palette_context(pal.id):
        base = np.full((640, 360, 3), (34, 38, 46), dtype=np.uint8)
        ctx = EffectRenderContext(
            width=360, height=640, fps=30.0, duration_sec=5.0, adaptive_style=pal.to_adaptive_dict()
        )
        ctx.current_frame_bgr = base
        ev = CompositionEvent(
            event_id="ev_cpu_icon",
            effect_id="ae_signal_flow_diagram",
            track="motion_graphics",
            start_sec=0.0,
            end_sec=5.0,
            position=EventPosition(anchor="top_band", x_norm=0.5, y_norm=0.16),
            parameters={
                "headline": "LIVE VOICE EXECUTION",
                "layout": "hud_overlay",
                "nodes": ["VOICE MIC", "AI ENGINE", "CLIMATE CTRL", "AC TURNED ON"],
                "icons": ["mic", "cpu", "car", "check"],
            },
        )
        out = render_ae_signal_flow_diagram(base.copy(), 0.55, 30, ev, ctx)
        assert out.shape == (640, 360, 3)


def test_folder_vault_rejects_generic_car_clip_when_query_requests_windows(tmp_path: Path) -> None:
    broll_dir = tmp_path / "broll vinfast"
    broll_dir.mkdir()
    clip_p = broll_dir / "1203_2_broll_car_infotainment_voice_contr_0011s_0020s.mp4"
    clip_p.write_bytes(b"fake_broll_bytes")
    intel_dir = broll_dir / "_ai_folder_intelligence"
    intel_dir.mkdir()

    idx = FolderVaultIndex(
        folder_path=str(broll_dir),
        intel_dir=str(intel_dir),
        folder_category="broll",
        total_clips=1,
        broll_count=1,
        clips=[
            VaultClipEntry(
                clip_id="b1",
                fingerprint="fp_b1",
                filename=clip_p.name,
                file_path=str(clip_p),
                folder_category="broll",
                triage_bucket="pure_broll_silent",
                usable_as_broll=True,
                visual_summary="Close-up of electric car infotainment touchscreen showing voice control menu",
                tags=["electric", "car", "infotainment", "voice", "control"],
            )
        ],
    )
    (intel_dir / "folder_index.json").write_text(json.dumps(idx.model_dump(mode="json")), encoding="utf-8")

    # Query explicitly asks for power windows rolling down — must NOT match an infotainment touchscreen clip!
    hit = search_vault_folders(
        "electric car power windows rolling down automatically luxury interior",
        broll_folder=broll_dir,
    )
    assert hit is None
