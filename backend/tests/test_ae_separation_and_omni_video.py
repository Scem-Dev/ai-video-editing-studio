"""Tests for subject/background separation detection, After Effects full-screen skills, and Gemini Omni 1.2 Flash."""

from __future__ import annotations

import base64
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import cv2
import numpy as np

from app.core.adaptive_style_engine import score_frame_subject_separation
from app.core.color_palettes import PALETTES_BY_ID, active_studio_palette_context
from app.core.ffmpeg_utils import run_ffmpeg
from app.core.render_primitives import EffectRenderContext
from app.schemas.composition import CompositionEvent, EventPosition
from app.services.broll_engine import generate_veo_broll_clip
from app.services.effect_registry import get_effect_registry


def test_separation_detector_flags_dark_chair_and_allows_clean_studio():
    # 1. Clean high-contrast studio backdrop (bright uniform wall, dark-haired speaker, NO chair behind head)
    clean = np.full((640, 360, 3), (234, 238, 244), dtype=np.uint8)
    cv2.ellipse(clean, (180, 220), (52, 66), 0, 0, 360, (125, 160, 200), -1)
    cv2.ellipse(clean, (180, 172), (54, 28), 0, 180, 360, (24, 22, 20), -1)
    cv2.rectangle(clean, (100, 290), (260, 520), (55, 45, 40), -1)
    res_clean = score_frame_subject_separation(clean, face_box_norm=[0.35, 0.24, 0.30, 0.22])
    assert res_clean.matting_clean is True
    assert res_clean.separation_score >= 0.56

    # 2. Dark office chair / dark wall right behind dark hair -> MUST disable cutouts!
    chair = np.full((640, 360, 3), (28, 30, 34), dtype=np.uint8)
    cv2.ellipse(chair, (180, 220), (52, 66), 0, 0, 360, (125, 160, 200), -1)
    cv2.ellipse(chair, (180, 172), (54, 28), 0, 180, 360, (24, 22, 20), -1)
    cv2.rectangle(chair, (100, 290), (260, 520), (35, 32, 30), -1)
    res_chair = score_frame_subject_separation(chair, face_box_norm=[0.35, 0.24, 0.30, 0.22])
    assert res_chair.matting_clean is False


def test_after_effects_fullscreen_skills_register_and_render_both_orientations():
    reg = get_effect_registry()
    ae_cases = [
        (
            "ae_kinetic_title_slate",
            {"kicker": "CORE RULE", "headline": "BUILD REAL SYSTEMS", "subtitle": "Zero guesswork"},
        ),
        (
            "ae_split_stat_board",
            {"stat_value": "92%", "headline": "HIGHER TRUST", "subtitle": "VERIFIED DATA", "percent": 92},
        ),
        ("ae_step_timeline_card", {"headline": "3-STEP FORMULA", "items": ["HOOK FAST", "SHOW PROOF", "CLOSE STRONG"]}),
        (
            "ae_editorial_quote_card",
            {"kicker": "TAKEAWAY", "headline": "Clarity beats clutter", "left_label": "OLD", "right_label": "NEW"},
        ),
    ]

    pal = PALETTES_BY_ID["ch_02_midnight_gold"]
    with active_studio_palette_context(pal.id):
        for w, h in ((360, 640), (640, 360)):
            base = np.full((h, w, 3), (30, 30, 35), dtype=np.uint8)
            ctx = EffectRenderContext(
                width=w, height=h, fps=30.0, duration_sec=10.0, adaptive_style=pal.to_adaptive_dict()
            )
            ctx.current_frame_bgr = base
            for eid, params in ae_cases:
                item = reg.get(eid)
                assert item is not None, f"Missing {eid} in EffectRegistry"
                assert item.manifest.visual_requirements.requires_subject_mask is False
                mod = reg.load_python_renderer(eid)
                assert mod is not None and hasattr(mod, "apply_frame")
                ev = CompositionEvent(
                    event_id=f"ev_{eid}_{w}",
                    effect_id=eid,
                    track="motion_graphics",
                    start_sec=0.0,
                    end_sec=3.0,
                    position=EventPosition(anchor="full_frame", x_norm=0.5, y_norm=0.5),
                    parameters=params,
                )
                out = mod.apply_frame(base.copy(), 0.5, 15, ev, ctx)
                assert out.shape == (h, w, 3)
                assert int(np.abs(out.astype(np.int16) - base.astype(np.int16)).mean()) > 10


def test_gemini_omni_image_to_video_saves_and_reuses_from_library(tmp_path: Path):
    # Create a real tiny valid MP4 + seed PNG
    sample_mp4 = tmp_path / "sample_omni.mp4"
    run_ffmpeg(
        [
            "-y",
            "-f",
            "lavfi",
            "-i",
            "color=c=0x10375c:s=360x640:d=2.0:r=24",
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-pix_fmt",
            "yuv420p",
            str(sample_mp4),
        ]
    )
    mp4_b64 = base64.b64encode(sample_mp4.read_bytes()).decode("ascii")
    seed_png = tmp_path / "seed_office.png"
    cv2.imwrite(str(seed_png), np.full((320, 180, 3), (80, 120, 180), dtype=np.uint8))
    vid_lib = tmp_path / "B-Roll" / "AI_Generated_Videos"

    calls: list[dict] = []

    class _FakeInteractions:
        def create(self, **kwargs):
            calls.append(kwargs)
            return SimpleNamespace(output_video=SimpleNamespace(data=mp4_b64, uri=None))

    class _FakeClient:
        def __init__(self, api_key: str = ""):
            self.interactions = _FakeInteractions()

    fake_settings = SimpleNamespace(
        gemini_api_key="AIzaFakeTestKey123456",
        ai_provider="gemini",
        gemini_model_veo="gemini-omni-1.2-flash",
    )

    with (
        patch("app.services.broll_engine.get_settings", return_value=fake_settings),
        patch("app.services.broll_engine.assert_within_spend_cap"),
        patch("app.services.broll_engine.record_api_usage"),
        patch("app.services.broll_engine.record_cache_hit"),
        patch("google.genai.Client", _FakeClient),
    ):
        asset1 = generate_veo_broll_clip(
            "Modern Indian e-Sevai digital service desk with glowing laptop",
            duration_sec=5.0,
            width=720,
            height=1280,
            ai_video_library_dir=vid_lib,
            seed_image_path=seed_png,
        )
        assert asset1 is not None
        assert asset1.source == "ai_veo_video"
        assert asset1.path.is_file()
        assert asset1.path.parent == vid_lib
        assert len(calls) == 1
        assert calls[0]["model"] == "gemini-omni-1.2-flash"
        assert calls[0]["api_version"] == "v1beta"
        assert isinstance(calls[0]["input"], list) and calls[0]["input"][0]["type"] == "image"
        assert calls[0]["response_format"]["aspect_ratio"] == "9:16"
        assert calls[0]["response_format"]["duration"] == "5s"

        # Verify metadata index saved with `source_image`
        idx_data = json.loads((vid_lib / "_ai_video_prompts.json").read_text(encoding="utf-8"))
        vids_list = idx_data["videos"] if isinstance(idx_data, dict) else idx_data
        assert len(vids_list) == 1
        assert vids_list[0]["source_image"] == "seed_office.png"
        assert vids_list[0]["model"] == "gemini-omni-1.2-flash"

        # Second call with same/similar prompt MUST reuse saved MP4 with ZERO extra API calls!
        asset2 = generate_veo_broll_clip(
            "Modern Indian e-Sevai digital service desk with glowing laptop",
            duration_sec=5.0,
            width=720,
            height=1280,
            ai_video_library_dir=vid_lib,
            seed_image_path=seed_png,
        )
        assert asset2 is not None
        assert asset2.path == asset1.path
        assert len(calls) == 1
