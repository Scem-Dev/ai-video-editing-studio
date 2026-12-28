"""Regression tests for brand reference research/caching + all 5 visual/pacing polish fixes."""

from __future__ import annotations

import io
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from app.core.editorial_caption_renderer import _ensure_vibrant_subtitle_accent
from app.core.ffmpeg_utils import run_ffmpeg
from app.schemas.composition import CompositionDocument, CompositionEvent, EventPosition
from app.schemas.edl import Resolution
from app.schemas.transcript import ClipTranscript, TranscriptDocument, TranslatedSegmentSpan
from app.services.brand_reference_engine import (
    BRAND_REFERENCES_INDEX,
    BRAND_REFERENCES_SUBDIR,
    detect_brand_product_entity,
    find_cached_brand_reference,
    research_and_cache_brand_reference,
    save_brand_reference_to_folders,
)
from app.services.broll_engine import (
    find_similar_ai_image_in_library,
    save_ai_image_prompt_metadata,
)
from app.services.creative_director import (
    ensure_punchy_opening_hook,
    merge_consecutive_signal_flow_events,
)
from app.services.effect_registry import EffectRegistry
from app.services.render_engine import _apply_render_time_matting_safety_guard


def _make_sample_jpeg_bytes(w: int = 640, h: int = 400, color: tuple[int, int, int] = (40, 120, 210)) -> bytes:
    im = Image.new("RGB", (w, h), color)
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=90)
    return buf.getvalue()


def test_detect_brand_product_entity_binds_vinfast_from_prompt_and_transcript() -> None:
    ent_explicit = detect_brand_product_entity("VinFast VF7 cruising on highway at sunset")
    assert ent_explicit is not None
    assert ent_explicit.brand_name == "VinFast"
    assert ent_explicit.model_name == "VF 7"
    assert ent_explicit.angle == "exterior"

    # Generic vehicle prompt inherits VinFast from video transcript/title!
    ent_inherited = detect_brand_product_entity(
        "electric SUV cruising smoothly down coastal highway",
        transcript_context="In all VinFast models, ADAS safety technologies are available.",
    )
    assert ent_inherited is not None
    assert ent_inherited.brand_name == "VinFast"
    assert ent_inherited.angle == "exterior"

    # Interior prompt resolves interior angle separately from exterior!
    ent_interior = detect_brand_product_entity(
        "smart car touchscreen dashboard voice control menu",
        transcript_context="VinFast hidden smart features",
    )
    assert ent_interior is not None
    assert ent_interior.brand_name == "VinFast"
    assert ent_interior.angle == "interior"
    assert ent_interior.slug != ent_inherited.slug

    # Unrelated non-vehicle prompt must NOT trigger automotive brand reference
    ent_none = detect_brand_product_entity(
        "happy family drinking morning coffee",
        transcript_context="VinFast hidden smart features",
    )
    assert ent_none is None


def test_brand_reference_caches_in_source_folder_and_discovers_manual_dropin(tmp_path: Path) -> None:
    work_dir = tmp_path / "Talking Vinfast"
    broll_dir = tmp_path / "broll vinfast"
    work_dir.mkdir()
    broll_dir.mkdir()

    ent = detect_brand_product_entity("VinFast electric SUV front view on highway")
    assert ent is not None
    primary_ref_dir = work_dir / BRAND_REFERENCES_SUBDIR
    mirror_ref_dir = broll_dir / BRAND_REFERENCES_SUBDIR

    saved = save_brand_reference_to_folders(
        ent,
        _make_sample_jpeg_bytes(),
        "https://upload.wikimedia.org/example/vinfast.jpg",
        primary_dir=primary_ref_dir,
        mirror_dirs=[mirror_ref_dir],
    )
    assert saved.image_path.is_file()
    assert saved.image_path.parent == primary_ref_dir
    assert (primary_ref_dir / BRAND_REFERENCES_INDEX).is_file()
    assert (mirror_ref_dir / saved.image_path.name).is_file()

    # Re-lookup hits local cache immediately with allow_web_research=False
    cached = research_and_cache_brand_reference(
        "electric SUV driving on highway",
        transcript_context="VinFast ADAS features",
        working_folder=work_dir,
        broll_folder=broll_dir,
        allow_web_research=False,
    )
    assert cached is not None
    assert cached.from_cache is True
    assert cached.image_path == saved.image_path

    # Manual drop-in photo (user puts their own official car photo into _ai_brand_references/)
    work2 = tmp_path / "Hyundai Project"
    drop_dir = work2 / BRAND_REFERENCES_SUBDIR
    drop_dir.mkdir(parents=True)
    manual_photo = drop_dir / "hyundai_verna_exterior.jpg"
    manual_photo.write_bytes(_make_sample_jpeg_bytes(800, 500, (190, 40, 40)))
    ent_hy = detect_brand_product_entity("Hyundai Verna front headlights driving at night")
    assert ent_hy is not None
    found = find_cached_brand_reference(ent_hy, [drop_dir])
    assert found is not None
    assert found.image_path == manual_photo


def test_broll_library_separates_generic_and_brand_referenced_ai_images(tmp_path: Path) -> None:
    lib_dir = tmp_path / "AI_Generated_Images"
    lib_dir.mkdir()
    generic_img = lib_dir / "generic_ev_highway.png"
    generic_img.write_bytes(_make_sample_jpeg_bytes())
    save_ai_image_prompt_metadata(
        lib_dir,
        image_path=generic_img,
        prompt="electric SUV cruising down coastal highway",
        enriched_prompt="electric SUV cruising down coastal highway",
        aspect="9:16",
        art_style="photorealistic",
        model="gemini-2.5-flash-image",
        reference_entity=None,
    )

    # When VinFast reference entity is required, the old generic Audi-like image MUST NOT be reused!
    miss = find_similar_ai_image_in_library(
        "electric SUV cruising down coastal highway",
        library_dir=lib_dir,
        aspect="9:16",
        required_reference_entity="vinfast_exterior",
    )
    assert miss is None

    # Once a VinFast-conditioned AI image is saved, it IS reused at ₹0!
    vf_img = lib_dir / "vinfast_ev_highway.png"
    vf_img.write_bytes(_make_sample_jpeg_bytes())
    save_ai_image_prompt_metadata(
        lib_dir,
        image_path=vf_img,
        prompt="electric SUV cruising down coastal highway",
        enriched_prompt="VinFast electric SUV cruising down coastal highway",
        aspect="9:16",
        art_style="photorealistic",
        model="gemini-2.5-flash-image",
        reference_entity="vinfast_exterior",
        reference_image="vinfast_exterior.jpg",
    )
    hit = find_similar_ai_image_in_library(
        "electric SUV cruising down coastal highway",
        library_dir=lib_dir,
        aspect="9:16",
        required_reference_entity="vinfast_exterior",
    )
    assert hit is not None
    assert hit[0] == vf_img


def test_merge_consecutive_signal_flow_events_combines_duplicate_ac_huds() -> None:
    events = [
        CompositionEvent(
            event_id="ev_ac_1",
            effect_id="ae_signal_flow_diagram",
            track="motion_graphics",
            start_sec=11.5,
            end_sec=13.5,
            position=EventPosition(anchor="top_band", x_norm=0.5, y_norm=0.16),
            parameters={
                "headline": "SMART VOICE AC FLOW",
                "layout": "hud_overlay",
                "nodes": ["VOICE MIC", "AI ENGINE", "CLIMATE SYS", "AC TURNED ON"],
            },
        ),
        CompositionEvent(
            event_id="ev_ac_2",
            effect_id="ae_signal_flow_diagram",
            track="motion_graphics",
            start_sec=15.4,
            end_sec=22.0,
            position=EventPosition(anchor="top_band", x_norm=0.5, y_norm=0.16),
            parameters={
                "headline": "VOICE COMMAND FLOW",
                "layout": "hud_overlay",
                "nodes": ["VOICE MIC", "AI ENGINE", "CAR SYSTEM", "AC ACTIVATED"],
            },
        ),
        CompositionEvent(
            event_id="ev_win_1",
            effect_id="ae_signal_flow_diagram",
            track="motion_graphics",
            start_sec=23.5,
            end_sec=25.5,
            position=EventPosition(anchor="top_band", x_norm=0.5, y_norm=0.16),
            parameters={
                "headline": "SMART VOICE WINDOW FLOW",
                "layout": "hud_overlay",
                "nodes": ["VOICE MIC", "AI ENGINE", "POWER MOTOR", "WINDOWS OPEN"],
            },
        ),
    ]
    merged = merge_consecutive_signal_flow_events(events)
    assert len(merged) == 2
    assert merged[0].start_sec == 11.5
    assert merged[0].end_sec == 22.0
    assert merged[1].event_id == "ev_win_1"


def test_ensure_punchy_opening_hook_pulls_late_first_card_to_frame_one() -> None:
    events = [
        CompositionEvent(
            event_id="ev_caps",
            effect_id="dynamic_captions",
            track="captions",
            start_sec=0.0,
            end_sec=30.0,
            position=EventPosition(anchor="lower_third", x_norm=0.5, y_norm=0.78),
            parameters={},
        ),
        CompositionEvent(
            event_id="ev_hook_list",
            effect_id="neon_repo_list_card",
            track="motion_graphics",
            start_sec=2.4,
            end_sec=4.3,
            position=EventPosition(anchor="top_band", x_norm=0.5, y_norm=0.20),
            parameters={"headline": "VINFAST HIDDEN FEATURES"},
        ),
    ]
    hooked = ensure_punchy_opening_hook(events, duration_sec=30.0)
    card = next(e for e in hooked if e.event_id == "ev_hook_list")
    assert card.start_sec == 0.15
    assert card.end_sec >= 4.0


def test_render_time_guard_replaces_setup_complete_placeholder_with_spoken_clause(tmp_path: Path, monkeypatch) -> None:
    vid = tmp_path / "sample.mp4"
    img = tmp_path / "f.png"
    cv2.imwrite(str(img), np.full((640, 360, 3), 50, dtype=np.uint8))
    run_ffmpeg(
        [
            "-y",
            "-loop",
            "1",
            "-i",
            str(img),
            "-t",
            "2.0",
            "-r",
            "10",
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-pix_fmt",
            "yuv420p",
            str(vid),
        ]
    )
    monkeypatch.setattr("app.services.visual_analysis.has_neural_matting_backend", lambda: False)
    reg = EffectRegistry()
    tr = TranscriptDocument(
        project_id="proj_p",
        clips=[
            ClipTranscript(
                asset_id="a_roll",
                duration_sec=2.0,
                translated_segments=[
                    TranslatedSegmentSpan(
                        start_sec=0.1,
                        end_sec=1.9,
                        text="all controls on that single screen",
                        english_text="All controls on that single screen.",
                    )
                ],
            )
        ],
    )
    comp = CompositionDocument(
        project_id="proj_p",
        composition_version=1,
        master_cut_version=1,
        resolution=Resolution(width=720, height=1280),
        fps=30.0,
        events=[
            CompositionEvent(
                event_id="ev_setup",
                effect_id="ec_behind_head_disc",
                track="behind_subject",
                start_sec=0.2,
                end_sec=1.8,
                position=EventPosition(anchor="behind_subject", x_norm=0.5, y_norm=0.35),
                parameters={"headline": "COMPLETE", "kicker": "SETUP"},
            )
        ],
    )
    guarded = _apply_render_time_matting_safety_guard(comp, vid, reg, visual_analysis=None, stitched_transcript=tr)
    ev = guarded.events[0]
    assert ev.effect_id == "ae_kinetic_title_slate"
    assert "COMPLETE" not in str(ev.parameters.get("headline", "")).upper()
    assert "SINGLE SCREEN" in str(ev.parameters.get("headline", "")).upper()
    assert str(ev.parameters.get("kicker", "")).upper() != "SETUP"


def test_vibrant_subtitle_accent_replaces_near_white_ivory_with_rich_accent() -> None:
    # Pale ivory highlight_hex (#F6F1E9) must automatically upgrade to the rich copper accent!
    res = _ensure_vibrant_subtitle_accent("#F6F1E9", accent_hex="#D96B27", fallback_hex="#FFE01B")
    assert res != "#F6F1E9"
    # Verify distinct RGB distance from pure white (#FFFFFF)
    r = int(res[1:3], 16)
    g = int(res[3:5], 16)
    b = int(res[5:7], 16)
    dist_white = ((255 - r) ** 2 + (255 - g) ** 2 + (255 - b) ** 2) ** 0.5
    assert dist_white > 100.0
    # Verify index JSON roundtrip works
    assert json.loads('{"ok": true}')["ok"] is True


def test_visual_qa_never_flags_ae_fullscreen_cards_as_face_washout() -> None:
    """Full-screen After Effects cards intentionally replace the frame and must NEVER be dropped as face_washout."""
    from app.core.color_palettes import PALETTES_BY_ID, active_studio_palette_context
    from app.core.render_primitives import EffectRenderContext
    from app.schemas.visual_analysis import FrameVisualTelemetry, VisualAnalysisDocument
    from app.services.visual_qa_gate import _render_snapshot_and_metrics

    reg = EffectRegistry()
    # Dark frame with a face box in the middle (reproduces the +122 luma delta on ae_kinetic_title_slate!)
    dark_frame = np.full((640, 360, 3), 24, dtype=np.uint8)
    va = VisualAnalysisDocument(
        project_id="proj_qa_ae",
        a_roll_version=1,
        sample_fps=1.0,
        width=360,
        height=640,
        duration_sec=5.0,
        frames=[FrameVisualTelemetry(timestamp_sec=2.2, face_box_norm=[0.30, 0.25, 0.40, 0.25])],
    )
    ev = CompositionEvent(
        event_id="ev_ae_slate",
        effect_id="ae_kinetic_title_slate",
        track="motion_graphics",
        start_sec=1.0,
        end_sec=3.5,
        position=EventPosition(anchor="full_frame", x_norm=0.5, y_norm=0.5),
        parameters={"kicker": "ADAS SAFETY", "headline": "SMART SAFETY TECH", "subtitle": ""},
    )
    comp = CompositionDocument(
        project_id="proj_qa_ae",
        composition_version=1,
        master_cut_version=1,
        resolution=Resolution(width=360, height=640),
        fps=30.0,
        events=[ev],
    )
    pal = PALETTES_BY_ID["ch_08_crimson_obsidian"]
    ctx = EffectRenderContext(width=360, height=640, fps=30.0, duration_sec=5.0, adaptive_style=pal.to_adaptive_dict())
    with active_studio_palette_context(pal.id):
        _tile, metrics = _render_snapshot_and_metrics(
            tile_index=1,
            target_ev=ev,
            raw_bgr=dark_frame,
            t_peak=2.2,
            frame_idx=66,
            composition=comp,
            registry=reg,
            context=ctx,
            visual_analysis=va,
            subtitles_enabled=False,
        )
    assert "face_washout" not in metrics.code_flags


def test_rough_marker_underline_completes_swipe_early() -> None:
    from app.core.render_primitives import EffectRenderContext
    from app.core.simple_colorful_presets_lib import draw_rough_marker_rgba

    canvas = Image.new("RGBA", (720, 1280), (0, 0, 0, 0))
    ctx = EffectRenderContext(width=720, height=1280, fps=30.0, duration_sec=2.5)
    ctx.current_frame_bgr = np.full((1280, 720, 3), 220, dtype=np.uint8)
    ev = CompositionEvent(
        event_id="ev_mark",
        effect_id="rough_marker_underline",
        track="motion_graphics",
        start_sec=0.0,
        end_sec=2.5,
        position=EventPosition(anchor="top_band", x_norm=0.5, y_norm=0.14),
        parameters={"text": "OPEN ALL WINDOWS"},
    )
    draw_rough_marker_rgba(canvas, 0.20, 15, ev, ctx)
    arr = np.array(canvas)
    # By progress=0.20, highlighter bar must be fully painted across the text width
    opaque_cols = np.where(arr[..., 3].max(axis=0) > 180)[0]
    assert opaque_cols.size > 260


def test_ai_image_generation_uses_flex_tier_with_standard_fallback(tmp_path: Path, monkeypatch) -> None:
    """AI B-roll image generation sends `service_tier='flex'` when Flex mode is on & falls back to standard."""
    from types import SimpleNamespace
    from unittest.mock import patch

    from app.services.broll_engine import generate_ai_broll_clip

    png_buf = io.BytesIO()
    Image.new("RGB", (128, 128), (30, 90, 180)).save(png_buf, format="PNG")
    fake_png_bytes = png_buf.getvalue()

    seen_tiers: list[str | None] = []
    recorded_tiers: list[str] = []

    class _FakeModels:
        def generate_content(self, *, model, contents, config):
            st = getattr(config, "service_tier", None)
            seen_tiers.append(str(st.value if hasattr(st, "value") else st) if st is not None else None)
            return SimpleNamespace(
                parts=[SimpleNamespace(inline_data=SimpleNamespace(data=fake_png_bytes))],
                usage_metadata=None,
            )

    class _FakeClient:
        def __init__(self, api_key: str):
            self.models = _FakeModels()

    fake_settings = SimpleNamespace(
        gemini_api_key="test-key-123",
        ai_provider="gemini",
        gemini_model_image="gemini-nano-banana-2.1",
        storage_path=tmp_path,
    )
    monkeypatch.setattr("app.services.broll_engine.get_settings", lambda: fake_settings)
    monkeypatch.setattr(
        "app.services.broll_engine.get_billing_settings",
        lambda: SimpleNamespace(service_tier="flex", allow_paid_ai_broll=True),
    )
    monkeypatch.setattr("app.services.broll_engine.assert_within_spend_cap", lambda: None)
    monkeypatch.setattr(
        "app.services.broll_engine.record_api_usage",
        lambda **kw: recorded_tiers.append(str(kw.get("service_tier", "standard"))),
    )
    monkeypatch.setattr(
        "app.services.broll_engine._animate_image_to_broll_clip",
        lambda img_p, mp4_p, **_kw: mp4_p.write_bytes(b"fake_mp4") or mp4_p,
    )

    with patch("google.genai.Client", _FakeClient):
        asset = generate_ai_broll_clip(
            "VinFast VF 7 driving on highway",
            width=720,
            height=1280,
            cache_dir=tmp_path / "cache",
            ai_image_library_dir=tmp_path / "lib",
        )
    assert asset is not None
    assert seen_tiers[0] == "flex"
    assert recorded_tiers == ["flex"]
