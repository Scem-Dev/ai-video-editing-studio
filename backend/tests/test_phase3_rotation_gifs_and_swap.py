"""Phase 3 tests: Brand Profiles, 15-video graphic rotation & blacklist, preview GIFs, and eye-track punch-ins."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from app.schemas.visual_analysis import FrameVisualTelemetry, VisualAnalysisDocument
from app.services.brand_profiles import (
    delete_brand_profile,
    get_graphic_rotation_status,
    list_brand_profiles,
    record_rendered_video_effects,
    rotate_candidate_effects,
    set_effect_blacklist,
    upsert_brand_profile,
)
from app.services.effect_registry import get_effect_registry
from app.services.plugin_previews import ensure_plugin_preview_gif
from app.services.render_engine import _apply_eye_track_punchin


def test_brand_profiles_15_video_rotation_and_blacklist(tmp_path: Path) -> None:
    store = tmp_path / "storage"
    b = upsert_brand_profile(
        {
            "name": "BNI Hyundai",
            "default_broll_folder": str(tmp_path / "brolls"),
            "default_comedy_memes_folder": str(tmp_path / "memes"),
            "rotation_window_videos": 15,
        },
        storage_root=store,
    )
    assert any(item.brand_id == b.brand_id for item in list_brand_profiles(storage_root=store))

    # Simulate 10 consecutive videos using `big_number_pop` & `glass_lower_third` -> triggers cooldown!
    for i in range(10):
        record_rendered_video_effects(
            video_id=f"vid_{i}",
            effect_ids=["big_number_pop", "glass_lower_third"],
            brand_id=b.brand_id,
            storage_root=store,
        )
    set_effect_blacklist("vs_split_pill", blacklisted=True, brand_id=b.brand_id, storage_root=store)

    status = get_graphic_rotation_status(brand_id=b.brand_id, storage_root=store)
    assert "big_number_pop" in status["cooling_down"]
    assert "vs_split_pill" in status["blacklisted"]

    rotated = rotate_candidate_effects(
        ["dynamic_captions", "big_number_pop", "vs_split_pill", "donut_ring_stat"],
        [
            "dynamic_captions",
            "big_number_pop",
            "vs_split_pill",
            "donut_ring_stat",
            "colorful_meter_bar",
            "arrow_change_badge",
        ],
        brand_id=b.brand_id,
        storage_root=store,
    )
    assert "dynamic_captions" in rotated
    assert "big_number_pop" not in rotated
    assert "vs_split_pill" not in rotated
    assert "colorful_meter_bar" in rotated or "arrow_change_badge" in rotated

    assert delete_brand_profile(b.brand_id, storage_root=store) is True


def test_plugin_preview_gif_generation_and_eye_track_punchin() -> None:
    reg = get_effect_registry()
    gif_path = ensure_plugin_preview_gif("big_number_pop", registry=reg, num_frames=8)
    assert gif_path is not None
    assert gif_path.is_file()
    assert gif_path.stat().st_size > 512

    # Eye-track dynamic speaker punch-in returns valid resized frame at $0
    frame = np.full((360, 240, 3), 80, dtype=np.uint8)
    frame[100:180, 90:150] = (20, 200, 240)
    va = VisualAnalysisDocument(
        project_id="p_eye",
        a_roll_version=1,
        sample_fps=2.0,
        width=240,
        height=360,
        duration_sec=10.0,
        frames=[FrameVisualTelemetry(timestamp_sec=4.0, face_box_norm=[0.35, 0.25, 0.3, 0.25], eye_line_y_norm=0.34)],
    )
    zoomed = _apply_eye_track_punchin(frame, 4.2, va, has_active_broll=False)
    assert zoomed.shape == frame.shape
    assert not np.array_equal(zoomed, frame)
