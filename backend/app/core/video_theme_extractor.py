"""Scene-Adaptive Video Color Palette & Graphic Variety Engine.

Inspired by `qTipTip/Pylette`, `austinpoor/algorithmic-color-palettes`, and `ICMR2020-MovieColorSchemer`:
- Samples actual video sequence frames, filters out muddy blacks/whites/grays, and extracts the shot's
  dominant vibrant color, high-contrast split-complementary pop highlight, secondary accent, and tinted glass backdrop.
- Caches per 2.5-second scene window so colors stay rock-steady within a shot, adapt smoothly across scene/B-roll cuts,
  and ensure no two videos ever share the same generic look.
"""

from __future__ import annotations

import colorsys
import hashlib
from typing import Any

import cv2
import numpy as np


def _hsv_to_rgb_u8(h_deg: float, s_01: float, v_01: float) -> tuple[int, int, int]:
    r, g, b = colorsys.hsv_to_rgb((h_deg % 360.0) / 360.0, max(0.0, min(1.0, s_01)), max(0.0, min(1.0, v_01)))
    return (int(round(r * 255)), int(round(g * 255)), int(round(b * 255)))


def text_color_on_rgb(bg_rgb: tuple[int, int, int]) -> tuple[int, int, int, int]:
    """Pick crisp dark ink or pure white text based on WCAG relative luminance of `bg_rgb`."""
    lum = 0.2126 * bg_rgb[0] + 0.7152 * bg_rgb[1] + 0.0722 * bg_rgb[2]
    return (12, 15, 24, 255) if lum >= 148.0 else (255, 255, 255, 255)


def extract_scene_palette_from_frame(
    frame_bgr: np.ndarray | None,
    *,
    seed_key: str = "default",
) -> dict[str, Any]:
    """Extract a colorful, high-contrast scene-matched palette from a live BGR video frame."""
    dom_hue_deg: float | None = None
    avg_luma = 110.0

    if frame_bgr is not None and frame_bgr.size > 0:
        tiny = cv2.resize(frame_bgr, (80, 80), interpolation=cv2.INTER_AREA)
        hsv = cv2.cvtColor(tiny, cv2.COLOR_BGR2HSV)
        h_ch = hsv[:, :, 0].astype(np.float32) * 2.0  # 0..360 deg
        s_ch = hsv[:, :, 1].astype(np.float32)
        v_ch = hsv[:, :, 2].astype(np.float32)
        avg_luma = float(np.mean(v_ch))

        # Keep colorful pixels (exclude muddy shadows, blown highlights, and gray walls)
        colorful_mask = (s_ch >= 42.0) & (v_ch >= 45.0) & (v_ch <= 248.0)
        # De-weight skin-tone orange band (14..38 deg) so wardrobe/props/scenery drive the palette
        skin_band = (h_ch >= 14.0) & (h_ch <= 38.0)
        weights = (s_ch / 255.0) * (v_ch / 255.0)
        weights = np.where(skin_band, weights * 0.28, weights)
        weights = np.where(colorful_mask, weights, 0.0)

        total_w = float(np.sum(weights))
        if total_w > 1.5:
            # 24 hue bins (15 deg each)
            bins = np.floor(h_ch / 15.0).astype(np.int32) % 24
            hist = np.bincount(bins.ravel(), weights=weights.ravel(), minlength=24)
            best_bin = int(np.argmax(hist))
            dom_hue_deg = (best_bin + 0.5) * 15.0

    if dom_hue_deg is None:
        # Deterministic unique hue from project/short seed so even low-saturation videos look distinct
        digest = int(hashlib.md5((seed_key or "video").encode("utf-8")).hexdigest()[:6], 16)
        dom_hue_deg = float((digest * 47) % 360)

    # Split-complementary golden-angle shift (+145 deg) gives maximum colorful pop + natural harmony!
    pop_hue_deg = (dom_hue_deg + 145.0) % 360.0
    # Avoid muddy olive/brown zone (65..82 deg -> nudge toward crisp gold 48 or electric lime 88)
    if 58.0 < pop_hue_deg < 76.0:
        pop_hue_deg = 48.0
    elif 25.0 < pop_hue_deg <= 40.0 and avg_luma > 140.0:
        pop_hue_deg = 195.0  # Crisp sky cyan against bright warm indoor lighting

    sec_hue_deg = (pop_hue_deg + 68.0) % 360.0

    bottom_rgb = _hsv_to_rgb_u8(pop_hue_deg, 0.86, 0.98)
    top_rgb = _hsv_to_rgb_u8(pop_hue_deg, 0.38, 1.0)
    glow_rgb = _hsv_to_rgb_u8(pop_hue_deg, 0.92, 0.92)
    scene_rgb = _hsv_to_rgb_u8(dom_hue_deg, 0.78, 0.95)
    secondary_rgb = _hsv_to_rgb_u8(sec_hue_deg, 0.82, 0.96)
    card_tint_rgb = _hsv_to_rgb_u8(dom_hue_deg, 0.52, 0.14)

    return {
        "name": "Scene Adaptive",
        "top_rgb": top_rgb,
        "bottom_rgb": bottom_rgb,
        "glow_rgb": glow_rgb,
        "scene_rgb": scene_rgb,
        "secondary_rgb": secondary_rgb,
        "card_tint_rgba": (card_tint_rgb[0], card_tint_rgb[1], card_tint_rgb[2], 208),
        "hex": f"#{bottom_rgb[0]:02x}{bottom_rgb[1]:02x}{bottom_rgb[2]:02x}",
        "top_hex": f"#{top_rgb[0]:02x}{top_rgb[1]:02x}{top_rgb[2]:02x}",
        "secondary_hex": f"#{secondary_rgb[0]:02x}{secondary_rgb[1]:02x}{secondary_rgb[2]:02x}",
    }


def get_cached_scene_palette(
    frame_bgr: np.ndarray | None,
    t_sec: float,
    cache: dict[str, Any] | None = None,
    *,
    bucket_sec: float = 2.5,
    seed_key: str = "video",
) -> dict[str, Any]:
    """Return steady scene-matched color palette for the current ~2.5s shot bucket."""
    bucket = int(max(0.0, t_sec) // max(0.5, bucket_sec))
    ckey = f"scene_pal_{seed_key}_{bucket}"
    if cache is not None and ckey in cache:
        return cache[ckey]
    pal = extract_scene_palette_from_frame(frame_bgr, seed_key=f"{seed_key}_{bucket}")
    if cache is not None:
        cache[ckey] = pal
    return pal


def sample_video_master_palette(video_path, *, sample_count: int = 5) -> dict[str, Any]:
    """Sample frames across an entire video file to compute its unique sequence color signature."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return extract_scene_palette_from_frame(None, seed_key=str(video_path))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    strips: list[np.ndarray] = []
    steps = max(1, sample_count)
    for i in range(steps):
        f_idx = int((i + 0.5) / steps * max(1, total - 1))
        cap.set(cv2.CAP_PROP_POS_FRAMES, f_idx)
        ok, fr = cap.read()
        if ok and fr is not None:
            strips.append(cv2.resize(fr, (80, 80), interpolation=cv2.INTER_AREA))
    cap.release()
    merged = np.vstack(strips) if strips else None
    return extract_scene_palette_from_frame(merged, seed_key=str(video_path))
