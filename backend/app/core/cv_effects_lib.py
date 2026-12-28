"""Bespoke OpenCV & matting implementations for Phase 4 ffmpeg_cv plugins."""

from __future__ import annotations

import math

import cv2
import numpy as np

from app.core.render_primitives import (
    EffectRenderContext,
    composite_foreground_over,
    ease_in_out_cubic,
    ease_out_back,
    hex_to_rgba,
    zoom_and_crop,
)
from app.services.visual_analysis import compute_foreground_mask


def render_frame_break(frame_bgr: np.ndarray, progress: float, event, context: EffectRenderContext) -> np.ndarray:
    """Inset frame behind speaker while matted foreground speaker pops above the top border."""
    h, w = frame_bgr.shape[:2]
    enter = ease_out_back(min(1.0, progress * 3.5))
    accent = hex_to_rgba(str(event.parameters.get("accent_color", "#6366f1")))
    accent_bgr = (accent[2], accent[1], accent[0])
    pad_x = int(w * 0.14 * enter)
    pad_y = int(h * 0.16 * enter)

    bg = (frame_bgr.astype(np.float32) * 0.28).astype(np.uint8)
    # Inset framed window
    x1, y1 = pad_x, pad_y + int(h * 0.04)
    x2, y2 = w - pad_x, h - int(pad_y * 0.5)
    if x2 > x1 + 40 and y2 > y1 + 40:
        inset = cv2.resize(frame_bgr, (x2 - x1, y2 - y1))
        bg[y1:y2, x1:x2] = inset
        cv2.rectangle(bg, (x1, y1), (x2, y2), accent_bgr, max(4, int(h * 0.008)))

    mask = compute_foreground_mask(frame_bgr)
    return composite_foreground_over(bg, frame_bgr, mask)


def render_pull_back_reveal(frame_bgr: np.ndarray, progress: float, event, context: EffectRenderContext) -> np.ndarray:
    """Starts zoomed tight on detail and pulls back smoothly to full studio canvas."""
    start_zoom = float(event.parameters.get("start_zoom", 1.85))
    eased = ease_in_out_cubic(progress)
    scale = start_zoom - (start_zoom - 1.0) * eased
    return zoom_and_crop(
        frame_bgr,
        scale=scale,
        focal_x=float(event.parameters.get("focal_x", 0.5)),
        focal_y=float(event.parameters.get("focal_y", 0.45)),
    )


def render_paper_cut(frame_bgr: np.ndarray, progress: float, event, context: EffectRenderContext) -> np.ndarray:
    """Torn paper white cutout outline around matted subject with tactile stop-motion shadow."""
    h, w = frame_bgr.shape[:2]
    mask = compute_foreground_mask(frame_bgr)
    border_px = max(6, int(event.parameters.get("border_px", 14)))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (border_px * 2 + 1, border_px * 2 + 1))
    dilated = cv2.dilate(mask, kernel)

    # Subtle paper backdrop + offset drop shadow
    bg = np.full_like(frame_bgr, (34, 30, 28), dtype=np.uint8)
    bg = cv2.addWeighted(frame_bgr, 0.35, bg, 0.65, 0)
    shift = max(8, int(h * 0.018))
    shadow = np.roll(dilated, shift, axis=0)
    shadow = np.roll(shadow, shift, axis=1)
    shadow_alpha = (shadow.astype(np.float32) / 255.0 * 0.65)[:, :, None]
    bg = np.clip(bg.astype(np.float32) * (1.0 - shadow_alpha), 0, 255).astype(np.uint8)

    # White torn paper cutout rim
    white_paper = np.full_like(frame_bgr, (242, 240, 236), dtype=np.uint8)
    with_paper = composite_foreground_over(bg, white_paper, dilated)
    return composite_foreground_over(with_paper, frame_bgr, mask)


def render_glitter_spotlight(
    frame_bgr: np.ndarray, progress: float, frame_idx: int, event, context: EffectRenderContext
) -> np.ndarray:
    """Radial spotlight dimming surroundings with animated shimmering glitter/bokeh sparkles."""
    h, w = frame_bgr.shape[:2]
    cx = int(float(event.parameters.get("focal_x", 0.5)) * w)
    cy = int(float(event.parameters.get("focal_y", 0.42)) * h)
    dim = float(event.parameters.get("dim_strength", 0.6))

    yy, xx = np.ogrid[:h, :w]
    dist = np.sqrt(((xx - cx) / max(1.0, w * 0.34)) ** 2 + ((yy - cy) / max(1.0, h * 0.42)) ** 2)
    spot = np.clip(1.0 - np.clip(dist - 0.55, 0.0, 1.0) * dim, 1.0 - dim, 1.0).astype(np.float32)
    out = np.clip(frame_bgr.astype(np.float32) * spot[:, :, None], 0, 255).astype(np.uint8)

    # Deterministic twinkling glitter particles around spotlight halo
    rng = np.random.default_rng(77)
    num_pts = 28
    xs = rng.integers(int(w * 0.12), int(w * 0.88), size=num_pts)
    ys = rng.integers(int(h * 0.12), int(h * 0.88), size=num_pts)
    phases = rng.uniform(0, 2 * math.pi, size=num_pts)
    for px, py, ph in zip(xs, ys, phases, strict=False):
        twinkle = 0.5 + 0.5 * math.sin(progress * 10.0 + ph)
        if twinkle > 0.55:
            rad = max(2, int(h * 0.008 * twinkle))
            cv2.circle(out, (int(px), int(py)), rad, (220, 245, 255), -1)
    return out


def render_shadow_puppet(frame_bgr: np.ndarray, progress: float, event, context: EffectRenderContext) -> np.ndarray:
    """Dramatic theatrical cast-shadow silhouette offset behind matted foreground speaker."""
    h, w = frame_bgr.shape[:2]
    mask = compute_foreground_mask(frame_bgr)
    accent = hex_to_rgba(str(event.parameters.get("backdrop_color", "#f59e0b")))
    backdrop = np.full_like(frame_bgr, (accent[2], accent[1], accent[0]), dtype=np.uint8)
    bg = cv2.addWeighted(frame_bgr, 0.25, backdrop, 0.75, 0)

    shift_x = int(w * 0.06 * (0.6 + 0.4 * math.sin(progress * math.pi)))
    shift_y = int(h * 0.03)
    shifted = np.roll(np.roll(mask, shift_x, axis=1), shift_y, axis=0)
    silhouette = np.full_like(frame_bgr, (14, 14, 18), dtype=np.uint8)
    with_shadow = composite_foreground_over(bg, silhouette, shifted)
    return composite_foreground_over(with_shadow, frame_bgr, mask)


def render_moody(
    frame_bgr: np.ndarray, progress: float, frame_idx: int, event, context: EffectRenderContext
) -> np.ndarray:
    """Cinematic low-key moody grade (desaturated shadows, teal/amber push, vignette, film grain)."""
    h, w = frame_bgr.shape[:2]
    intensity = float(event.parameters.get("intensity", 0.75))
    hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV).astype(np.float32)
    hsv[:, :, 1] *= 1.0 - 0.35 * intensity
    hsv[:, :, 2] *= 1.0 - 0.14 * intensity
    graded = cv2.cvtColor(np.clip(hsv, 0, 255).astype(np.uint8), cv2.COLOR_HSV2BGR).astype(np.float32)

    # Subtle teal shadows / warm highlights split-tone
    graded[:, :, 0] *= 1.0 + 0.08 * intensity
    graded[:, :, 2] *= 1.0 + 0.05 * intensity

    # Radial vignette
    yy, xx = np.ogrid[:h, :w]
    r2 = ((xx - w / 2.0) / (w * 0.6)) ** 2 + ((yy - h / 2.0) / (h * 0.6)) ** 2
    vig = np.clip(1.0 - r2 * 0.55 * intensity, 0.35, 1.0).astype(np.float32)
    graded *= vig[:, :, None]

    # Fine 35mm grain
    rng = np.random.default_rng(frame_idx + 17)
    grain = rng.normal(0, 5.0 * intensity, size=(h, w, 1)).astype(np.float32)
    return np.clip(graded + grain, 0, 255).astype(np.uint8)


def render_auto_reframe_track(
    frame_bgr: np.ndarray, progress: float, event, context: EffectRenderContext
) -> np.ndarray:
    """Subject-following dynamic crop/pan tracking smoothed subject centroid."""
    t_sec = event.start_sec + progress * (event.end_sec - event.start_sec)
    tel = context.telemetry_at(t_sec)
    cx, cy = tel.subject_center_norm if tel else (0.5, 0.45)
    zoom = float(event.parameters.get("zoom_level", 1.22))
    return zoom_and_crop(frame_bgr, scale=zoom, focal_x=cx, focal_y=cy)


def render_camera_shake_impact(
    frame_bgr: np.ndarray, progress: float, frame_idx: int, event, context: EffectRenderContext
) -> np.ndarray:
    """Damped procedural camera impact shake synchronized to slams/hits."""
    h, w = frame_bgr.shape[:2]
    amp = float(event.parameters.get("amplitude_px", 18.0)) * math.exp(-progress * 4.5)
    dx = amp * math.sin(progress * 42.0)
    dy = amp * math.cos(progress * 51.0)
    mat = np.float32([[1.0, 0.0, dx], [0.0, 1.0, dy]])
    return cv2.warpAffine(frame_bgr, mat, (w, h), borderMode=cv2.BORDER_REFLECT_101)


def render_split_screen_compare(
    frame_bgr: np.ndarray, progress: float, event, context: EffectRenderContext
) -> np.ndarray:
    """Animated sliding Before/After split-screen with monochrome vs graded contrast."""
    h, w = frame_bgr.shape[:2]
    eased = ease_in_out_cubic(min(1.0, progress * 1.4))
    split_x = int(w * (0.2 + 0.6 * eased))
    left_gray = cv2.cvtColor(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
    out = frame_bgr.copy()
    out[:, :split_x] = left_gray[:, :split_x]
    cv2.line(out, (split_x, 0), (split_x, h), (255, 255, 255), max(3, int(w * 0.004)))
    return out


def render_picture_in_picture_cam(
    frame_bgr: np.ndarray, progress: float, event, context: EffectRenderContext
) -> np.ndarray:
    """Floating rounded glowing speaker PiP bubble anchored to a corner over dimmed studio canvas."""
    h, w = frame_bgr.shape[:2]
    enter = ease_out_back(min(1.0, progress * 3.5))
    bg = cv2.GaussianBlur((frame_bgr.astype(np.float32) * 0.35).astype(np.uint8), (31, 31), 0)
    pip_r = max(24, int(min(w, h) * 0.16 * enter))
    cx = int(w * float(event.parameters.get("x_norm", 0.84)))
    cy = int(h * float(event.parameters.get("y_norm", 0.78)))
    crop_src = zoom_and_crop(frame_bgr, scale=1.25, focal_x=0.5, focal_y=0.4)
    pip = cv2.resize(crop_src, (pip_r * 2, pip_r * 2))

    yy, xx = np.ogrid[: pip_r * 2, : pip_r * 2]
    circle = ((xx - pip_r) ** 2 + (yy - pip_r) ** 2) <= pip_r**2
    x1, y1 = max(0, cx - pip_r), max(0, cy - pip_r)
    x2, y2 = min(w, x1 + pip_r * 2), min(h, y1 + pip_r * 2)
    roi = bg[y1:y2, x1:x2]
    p_slice = pip[: y2 - y1, : x2 - x1]
    c_slice = circle[: y2 - y1, : x2 - x1]
    roi[c_slice] = p_slice[c_slice]
    accent = hex_to_rgba(str(event.parameters.get("accent_color", "#6366f1")))
    cv2.circle(bg, (x1 + pip_r, y1 + pip_r), pip_r, (accent[2], accent[1], accent[0]), 4)
    return bg


def render_whip_pan_blur(frame_bgr: np.ndarray, progress: float, event, context: EffectRenderContext) -> np.ndarray:
    """Directional horizontal motion-blur whip-pan transition."""
    bell = math.sin(math.pi * max(0.0, min(1.0, progress))) ** 2
    k_size = max(1, int(round(float(event.parameters.get("blur_px", 45)) * bell))) | 1
    if k_size < 3:
        return frame_bgr
    kernel = np.zeros((1, k_size), dtype=np.float32)
    kernel[0, :] = 1.0 / k_size
    return cv2.filter2D(frame_bgr, -1, kernel)


def render_crt_glitch_scan(
    frame_bgr: np.ndarray, progress: float, frame_idx: int, event, context: EffectRenderContext
) -> np.ndarray:
    """Retro CRT scanlines + RGB chromatic aberration channel split."""
    h, w = frame_bgr.shape[:2]
    shift = max(2, int(float(event.parameters.get("rgb_shift_px", 8)) * (0.5 + 0.5 * math.sin(progress * 20.0))))
    out = frame_bgr.copy()
    out[:, :, 2] = np.roll(frame_bgr[:, :, 2], shift, axis=1)  # Red shift right
    out[:, :, 0] = np.roll(frame_bgr[:, :, 0], -shift, axis=1)  # Blue shift left
    # Subtle horizontal scanlines
    out[::3, :, :] = (out[::3, :, :].astype(np.float32) * 0.72).astype(np.uint8)
    return out


def render_vhs_film_burn(frame_bgr: np.ndarray, progress: float, event, context: EffectRenderContext) -> np.ndarray:
    """Warm analog film burn / light leak sweep across frame."""
    h, w = frame_bgr.shape[:2]
    bell = math.sin(math.pi * max(0.0, min(1.0, progress)))
    xx = np.linspace(0.0, 1.0, w, dtype=np.float32)[None, :]
    center = progress
    leak = np.exp(-((xx - center) ** 2) / 0.08) * bell * float(event.parameters.get("intensity", 0.75))
    burn = np.zeros((h, w, 3), dtype=np.float32)
    burn[:, :, 2] = 255.0 * leak  # Red/orange glow
    burn[:, :, 1] = 135.0 * leak
    burn[:, :, 0] = 35.0 * leak
    return np.clip(frame_bgr.astype(np.float32) + burn, 0, 255).astype(np.uint8)
