"""Zoom Through Cut: exponential zoom peak + motion blur transition."""

from __future__ import annotations

import math

import cv2
import numpy as np

from app.core.render_primitives import EffectRenderContext, zoom_and_crop


def apply_frame(frame_bgr: np.ndarray, progress: float, frame_idx: int, event, context: EffectRenderContext):
    params = event.parameters
    peak_zoom = float(params.get("peak_zoom", 1.85))
    blur_max = int(params.get("blur_strength", 15))
    bell = math.sin(math.pi * max(0.0, min(1.0, progress))) ** 2
    scale = 1.0 + (peak_zoom - 1.0) * bell
    zoomed = zoom_and_crop(frame_bgr, scale=scale, focal_x=0.5, focal_y=0.5)
    k = int(round(blur_max * bell)) | 1
    if k >= 3:
        zoomed = cv2.GaussianBlur(zoomed, (k, k), 0)
    return zoomed
