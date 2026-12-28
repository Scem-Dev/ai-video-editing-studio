"""Vertigo (Hitchcock Dolly Zoom): opposing background & foreground scaling using subject matte."""

from __future__ import annotations

import numpy as np

from app.core.render_primitives import (
    EffectRenderContext,
    composite_foreground_over,
    ease_in_out_cubic,
    zoom_and_crop,
)
from app.services.visual_analysis import compute_foreground_mask


def apply_frame(frame_bgr: np.ndarray, progress: float, frame_idx: int, event, context: EffectRenderContext):
    params = event.parameters
    eased = ease_in_out_cubic(progress)
    bg_scale = 1.0 + (float(params.get("bg_scale_to", 1.32)) - 1.0) * eased
    fx = float(params.get("focal_x", 0.5))
    fy = float(params.get("focal_y", 0.42))

    mask = compute_foreground_mask(frame_bgr)
    bg_zoomed = zoom_and_crop(frame_bgr, scale=bg_scale, focal_x=fx, focal_y=fy)
    return composite_foreground_over(bg_zoomed, frame_bgr, mask)
