"""Digital Zoom: crisp stepped snap zoom centered on tracked focal point."""

from __future__ import annotations

import math

import numpy as np

from app.core.render_primitives import EffectRenderContext, zoom_and_crop


def apply_frame(frame_bgr: np.ndarray, progress: float, frame_idx: int, event, context: EffectRenderContext):
    params = event.parameters
    steps = max(1, int(params.get("steps", 2)))
    max_scale = float(params.get("max_scale", 1.24))
    step_idx = min(steps, int(math.floor(progress * steps)) + 1)
    scale = 1.0 + (max_scale - 1.0) * (step_idx / float(steps))
    return zoom_and_crop(
        frame_bgr,
        scale=scale,
        focal_x=float(params.get("focal_x", 0.5)),
        focal_y=float(params.get("focal_y", 0.4)),
    )
