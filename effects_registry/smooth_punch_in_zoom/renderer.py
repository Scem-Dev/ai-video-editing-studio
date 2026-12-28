"""Smooth Punch-In Zoom: gentle cubic eased push-in on tracked speaker."""

from __future__ import annotations

import numpy as np

from app.core.render_primitives import EffectRenderContext, ease_in_out_cubic, zoom_and_crop


def apply_frame(frame_bgr: np.ndarray, progress: float, frame_idx: int, event, context: EffectRenderContext):
    params = event.parameters
    target = float(params.get("scale_to", 1.12))
    easing_mode = str(params.get("easing", "hold_and_release"))

    if easing_mode == "hold_and_release":
        if progress < 0.25:
            k = ease_in_out_cubic(progress / 0.25)
        elif progress > 0.75:
            k = ease_in_out_cubic((1.0 - progress) / 0.25)
        else:
            k = 1.0
    else:
        k = ease_in_out_cubic(progress)

    scale = 1.0 + (target - 1.0) * k
    return zoom_and_crop(
        frame_bgr,
        scale=scale,
        focal_x=float(params.get("focal_x", 0.5)),
        focal_y=float(params.get("focal_y", 0.38)),
    )
