"""Locked On: Kalman-smoothed subject-tracked frame stabilization."""

from __future__ import annotations

import numpy as np

from app.core.render_primitives import EffectRenderContext, zoom_and_crop


def apply_frame(frame_bgr: np.ndarray, progress: float, frame_idx: int, event, context: EffectRenderContext):
    params = event.parameters
    zoom = float(params.get("zoom_level", 1.18))
    t_sec = event.start_sec + progress * (event.end_sec - event.start_sec)
    telemetry = context.telemetry_at(t_sec)
    if telemetry:
        cx, cy = telemetry.subject_center_norm
    else:
        cx = float(params.get("focal_x", 0.5))
        cy = float(params.get("focal_y", 0.42))
    return zoom_and_crop(frame_bgr, scale=zoom, focal_x=cx, focal_y=cy)
