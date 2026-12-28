"""Camera Shake Impact (camera_shake_impact) OpenCV/FFmpeg plugin renderer."""

from __future__ import annotations

import numpy as np

from app.core.cv_effects_lib import render_camera_shake_impact
from app.core.render_primitives import EffectRenderContext


def apply_frame(frame_bgr: np.ndarray, progress: float, frame_idx: int, event, context: EffectRenderContext):
    return render_camera_shake_impact(frame_bgr, progress, frame_idx, event, context)
