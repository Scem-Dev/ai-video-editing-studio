"""Picture-in-Picture Cam (picture_in_picture_cam) OpenCV/FFmpeg plugin renderer."""

from __future__ import annotations

import numpy as np

from app.core.cv_effects_lib import render_picture_in_picture_cam
from app.core.render_primitives import EffectRenderContext


def apply_frame(frame_bgr: np.ndarray, progress: float, frame_idx: int, event, context: EffectRenderContext):
    return render_picture_in_picture_cam(frame_bgr, progress, event, context)
