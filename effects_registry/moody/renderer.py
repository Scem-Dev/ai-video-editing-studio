"""Moody (moody) OpenCV/FFmpeg plugin renderer."""

from __future__ import annotations

import numpy as np

from app.core.cv_effects_lib import render_moody
from app.core.render_primitives import EffectRenderContext


def apply_frame(frame_bgr: np.ndarray, progress: float, frame_idx: int, event, context: EffectRenderContext):
    return render_moody(frame_bgr, progress, frame_idx, event, context)
