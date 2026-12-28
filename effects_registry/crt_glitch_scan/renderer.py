"""CRT Glitch Scan (crt_glitch_scan) OpenCV/FFmpeg plugin renderer."""

from __future__ import annotations

import numpy as np

from app.core.cv_effects_lib import render_crt_glitch_scan
from app.core.render_primitives import EffectRenderContext


def apply_frame(frame_bgr: np.ndarray, progress: float, frame_idx: int, event, context: EffectRenderContext):
    return render_crt_glitch_scan(frame_bgr, progress, frame_idx, event, context)
