"""Auto Reframe Track (auto_reframe_track) OpenCV/FFmpeg plugin renderer."""

from __future__ import annotations

import numpy as np

from app.core.cv_effects_lib import render_auto_reframe_track
from app.core.render_primitives import EffectRenderContext


def apply_frame(frame_bgr: np.ndarray, progress: float, frame_idx: int, event, context: EffectRenderContext):
    return render_auto_reframe_track(frame_bgr, progress, event, context)
