"""After Effects Full-Screen Kinetic Title Slate (`ae_kinetic_title_slate`)."""

from __future__ import annotations

import numpy as np

from app.core.ae_fullscreen_styles import render_ae_kinetic_title_slate
from app.core.render_primitives import EffectRenderContext


def apply_frame(
    frame_bgr: np.ndarray, progress: float, frame_idx: int, event, context: EffectRenderContext
) -> np.ndarray:
    return render_ae_kinetic_title_slate(frame_bgr, progress, frame_idx, event, context)
