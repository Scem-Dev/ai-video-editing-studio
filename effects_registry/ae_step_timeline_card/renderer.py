"""After Effects Full-Screen Step Timeline Card (`ae_step_timeline_card`)."""

from __future__ import annotations

import numpy as np

from app.core.ae_fullscreen_styles import render_ae_step_timeline_card
from app.core.render_primitives import EffectRenderContext


def apply_frame(
    frame_bgr: np.ndarray, progress: float, frame_idx: int, event, context: EffectRenderContext
) -> np.ndarray:
    return render_ae_step_timeline_card(frame_bgr, progress, frame_idx, event, context)
