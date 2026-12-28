"""After Effects Full-Screen Editorial Quote & Comparison Card (`ae_editorial_quote_card`)."""

from __future__ import annotations

import numpy as np

from app.core.ae_fullscreen_styles import render_ae_editorial_quote_card
from app.core.render_primitives import EffectRenderContext


def apply_frame(
    frame_bgr: np.ndarray, progress: float, frame_idx: int, event, context: EffectRenderContext
) -> np.ndarray:
    return render_ae_editorial_quote_card(frame_bgr, progress, frame_idx, event, context)
