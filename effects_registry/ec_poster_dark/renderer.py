"""Eclipse: Dark Moving Poster (ec_poster_dark) — Ported from Eclipse Skill (MIT)."""

from __future__ import annotations

import numpy as np

from app.core.eclipse_styles import dispatch_eclipse_frame
from app.core.render_primitives import EffectRenderContext


def apply_frame(
    frame_bgr: np.ndarray, progress: float, frame_idx: int, event, context: EffectRenderContext
) -> np.ndarray:
    return dispatch_eclipse_frame("ec_poster_dark", frame_bgr, progress, frame_idx, event, context)
