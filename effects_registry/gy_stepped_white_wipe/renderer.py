"""Auto-generated renderer shim for `gy_stepped_white_wipe`."""

from __future__ import annotations

from typing import Any

import numpy as np

from app.core.gym_styles import dispatch_gym_frame
from app.core.render_primitives import EffectRenderContext


def apply_frame(
    frame_bgr: np.ndarray,
    progress: float,
    frame_idx: int,
    event: Any,
    ctx: EffectRenderContext,
) -> np.ndarray:
    return dispatch_gym_frame("gy_stepped_white_wipe", frame_bgr, progress, frame_idx, event, ctx)
