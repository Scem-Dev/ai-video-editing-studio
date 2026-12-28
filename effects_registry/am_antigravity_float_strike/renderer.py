"""Auto-generated renderer shim for `am_antigravity_float_strike`."""

from __future__ import annotations

from typing import Any

import numpy as np

from app.core.amethyst_styles import dispatch_amethyst_frame
from app.core.render_primitives import EffectRenderContext


def apply_frame(
    frame_bgr: np.ndarray,
    progress: float,
    frame_idx: int,
    event: Any,
    ctx: EffectRenderContext,
) -> np.ndarray:
    return dispatch_amethyst_frame("am_antigravity_float_strike", frame_bgr, progress, frame_idx, event, ctx)
