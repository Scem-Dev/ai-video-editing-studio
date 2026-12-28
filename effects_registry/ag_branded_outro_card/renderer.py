"""Agency: Branded White Outro Card (ag_branded_outro_card) — Commercial Agency Pro skill."""

from __future__ import annotations

import numpy as np

from app.core.agency_styles import dispatch_agency_frame
from app.core.render_primitives import EffectRenderContext


def apply_frame(
    frame_bgr: np.ndarray, progress: float, frame_idx: int, event, context: EffectRenderContext
) -> np.ndarray:
    return dispatch_agency_frame("ag_branded_outro_card", frame_bgr, progress, frame_idx, event, context)
