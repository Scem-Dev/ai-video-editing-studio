"""Agency: Curved Halo Head Text (ag_curved_halo_text) — Commercial Agency Pro skill."""

from __future__ import annotations

import numpy as np

from app.core.agency_styles import dispatch_agency_frame
from app.core.render_primitives import EffectRenderContext


def apply_frame(
    frame_bgr: np.ndarray, progress: float, frame_idx: int, event, context: EffectRenderContext
) -> np.ndarray:
    return dispatch_agency_frame("ag_curved_halo_text", frame_bgr, progress, frame_idx, event, context)
