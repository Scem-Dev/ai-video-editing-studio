"""Agency: 5-Slice Radial Wheel (ag_radial_wheel_explainer) — Commercial Agency Pro skill."""

from __future__ import annotations

import numpy as np

from app.core.agency_styles import dispatch_agency_frame
from app.core.render_primitives import EffectRenderContext


def apply_frame(
    frame_bgr: np.ndarray, progress: float, frame_idx: int, event, context: EffectRenderContext
) -> np.ndarray:
    return dispatch_agency_frame("ag_radial_wheel_explainer", frame_bgr, progress, frame_idx, event, context)
