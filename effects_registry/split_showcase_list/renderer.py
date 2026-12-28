"""Split Numbered Showcase + Video Card renderer."""

from __future__ import annotations

import numpy as np

from app.core.hyperframes_presets_lib import apply_split_showcase_list_frame
from app.core.render_primitives import EffectRenderContext


def apply_frame(frame_bgr: np.ndarray, progress: float, frame_idx: int, event, context: EffectRenderContext):
    return apply_split_showcase_list_frame(frame_bgr, progress, frame_idx, event, context)
