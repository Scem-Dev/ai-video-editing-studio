from __future__ import annotations

import numpy as np

from app.core.render_primitives import EffectRenderContext
from app.core.simple_colorful_presets_lib import apply_scene_mood_aura_frame


def apply_frame(frame_bgr: np.ndarray, progress: float, frame_idx: int, event, context: EffectRenderContext):
    return apply_scene_mood_aura_frame(frame_bgr, progress, frame_idx, event, context)
