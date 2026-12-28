"""Vlog: White Silhouette Flash (vl_silhouette_flash) — Ported from Vlog Edits Skill (MIT)."""

from __future__ import annotations

import numpy as np

from app.core.vlog_styles import dispatch_vlog_frame
from app.core.render_primitives import EffectRenderContext


def apply_frame(
    frame_bgr: np.ndarray, progress: float, frame_idx: int, event, context: EffectRenderContext
) -> np.ndarray:
    return dispatch_vlog_frame("vl_silhouette_flash", frame_bgr, progress, frame_idx, event, context)
