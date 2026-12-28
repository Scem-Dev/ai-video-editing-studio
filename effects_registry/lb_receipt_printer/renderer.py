"""Lightbox: Thermal Receipt Printer (lb_receipt_printer) — Ported from Lightbox Skill (MIT)."""

from __future__ import annotations

import numpy as np

from app.core.lightbox_styles import dispatch_lightbox_frame
from app.core.render_primitives import EffectRenderContext


def apply_frame(
    frame_bgr: np.ndarray, progress: float, frame_idx: int, event, context: EffectRenderContext
) -> np.ndarray:
    return dispatch_lightbox_frame("lb_receipt_printer", frame_bgr, progress, frame_idx, event, context)
