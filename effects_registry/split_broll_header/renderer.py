"""Split B-Roll Header (split_broll_header) headless OpenCV/Pillow renderer."""

from __future__ import annotations

from app.core.render_primitives import EffectRenderContext
from app.core.style_pack_renderers import render_split_broll_header_frame


def apply_frame(frame_bgr, progress: float, frame_idx: int, event, context: EffectRenderContext):
    return render_split_broll_header_frame(frame_bgr, progress, frame_idx, event, context)
