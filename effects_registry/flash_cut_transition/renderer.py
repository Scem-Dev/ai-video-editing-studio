"""Flash Cut Transition (flash_cut_transition) headless OpenCV/Pillow renderer."""

from __future__ import annotations

from app.core.render_primitives import EffectRenderContext
from app.core.style_pack_renderers import render_flash_cut_frame


def apply_frame(frame_bgr, progress: float, frame_idx: int, event, context: EffectRenderContext):
    return render_flash_cut_frame(frame_bgr, progress, frame_idx, event, context)
