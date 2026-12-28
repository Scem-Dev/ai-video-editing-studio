"""Lower Third headless Pillow overlay renderer (Frosted Glass Speaker/Topic Badge)."""

from __future__ import annotations

from PIL import Image

from app.core.editorial_caption_renderer import render_glass_lower_third_rgba
from app.core.render_primitives import EffectRenderContext


def draw_overlay_rgba(canvas: Image.Image, progress: float, frame_idx: int, event, context: EffectRenderContext):
    render_glass_lower_third_rgba(canvas, progress, frame_idx, event, context)
