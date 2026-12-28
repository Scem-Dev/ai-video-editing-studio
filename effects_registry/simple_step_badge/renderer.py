from __future__ import annotations

from PIL import Image

from app.core.render_primitives import EffectRenderContext
from app.core.simple_colorful_presets_lib import draw_simple_step_badge_rgba


def draw_overlay_rgba(canvas: Image.Image, progress: float, frame_idx: int, event, context: EffectRenderContext):
    draw_simple_step_badge_rgba(canvas, progress, frame_idx, event, context)
