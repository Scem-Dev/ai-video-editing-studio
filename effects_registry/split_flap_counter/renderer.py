"""Split Flap Counter (split_flap_counter) headless Pillow overlay renderer."""

from __future__ import annotations

from PIL import Image

from app.core.overlay_effects_lib import render_overlay_by_style
from app.core.render_primitives import EffectRenderContext


def draw_overlay_rgba(canvas: Image.Image, progress: float, frame_idx: int, event, context: EffectRenderContext):
    render_overlay_by_style("split_flap_counter", canvas, progress, frame_idx, event, context)
