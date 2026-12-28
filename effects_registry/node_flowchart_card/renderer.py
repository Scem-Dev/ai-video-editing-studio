"""Node Flowchart Card (node_flowchart_card) headless Pillow overlay renderer."""

from __future__ import annotations

from PIL import Image

from app.core.render_primitives import EffectRenderContext
from app.core.style_pack_renderers import render_style_pack_overlay


def draw_overlay_rgba(canvas: Image.Image, progress: float, frame_idx: int, event, context: EffectRenderContext):
    render_style_pack_overlay("node_flowchart_card", canvas, progress, frame_idx, event, context)
