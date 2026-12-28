"""Tegaki Animated Handwriting Callout renderer (inspired by gkurt/tegaki)."""

from __future__ import annotations

from PIL import Image

from app.core.hyperframes_presets_lib import draw_tegaki_handwriting_rgba
from app.core.render_primitives import EffectRenderContext


def draw_overlay_rgba(canvas: Image.Image, progress: float, frame_idx: int, event, context: EffectRenderContext):
    draw_tegaki_handwriting_rgba(canvas, progress, frame_idx, event, context)
