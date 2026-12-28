"""Broadcast English Subtitles renderer (stationary 3-7 word pages + active pronounced-word highlight)."""

from __future__ import annotations

from PIL import Image

from app.core.editorial_caption_renderer import render_stylish_captions_rgba
from app.core.render_primitives import EffectRenderContext


def draw_overlay_rgba(canvas: Image.Image, progress: float, frame_idx: int, event, context: EffectRenderContext):
    render_stylish_captions_rgba(canvas, progress, frame_idx, event, context, default_preset="cinematic_dual_font")
