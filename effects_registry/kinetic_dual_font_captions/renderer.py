"""Kinetic Dual-Font Captions (kinetic_dual_font_captions) headless Pillow overlay renderer."""

from __future__ import annotations

from PIL import Image

from app.core.editorial_caption_renderer import render_stylish_captions_rgba
from app.core.render_primitives import EffectRenderContext


def draw_overlay_rgba(canvas: Image.Image, progress: float, frame_idx: int, event, context: EffectRenderContext):
    mode = str((event.parameters or {}).get("mode", "expressive_mix")).lower()
    preset = (
        "neon_glow" if mode == "bento_gap" else str((event.parameters or {}).get("preset_style", "serif_starburst"))
    )
    ev_copy = event.model_copy(update={"parameters": {**(event.parameters or {}), "preset_style": preset}})
    render_stylish_captions_rgba(canvas, progress, frame_idx, ev_copy, context, default_preset=preset)
