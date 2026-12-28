"""Animated Workflow Architecture Diagram renderer (inspired by omkamal/animated-diagrams-skill)."""

from __future__ import annotations

from PIL import Image

from app.core.hyperframes_presets_lib import draw_animated_diagram_rgba
from app.core.render_primitives import EffectRenderContext


def draw_overlay_rgba(canvas: Image.Image, progress: float, frame_idx: int, event, context: EffectRenderContext):
    draw_animated_diagram_rgba(canvas, progress, frame_idx, event, context)
