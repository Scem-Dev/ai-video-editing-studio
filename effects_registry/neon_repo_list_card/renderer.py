"""Neon Cyber-Lime Resource List Card renderer."""

from __future__ import annotations

from PIL import Image

from app.core.hyperframes_presets_lib import draw_neon_repo_list_rgba
from app.core.render_primitives import EffectRenderContext


def draw_overlay_rgba(canvas: Image.Image, progress: float, frame_idx: int, event, context: EffectRenderContext):
    draw_neon_repo_list_rgba(canvas, progress, frame_idx, event, context)
