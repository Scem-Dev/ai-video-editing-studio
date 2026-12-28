"""Lightbox: Glass Running-Edge Card (lb_glass_edge_card) — Ported from Lightbox Skill (MIT)."""

from __future__ import annotations

from PIL import Image

from app.core.lightbox_styles import dispatch_lightbox_overlay
from app.core.render_primitives import EffectRenderContext


def draw_overlay_rgba(
    canvas: Image.Image, progress: float, frame_idx: int, event, context: EffectRenderContext
):
    dispatch_lightbox_overlay("lb_glass_edge_card", canvas, progress, frame_idx, event, context)
