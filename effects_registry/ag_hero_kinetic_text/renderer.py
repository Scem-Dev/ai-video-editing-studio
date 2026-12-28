"""Agency: Glowing Red Hero Text (ag_hero_kinetic_text) — Commercial Agency Pro skill."""

from __future__ import annotations

from PIL import Image

from app.core.agency_styles import dispatch_agency_overlay
from app.core.render_primitives import EffectRenderContext


def draw_overlay_rgba(
    canvas: Image.Image, progress: float, frame_idx: int, event, context: EffectRenderContext
):
    dispatch_agency_overlay("ag_hero_kinetic_text", canvas, progress, frame_idx, event, context)
