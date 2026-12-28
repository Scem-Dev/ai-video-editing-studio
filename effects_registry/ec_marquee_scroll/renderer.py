"""Eclipse: Giant Kinetic Marquee (ec_marquee_scroll) — Ported from Eclipse Skill (MIT)."""

from __future__ import annotations

from PIL import Image

from app.core.eclipse_styles import dispatch_eclipse_overlay
from app.core.render_primitives import EffectRenderContext


def draw_overlay_rgba(
    canvas: Image.Image, progress: float, frame_idx: int, event, context: EffectRenderContext
):
    dispatch_eclipse_overlay("ec_marquee_scroll", canvas, progress, frame_idx, event, context)
