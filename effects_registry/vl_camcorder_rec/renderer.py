"""Vlog: Camcorder REC Viewfinder (vl_camcorder_rec) — Ported from Vlog Edits Skill (MIT)."""

from __future__ import annotations

from PIL import Image

from app.core.vlog_styles import dispatch_vlog_overlay
from app.core.render_primitives import EffectRenderContext


def draw_overlay_rgba(
    canvas: Image.Image, progress: float, frame_idx: int, event, context: EffectRenderContext
):
    dispatch_vlog_overlay("vl_camcorder_rec", canvas, progress, frame_idx, event, context)
