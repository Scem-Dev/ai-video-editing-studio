"""Ghost: Halftone Dossier (ge_halftone_dossier) — Ported from kurbaitaev/ghost-editor (MIT)."""

from __future__ import annotations

from PIL import Image

from app.core.ghost_editor_styles import render_ghost_editor_style
from app.core.render_primitives import EffectRenderContext


def draw_overlay_rgba(canvas: Image.Image, progress: float, frame_idx: int, event, context: EffectRenderContext):
    render_ghost_editor_style("ge_halftone_dossier", canvas, progress, frame_idx, event, context)
