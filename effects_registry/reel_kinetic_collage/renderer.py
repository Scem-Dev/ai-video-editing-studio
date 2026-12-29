"""Instagram Cutout Collage Stamp (`reel_kinetic_collage`) headless Pillow fallback renderer."""

from __future__ import annotations

from pathlib import Path
from PIL import Image

from app.core.learned_preset_engine import render_learned_blueprint_rgba
from app.core.render_primitives import EffectRenderContext

_BP = Path(__file__).resolve().parent / "blueprint.json"


def draw_overlay_rgba(canvas: Image.Image, progress: float, frame_idx: int, event, context: EffectRenderContext):
    render_learned_blueprint_rgba(canvas, progress, frame_idx, event, context, _BP)
