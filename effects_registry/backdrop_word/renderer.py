"""Backdrop Word: massive typography composited BEHIND the matted foreground speaker (9:16 & 16:9 auto-fit)."""

from __future__ import annotations

import numpy as np
from PIL import Image, ImageDraw

from app.core.render_primitives import (
    EffectRenderContext,
    alpha_composite_bgr_over_rgba,
    composite_foreground_over,
    ease_out_back,
    fit_font,
    hex_to_rgba,
)
from app.services.visual_analysis import compute_foreground_mask


def apply_frame(frame_bgr: np.ndarray, progress: float, frame_idx: int, event, context: EffectRenderContext):
    h, w = frame_bgr.shape[:2]
    params = event.parameters
    text = str(params.get("text", "FOCUS")).upper()
    color = hex_to_rgba(str(params.get("text_color", "#f8fafc")), int(255 * float(params.get("opacity", 0.92))))
    y_norm = float(params.get("y_norm", 0.28 if h > w else 0.34))

    enter = ease_out_back(min(1.0, progress * 3.5))
    exit_alpha = min(1.0, (1.0 - progress) * 5.0) if progress > 0.8 else 1.0
    alpha_scale = max(0.0, min(1.0, enter * exit_alpha))

    canvas = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(canvas, "RGBA")
    base_dim = min(w, h)
    target_size = int(base_dim * 0.24 * (0.85 + 0.15 * enter))
    font = fit_font(draw, text, int(w * 0.90), target_size, bold=True)
    bbox = draw.textbbox((0, 0), text, font=font)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    tx = (w - tw) // 2
    ty = int(h * y_norm - th // 2)
    fill = (color[0], color[1], color[2], int(color[3] * alpha_scale))
    draw.text((tx + 4, ty + 5), text, font=font, fill=(0, 0, 0, int(140 * alpha_scale)))
    draw.text((tx, ty), text, font=font, fill=fill)

    bg_with_text = alpha_composite_bgr_over_rgba(frame_bgr, canvas)
    mask = compute_foreground_mask(frame_bgr)
    return composite_foreground_over(bg_with_text, frame_bgr, mask)
