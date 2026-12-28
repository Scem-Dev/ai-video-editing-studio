"""Giant Caption headless Pillow overlay renderer (auto-fits 9:16 Reels & 16:9 width cleanly)."""

from __future__ import annotations

from PIL import Image, ImageDraw

from app.core.render_primitives import EffectRenderContext, ease_out_back, fit_font, hex_to_rgba


def draw_overlay_rgba(canvas: Image.Image, progress: float, frame_idx: int, event, context: EffectRenderContext):
    draw = ImageDraw.Draw(canvas, "RGBA")
    enter = ease_out_back(min(1.0, progress * 4.0))
    dim = int(255 * float(event.parameters.get("backdrop_dim", 0.35)) * min(1.0, enter))
    draw.rectangle((0, 0, context.width, context.height), fill=(5, 7, 12, dim))

    text = str(event.parameters.get("text", "GAME CHANGER")).upper()
    accent = hex_to_rgba(str(event.parameters.get("accent_color", "#facc15")))
    base_dim = min(context.width, context.height)
    target_size = int(base_dim * 0.14 * (0.78 + 0.22 * enter))
    font = fit_font(draw, text, int(context.width * 0.88), target_size, bold=True)
    bbox = draw.textbbox((0, 0), text, font=font)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    tx = (context.width - tw) // 2
    y_norm = event.position.y_norm if context.height > context.width else 0.5
    ty = int(context.height * y_norm - th // 2)
    draw.text((tx + 5, ty + 6), text, font=font, fill=(0, 0, 0, 220))
    draw.text((tx, ty), text, font=font, fill=accent)
