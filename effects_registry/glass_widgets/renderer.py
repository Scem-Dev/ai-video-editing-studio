"""Glass Widgets headless Pillow overlay renderer (9:16 Reels & 16:9 aware)."""

from __future__ import annotations

from PIL import Image, ImageDraw

from app.core.render_primitives import (
    EffectRenderContext,
    draw_rounded_card,
    ease_out_back,
    fit_font,
    hex_to_rgba,
)


def draw_overlay_rgba(canvas: Image.Image, progress: float, frame_idx: int, event, context: EffectRenderContext):
    draw = ImageDraw.Draw(canvas, "RGBA")
    enter = ease_out_back(min(1.0, progress * 3.8))
    label = str(event.parameters.get("label", "TIME SAVED")).upper()[:30]
    value = str(event.parameters.get("value", "85%"))[:24]
    delta = str(event.parameters.get("delta", ""))[:32]
    accent = hex_to_rgba(str(event.parameters.get("accent_color", "#38bdf8")))

    is_portrait = context.height > context.width
    base_dim = min(context.width, context.height)
    card_w = int(context.width * (0.80 if is_portrait else 0.26))
    card_h = int(base_dim * (0.22 if is_portrait else 0.19))
    cx = int((0.5 if is_portrait else event.position.x_norm) * context.width)
    cy = int(event.position.y_norm * context.height + (1.0 - enter) * 20)
    x1 = max(20, min(context.width - card_w - 20, cx - card_w // 2))
    y1 = max(20, min(context.height - card_h - 20, cy - card_h // 2))
    inner_w = max(80, card_w - 44)

    draw_rounded_card(draw, (x1, y1, x1 + card_w, y1 + card_h), fill=(15, 23, 42, 224), outline=accent, radius=20)
    f_lbl = fit_font(draw, label, inner_w, int(base_dim * 0.024), bold=True)
    f_val = fit_font(draw, value, inner_w, int(base_dim * 0.062), bold=True)
    draw.text((x1 + 22, y1 + 18), label, font=f_lbl, fill=(148, 163, 184, 255))
    draw.text((x1 + 22, y1 + int(base_dim * 0.055)), value, font=f_val, fill=(255, 255, 255, 255))
    if delta:
        f_del = fit_font(draw, delta, inner_w, int(base_dim * 0.026), bold=True)
        draw.text((x1 + 22, y1 + card_h - int(base_dim * 0.044)), delta, font=f_del, fill=accent)
