"""Kinetic Keyword Callout headless Pillow overlay renderer (auto-adapts to 9:16 Reels & 16:9 with crisp alignment)."""

from __future__ import annotations

from PIL import Image, ImageDraw

from app.core.caption_curator import sanitize_onscreen_text
from app.core.render_primitives import (
    EffectRenderContext,
    draw_rounded_card,
    ease_out_back,
    fit_font,
    hex_to_rgba,
)


def draw_overlay_rgba(canvas: Image.Image, progress: float, frame_idx: int, event, context: EffectRenderContext):
    draw = ImageDraw.Draw(canvas, "RGBA")
    enter = ease_out_back(min(1.0, progress * 4.0))
    exit_fade = min(1.0, (1.0 - progress) * 6.0)
    vis = max(0.0, min(1.0, exit_fade))

    raw_head = str(event.parameters.get("headline", "KEY INSIGHT"))
    raw_sub = str(event.parameters.get("subtitle", ""))
    headline = (sanitize_onscreen_text(raw_head, max_words=6) or raw_head).upper()
    subtitle = sanitize_onscreen_text(raw_sub, max_words=9) or raw_sub
    accent = hex_to_rgba(str(event.parameters.get("accent_color", "#f59e0b")), int(245 * vis))

    is_portrait = context.height > context.width
    base_dim = min(context.width, context.height)
    card_w = int(context.width * (0.86 if is_portrait else 0.34))
    card_h = int(base_dim * ((0.19 if subtitle else 0.14) if is_portrait else (0.15 if subtitle else 0.11)))
    cx = context.width // 2 if is_portrait else int(event.position.x_norm * context.width)
    target_y_norm = min(0.24, max(0.11, event.position.y_norm)) if is_portrait else event.position.y_norm
    cy = int(target_y_norm * context.height + (1.0 - enter) * 34)
    x1 = max(20, min(context.width - card_w - 20, cx - card_w // 2))
    y1 = max(20, min(context.height - card_h - 20, cy - card_h // 2))

    draw_rounded_card(
        draw,
        (x1, y1, x1 + card_w, y1 + card_h),
        fill=(11, 15, 25, int(236 * vis)),
        outline=accent,
        radius=22,
        width=3,
    )
    # Glowing accent pill bar
    bar_w = int(min(92, card_w * 0.18) * min(1.0, progress * 5.0))
    if bar_w > 8:
        draw.rounded_rectangle((x1 + 24, y1 + 18, x1 + 24 + bar_w, y1 + 25), radius=4, fill=accent)

    inner_w = card_w - 48
    f_head = fit_font(draw, headline[:38], inner_w, int(base_dim * (0.048 if is_portrait else 0.034)), bold=True)
    draw.text((x1 + 24, y1 + 34), headline[:38], font=f_head, fill=(248, 250, 252, int(255 * vis)))
    if subtitle:
        f_sub = fit_font(draw, subtitle[:52], inner_w, int(base_dim * (0.029 if is_portrait else 0.022)), bold=False)
        draw.text(
            (x1 + 24, y1 + 38 + int(base_dim * 0.058)),
            subtitle[:52],
            font=f_sub,
            fill=(203, 213, 225, int(245 * vis)),
        )
