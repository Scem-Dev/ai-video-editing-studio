"""Phone Mockup headless Pillow fallback renderer."""

from __future__ import annotations

from PIL import Image, ImageDraw

from app.core.render_primitives import EffectRenderContext, draw_rounded_card, ease_out_back, hex_to_rgba, load_font


def draw_overlay_rgba(canvas: Image.Image, progress: float, frame_idx: int, event, context: EffectRenderContext):
    draw = ImageDraw.Draw(canvas, "RGBA")
    enter = ease_out_back(min(1.0, progress * 3.5))
    accent = hex_to_rgba(str(event.parameters.get("accent_color", "#38bdf8")))
    app_title = str(event.parameters.get("app_title", "Studio Mobile"))
    headline = str(event.parameters.get("screen_headline", "1-Click Export"))

    pw, ph = int(context.height * 0.25), int(context.height * 0.46)
    cx = int(event.position.x_norm * context.width)
    cy = int(event.position.y_norm * context.height + (1.0 - enter) * 35)
    x1 = max(24, min(context.width - pw - 24, cx - pw // 2))
    y1 = max(24, min(context.height - ph - 24, cy - ph // 2))

    # Phone chassis & screen
    draw_rounded_card(
        draw, (x1, y1, x1 + pw, y1 + ph), fill=(15, 23, 42, 245), outline=(148, 163, 184, 210), radius=28, width=4
    )
    draw_rounded_card(
        draw, (x1 + 10, y1 + 14, x1 + pw - 10, y1 + ph - 14), fill=(30, 41, 59, 240), outline=accent, radius=20, width=2
    )
    # Notch
    draw.rounded_rectangle((cx - 32, y1 + 22, cx + 32, y1 + 32), radius=5, fill=(9, 11, 16, 255))
    draw.text((x1 + 24, y1 + 56), app_title[:20], font=load_font(int(context.height * 0.02), bold=True), fill=accent)
    draw.text(
        (x1 + 24, y1 + 98),
        headline[:22],
        font=load_font(int(context.height * 0.024), bold=True),
        fill=(248, 250, 252, 255),
    )
