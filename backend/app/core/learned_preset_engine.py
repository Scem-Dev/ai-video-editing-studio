"""Composable Parametric Renderer for User-Learned / Reference-Inspired Motion Graphic Skills.

Allows newly synthesized skills (`effects_registry/learned_<slug>/`) created from user prompts +
reference images/videos to render rich, colorful, animated 60fps RGBA motion graphics safely without `exec()`.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw

from app.core.caption_curator import sanitize_onscreen_text
from app.core.render_primitives import (
    EffectRenderContext,
    draw_frosted_glass_pill,
    draw_gradient_glow_text,
    draw_rounded_card,
    ease_out_back,
    fit_styled_font,
    hex_to_rgba,
)


def render_learned_blueprint_rgba(
    canvas: Image.Image,
    progress: float,
    frame_idx: int,
    event: Any,
    context: EffectRenderContext,
    blueprint_path: Path,
) -> None:
    """Render a learned custom graphic skill using its `blueprint.json` + runtime `event.parameters`."""
    try:
        bp = json.loads(blueprint_path.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        bp = {}

    params = event.parameters or {}
    archetype = str(params.get("archetype") or bp.get("layout_archetype") or "neon_callout_card")
    bg_hex = str(params.get("bg_color") or bp.get("bg_hex") or "#0f172a")
    accent_hex = str(params.get("accent_color") or bp.get("accent_hex") or "#facc15")
    sec_hex = str(params.get("secondary_color") or bp.get("secondary_hex") or "#ec4899")
    txt_hex = str(params.get("text_color") or bp.get("text_hex") or "#ffffff")
    badge_txt = sanitize_onscreen_text(
        str(params.get("badge_text") or bp.get("badge_label") or "KEY INSIGHT"),
        max_words=3,
    ).upper()
    headline = sanitize_onscreen_text(
        str(
            params.get("headline")
            or params.get("title")
            or params.get("text")
            or bp.get("sample_headline")
            or "HIGHLIGHT"
        ),
        max_words=5,
    )
    subtitle = sanitize_onscreen_text(str(params.get("subtitle") or ""), max_words=7)
    radius = int(bp.get("corner_radius", 24))
    motion = str(bp.get("entrance_motion") or "spring_pop")
    font_role = str(bp.get("font_role") or "sans_bold")
    if font_role not in ("sans_bold", "serif_italic", "script", "display_condensed"):
        font_role = "sans_bold"

    dur = max(0.3, event.end_sec - event.start_sec)
    t_rel = progress * dur
    enter = ease_out_back(min(1.0, t_rel / 0.30))
    exit_p = min(1.0, max(0.0, (dur - t_rel) / 0.22)) if dur > 0.6 else 1.0

    w, h = context.width, context.height
    is_portrait = h > w
    base_dim = min(w, h)
    draw = ImageDraw.Draw(canvas, "RGBA")

    card_w = int(w * (0.82 if is_portrait else 0.44))
    card_h = int(base_dim * (0.20 if subtitle else 0.16))
    cx_norm = float(event.position.x_norm if event.position else 0.5)
    cy_norm = float(event.position.y_norm if event.position else (0.18 if is_portrait else 0.22))

    cx = int(w * cx_norm)
    cy = int(h * cy_norm)
    if motion == "slide_up":
        cy += int((1.0 - enter) * 56)
    elif motion == "sweep_right":
        cx -= int((1.0 - enter) * 80)
    elif motion in ("spring_pop", "zoom_snap"):
        scale = max(0.25, min(1.08, enter))
        card_w = int(card_w * scale)
        card_h = int(card_h * scale)

    x1 = max(18, min(w - card_w - 18, cx - card_w // 2))
    y1 = max(18, min(h - card_h - 18, cy - card_h // 2))
    x2, y2 = x1 + card_w, y1 + card_h

    acc_rgba = hex_to_rgba(accent_hex, int(245 * exit_p))
    sec_rgba = hex_to_rgba(sec_hex, int(235 * exit_p))
    bg_rgba = hex_to_rgba(bg_hex, int(222 * exit_p))
    txt_rgba = hex_to_rgba(txt_hex, int(255 * exit_p))

    if archetype in ("glass_quote_banner", "neon_callout_card"):
        draw_frosted_glass_pill(
            canvas,
            (x1, y1, x2, y2),
            base_frame_bgr=context.current_frame_bgr,
            tint_rgba=(bg_rgba[0], bg_rgba[1], bg_rgba[2], int(188 * exit_p)),
            border_rgba=acc_rgba,
            radius=radius,
            blur_sigma=12.0,
            glow_rgb=(acc_rgba[0], acc_rgba[1], acc_rgba[2]),
            opacity=exit_p,
        )
        draw = ImageDraw.Draw(canvas, "RGBA")
    elif archetype == "cyber_hud_frame":
        draw_rounded_card(draw, (x1, y1, x2, y2), fill=bg_rgba, outline=acc_rgba, radius=8, width=3)
        tick = max(14, card_h // 4)
        for bx, by, sx, sy in ((x1, y1, 1, 1), (x2, y1, -1, 1), (x1, y2, 1, -1), (x2, y2, -1, -1)):
            draw.line((bx, by, bx + sx * tick, by), fill=sec_rgba, width=5)
            draw.line((bx, by, bx, by + sy * tick), fill=sec_rgba, width=5)
    elif archetype == "split_versus_card":
        mid_x = (x1 + x2) // 2
        draw_rounded_card(draw, (x1, y1, mid_x - 4, y2), fill=bg_rgba, outline=acc_rgba, radius=radius, width=3)
        draw_rounded_card(draw, (mid_x + 4, y1, x2, y2), fill=bg_rgba, outline=sec_rgba, radius=radius, width=3)
    else:
        # `floating_stat_pill`, `handdrawn_sketch_note`, `gradient_kinetic_stamp`
        draw_rounded_card(draw, (x1, y1, x2, y2), fill=bg_rgba, outline=acc_rgba, radius=radius, width=4)
        if archetype == "handdrawn_sketch_note":
            wobble = int(3 * math.sin(progress * math.pi * 4))
            draw.rounded_rectangle(
                (x1 + 5, y1 + 5 + wobble, x2 - 5, y2 - 5 + wobble),
                radius=max(6, radius - 4),
                outline=sec_rgba,
                width=2,
            )

    if badge_txt and card_h >= 68:
        f_b = fit_styled_font(draw, badge_txt, card_w - 48, max(18, int(card_h * 0.19)), role="sans_bold", min_size=14)
        bb_b = draw.textbbox((0, 0), badge_txt, font=f_b)
        bw = (bb_b[2] - bb_b[0]) + 24
        bh = (bb_b[3] - bb_b[1]) + 10
        bx1 = x1 + 22
        by1 = y1 + 12
        draw.rounded_rectangle((bx1, by1, bx1 + bw, by1 + bh), radius=bh // 2, fill=sec_rgba)
        draw.text((bx1 + 12, by1 + 4 - bb_b[1]), badge_txt, font=f_b, fill=(12, 14, 22, int(255 * exit_p)))

    if archetype == "split_versus_card" and "|" in str(params.get("headline") or ""):
        parts = [
            sanitize_onscreen_text(p, max_words=3).upper() for p in str(params.get("headline")).split("|") if p.strip()
        ]
        left_t = parts[0] if parts else headline.upper()
        right_t = parts[1] if len(parts) > 1 else (subtitle.upper() or "NEXT LEVEL")
        mid_x = (x1 + x2) // 2
        half_w = (card_w // 2) - 32
        f_l = fit_styled_font(draw, left_t, half_w, int(card_h * 0.32), role=font_role, min_size=18)
        f_r = fit_styled_font(draw, right_t, half_w, int(card_h * 0.32), role=font_role, min_size=18)
        ty = y1 + int(card_h * 0.44)
        draw.text((x1 + 20, ty), left_t, font=f_l, fill=(acc_rgba[0], acc_rgba[1], acc_rgba[2], int(255 * exit_p)))
        draw.text((mid_x + 20, ty), right_t, font=f_r, fill=txt_rgba)
        return

    disp_head = headline.upper() if font_role in ("sans_bold", "display_condensed") else headline
    f_h = fit_styled_font(draw, disp_head, card_w - 48, max(26, int(card_h * 0.36)), role=font_role, min_size=20)
    hb = draw.textbbox((0, 0), disp_head, font=f_h)
    hx = x1 + (card_w - (hb[2] - hb[0])) // 2
    hy = y1 + int(card_h * (0.38 if subtitle else 0.44))

    draw_gradient_glow_text(
        canvas,
        (hx, hy),
        disp_head,
        font=f_h,
        top_rgb=(acc_rgba[0], acc_rgba[1], acc_rgba[2]),
        bottom_rgb=(sec_rgba[0], sec_rgba[1], sec_rgba[2]),
        glow_rgb=(acc_rgba[0], acc_rgba[1], acc_rgba[2]),
        glow_sigma=10.5,
        opacity=exit_p,
    )

    if subtitle:
        draw = ImageDraw.Draw(canvas, "RGBA")
        f_s = fit_styled_font(draw, subtitle, card_w - 52, max(18, int(card_h * 0.20)), role="sans_bold", min_size=15)
        sb = draw.textbbox((0, 0), subtitle, font=f_s)
        sx = x1 + (card_w - (sb[2] - sb[0])) // 2
        sy = min(y2 - (sb[3] - sb[1]) - 12, hy + (hb[3] - hb[1]) + 8)
        draw.text((sx, sy - sb[1]), subtitle, font=f_s, fill=txt_rgba)
