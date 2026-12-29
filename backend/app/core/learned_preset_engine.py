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

    if archetype in ("glass_quote_banner", "neon_callout_card", "liquid_glass_morph"):
        draw_frosted_glass_pill(
            canvas,
            (x1, y1, x2, y2),
            base_frame_bgr=context.current_frame_bgr,
            tint_rgba=(bg_rgba[0], bg_rgba[1], bg_rgba[2], int((156 if archetype == "liquid_glass_morph" else 188) * exit_p)),
            border_rgba=acc_rgba,
            radius=max(radius, 30) if archetype == "liquid_glass_morph" else radius,
            blur_sigma=18.0 if archetype == "liquid_glass_morph" else 12.0,
            glow_rgb=(acc_rgba[0], acc_rgba[1], acc_rgba[2]),
            opacity=exit_p,
        )
        draw = ImageDraw.Draw(canvas, "RGBA")
        if archetype == "liquid_glass_morph":
            # Animated diagonal specular refraction sheen + dual chromatic rim highlight
            sweep_x = int(x1 + (progress * 1.4 - 0.2) * card_w)
            band_w = max(24, card_w // 7)
            poly = [
                (max(x1 + 6, sweep_x - band_w), y1 + 4),
                (min(x2 - 6, sweep_x + band_w // 2), y1 + 4),
                (min(x2 - 6, sweep_x - band_w // 4), y2 - 4),
                (max(x1 + 6, sweep_x - int(band_w * 1.5)), y2 - 4),
            ]
            if x1 + 10 < sweep_x < x2 + band_w:
                draw.polygon(poly, fill=(255, 255, 255, int(42 * exit_p)))
            draw.rounded_rectangle(
                (x1 + 3, y1 + 3, x2 - 3, y2 - 3),
                radius=max(radius, 28),
                outline=(255, 255, 255, int(115 * exit_p)),
                width=2,
            )
    elif archetype == "kinetic_3d_ribbon":
        # Layered 3D depth-extrusion prism stack with orbiting accent glow bars
        tilt_dx = int(12 * math.sin(progress * math.pi * 2.0))
        tilt_dy = int(6 * math.cos(progress * math.pi * 2.0))
        for depth_i in (3, 2, 1):
            off_x = depth_i * 5 + (tilt_dx // 3)
            off_y = depth_i * 5 + (tilt_dy // 2)
            layer_col = sec_rgba if depth_i % 2 == 1 else acc_rgba
            draw.rounded_rectangle(
                (x1 + off_x, y1 + off_y, x2 + off_x, y2 + off_y),
                radius=radius,
                fill=(layer_col[0], layer_col[1], layer_col[2], int((55 + 22 * (4 - depth_i)) * exit_p)),
            )
        draw_rounded_card(draw, (x1, y1, x2, y2), fill=bg_rgba, outline=acc_rgba, radius=radius, width=4)
        # Orbiting neon prism dots
        orbit_x = int(cx + math.cos(progress * math.pi * 3.0) * (card_w * 0.46))
        orbit_y = int(y1 - 8 + math.sin(progress * math.pi * 3.0) * 10)
        draw.ellipse((orbit_x - 8, orbit_y - 8, orbit_x + 8, orbit_y + 8), fill=sec_rgba)
    elif archetype in ("stop_motion_collage", "editorial_magazine_tear"):
        # 12fps quantized tactile paper cutout card with torn-edge notches & offset halftone shadow
        q_step = int(progress * 12) % 3
        jitter_x = (-3, 0, 3)[q_step]
        jitter_y = (2, -2, 1)[q_step]
        sx1, sy1, sx2, sy2 = x1 + jitter_x, y1 + jitter_y, x2 + jitter_x, y2 + jitter_y
        # Bold tactile ink offset shadow
        draw.rectangle((sx1 + 10, sy1 + 10, sx2 + 10, sy2 + 10), fill=(10, 10, 14, int(215 * exit_p)))
        # Paper cutout body (highlighter strip drawn directly behind headline text below!)
        paper_bg = (252, 248, 236, int(248 * exit_p)) if archetype == "stop_motion_collage" else bg_rgba
        draw.rectangle((sx1, sy1, sx2, sy2), fill=paper_bg, outline=acc_rgba, width=5)
        # Halftone accent dots in top-right corner
        for dx_i in range(4):
            for dy_i in range(2):
                px = sx2 - 22 - dx_i * 11
                py = sy1 + 16 + dy_i * 11
                draw.ellipse((px - 3, py - 3, px + 3, py + 3), fill=sec_rgba)
        if archetype == "stop_motion_collage":
            txt_rgba = (18, 18, 24, int(255 * exit_p))
        # Shift inner layout coordinates cleanly to match paper cutout body
        x1, y1, x2, y2 = sx1, sy1, sx2, sy2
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

    badge_bot_y = y1 + 10
    if badge_txt and card_h >= 68:
        f_b = fit_styled_font(draw, badge_txt, card_w - 48, max(16, int(card_h * 0.17)), role="sans_bold", min_size=13)
        bb_b = draw.textbbox((0, 0), badge_txt, font=f_b)
        bw = (bb_b[2] - bb_b[0]) + 22
        bh = (bb_b[3] - bb_b[1]) + 10
        bx1 = x1 + 20
        by1 = y1 + 10
        draw.rounded_rectangle((bx1, by1, bx1 + bw, by1 + bh), radius=bh // 2, fill=sec_rgba)
        draw.text((bx1 + 11 - bb_b[0], by1 + 5 - bb_b[1]), badge_txt, font=f_b, fill=(12, 14, 22, int(255 * exit_p)))
        badge_bot_y = by1 + bh + 8

    if archetype == "split_versus_card" and "|" in str(params.get("headline") or ""):
        parts = [
            sanitize_onscreen_text(p, max_words=3).upper() for p in str(params.get("headline")).split("|") if p.strip()
        ]
        left_t = parts[0] if parts else headline.upper()
        right_t = parts[1] if len(parts) > 1 else (subtitle.upper() or "NEXT LEVEL")
        mid_x = (x1 + x2) // 2
        half_w = (card_w // 2) - 32
        f_l = fit_styled_font(draw, left_t, half_w, int(card_h * 0.32), role=font_role, min_size=16)
        f_r = fit_styled_font(draw, right_t, half_w, int(card_h * 0.32), role=font_role, min_size=16)
        bl = draw.textbbox((0, 0), left_t, font=f_l)
        br = draw.textbbox((0, 0), right_t, font=f_r)
        ty_base = max(badge_bot_y + 4, y1 + int(card_h * 0.44))
        draw.text((x1 + 20 - bl[0], ty_base - bl[1]), left_t, font=f_l, fill=(acc_rgba[0], acc_rgba[1], acc_rgba[2], int(255 * exit_p)))
        draw.text((mid_x + 20 - br[0], ty_base - br[1]), right_t, font=f_r, fill=txt_rgba)
        return

    # Suppress redundant subtitle when it duplicates a word already inside headline (e.g. "SITTING" / "Sitting")
    if subtitle and subtitle.strip().lower() in headline.strip().lower():
        subtitle = ""

    disp_head = headline.upper() if font_role in ("sans_bold", "display_condensed") else headline
    # Reserve vertical room strictly between badge_bot_y and bottom padding (plus subtitle if present)
    sub_reserve = max(28, int(card_h * 0.24)) if subtitle else 14
    avail_head_h = max(24, (y2 - sub_reserve) - badge_bot_y)
    start_head_px = min(max(22, int(card_h * 0.34)), max(22, int(avail_head_h * 0.84)))
    f_h = fit_styled_font(draw, disp_head, card_w - 52, start_head_px, role=font_role, min_size=16)
    hb = draw.textbbox((0, 0), disp_head, font=f_h)
    hw = hb[2] - hb[0]
    hh = hb[3] - hb[1]
    hx = x1 + (card_w - hw) // 2
    hy = badge_bot_y + max(0, (avail_head_h - hh) // 2)

    if archetype == "stop_motion_collage":
        # Light paper background: draw translucent highlighter strip behind the lower half of the headline,
        # then crisp high-contrast dark ink on top (NEVER orange-on-orange glow or top-edge ascender clipping!).
        hi_w = int(min(card_w - 36, hw + 24) * min(1.0, enter * 1.15))
        hi_x1 = max(x1 + 16, hx - 10)
        hi_y1 = max(badge_bot_y, hy + int(hh * 0.48))
        hi_y2 = min(y2 - 8, hy + hh + 5)
        if hi_y2 > hi_y1 + 4:
            draw.rectangle(
                (hi_x1, hi_y1, hi_x1 + max(12, hi_w), hi_y2),
                fill=(acc_rgba[0], acc_rgba[1], acc_rgba[2], int(150 * exit_p)),
            )
        draw.text((hx - hb[0] + 2, hy - hb[1] + 2), disp_head, font=f_h, fill=(255, 255, 255, int(130 * exit_p)))
        draw.text((hx - hb[0], hy - hb[1]), disp_head, font=f_h, fill=txt_rgba)
    else:
        draw_gradient_glow_text(
            canvas,
            (hx - hb[0], hy - hb[1]),
            disp_head,
            font=f_h,
            top_rgb=(acc_rgba[0], acc_rgba[1], acc_rgba[2]),
            bottom_rgb=(sec_rgba[0], sec_rgba[1], sec_rgba[2]),
            glow_rgb=(acc_rgba[0], acc_rgba[1], acc_rgba[2]),
            glow_sigma=9.5,
            opacity=exit_p,
        )

    if subtitle:
        draw = ImageDraw.Draw(canvas, "RGBA")
        f_s = fit_styled_font(draw, subtitle, card_w - 52, max(16, int(card_h * 0.19)), role="sans_bold", min_size=14)
        sb = draw.textbbox((0, 0), subtitle, font=f_s)
        sx = x1 + (card_w - (sb[2] - sb[0])) // 2
        sy = min(y2 - (sb[3] - sb[1]) - 10, hy + hh + 8)
        draw.text((sx - sb[0], sy - sb[1]), subtitle, font=f_s, fill=txt_rgba)
