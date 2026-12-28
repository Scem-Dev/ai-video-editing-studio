"""10 Colorful, Scene-Adaptive, 5-Year-Old-Simple Visual Presets.

Distilled from:
- `remotion-dev/template-tiktok` & `vshukla7/remotion-captions-themes`
- `remotion-dev/skills` & `social-media-skills/remotion-shorts-skill`
- `rough-stuff/rough-notation` (sketchy circle & highlighter marker annotations)
- `motion-canvas/motion-canvas` (1-icon + 2-word instant visual comprehension)
- `av/remotion-bits` & `reactvideoeditor/remotion-templates` (big number pop, VS pill, meter, donut ring)
- `lifeprompt-team/remotion-scenes` & `qTipTip/Pylette` (scene-adaptive color harmony)
"""

from __future__ import annotations

import math
import re
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

from app.core.caption_curator import simplify_for_five_year_old
from app.core.design_tokens import resolve_palette
from app.core.render_primitives import (
    EffectRenderContext,
    draw_frosted_glass_pill,
    draw_gradient_glow_text,
    ease_in_out_cubic,
    ease_out_back,
    fit_styled_font,
)
from app.core.video_theme_extractor import text_color_on_rgb


def _scene_pal_for_event(progress: float, event: Any, context: EffectRenderContext, seed: str = "") -> dict[str, Any]:
    t_sec = event.start_sec + progress * (event.end_sec - event.start_sec)
    sc = context.scene_palette_at(t_sec, seed_key=seed or event.effect_id)
    p_name = str((event.parameters or {}).get("palette", "scene_adaptive"))
    return resolve_palette(p_name, phrase_seed=seed or event.effect_id, scene_palette=sc)


def _fade_envelope(progress: float, event: Any) -> float:
    dur = max(0.3, event.end_sec - event.start_sec)
    t_rel = progress * dur
    enter = min(1.0, t_rel / 0.18)
    exit_a = min(1.0, max(0.0, (dur - t_rel) / 0.18))
    return float(min(enter, exit_a))


def _top_safe_y(event: Any, context: EffectRenderContext) -> int:
    is_portrait = context.height > context.width
    yn = float(event.position.y_norm if event.position else (0.16 if is_portrait else 0.18))
    if is_portrait and yn > 0.34:
        yn = 0.16
    return int(context.height * yn)


# 1. BIG NUMBER POP (`3 TYPES`, `500+ CYCLES`, `50% OFF`)
def draw_big_number_pop_rgba(
    canvas: Image.Image, progress: float, frame_idx: int, event: Any, ctx: EffectRenderContext
):
    alpha = _fade_envelope(progress, event)
    if alpha <= 0.03:
        return
    p = event.parameters or {}
    raw = str(p.get("headline") or p.get("text") or p.get("title") or "")
    num_str = str(p.get("number") or p.get("stat_value") or "").strip()
    label = str(p.get("label") or "").strip()
    if not num_str:
        m = re.search(r"[$₹]?\d[\d,.+%xX-]*", raw)
        num_str = m.group(0) if m else "3X"
        rest = raw.replace(num_str, " ").strip() if m else raw
        label = simplify_for_five_year_old(rest or label or "BETTER", max_words=2)
    else:
        label = simplify_for_five_year_old(label or raw or "KEY FACT", max_words=2)

    pal = _scene_pal_for_event(progress, event, ctx, seed=num_str + label)
    w, h = ctx.width, ctx.height
    base = min(w, h)
    pop = ease_out_back(min(1.0, progress * 3.8))
    cy = int(_top_safe_y(event, ctx) + (1.0 - pop) * 24)

    draw = ImageDraw.Draw(canvas, "RGBA")
    f_num = fit_styled_font(draw, num_str, int(w * 0.38), int(base * 0.105), role="display_condensed", min_size=36)
    f_lbl = fit_styled_font(draw, label, int(w * 0.48), int(base * 0.056), role="sans_bold", min_size=24)
    nb = draw.textbbox((0, 0), num_str, font=f_num)
    lb = draw.textbbox((0, 0), label, font=f_lbl)
    nw, nh = nb[2] - nb[0], nb[3] - nb[1]
    lw, lh = lb[2] - lb[0], lb[3] - lb[1]

    pad_x = int(base * 0.045)
    gap = int(base * 0.032)
    pill_w = min(w - 36, nw + gap + lw + pad_x * 2 + 24)
    pill_h = max(nh, lh) + int(base * 0.055)
    x1, y1 = (w - pill_w) // 2, max(20, cy - pill_h // 2)
    tint = pal.get("card_tint_rgba", (14, 18, 28, 215))

    draw_frosted_glass_pill(
        canvas,
        (x1, y1, x1 + pill_w, y1 + pill_h),
        base_frame_bgr=ctx.current_frame_bgr,
        tint_rgba=tint,
        border_rgba=(*pal["bottom_rgb"], 235),
        radius=pill_h // 2,
        glow_rgb=pal["glow_rgb"],
        glow_center_rel=(0.25, 0.5),
        opacity=alpha,
    )
    nx = x1 + pad_x
    ny = y1 + (pill_h - nh) // 2
    draw_gradient_glow_text(
        canvas,
        (nx, ny),
        num_str,
        font=f_num,
        top_rgb=pal["top_rgb"],
        bottom_rgb=pal["bottom_rgb"],
        glow_rgb=pal["glow_rgb"],
        glow_sigma=11.0,
        opacity=alpha,
    )
    draw = ImageDraw.Draw(canvas, "RGBA")
    lx = nx + nw + gap
    ly = y1 + (pill_h - lh) // 2 - lb[1]
    draw.text((lx + 2, ly + 3), label, font=f_lbl, fill=(0, 0, 0, int(215 * alpha)))
    draw.text((lx, ly), label, font=f_lbl, fill=(255, 255, 255, int(255 * alpha)))


# 2. SIMPLE GOOD / BAD PILL (`✔ SAVES MONEY` or `✖ HIGH COST`)
def draw_simple_good_bad_rgba(
    canvas: Image.Image, progress: float, frame_idx: int, event: Any, ctx: EffectRenderContext
):
    alpha = _fade_envelope(progress, event)
    if alpha <= 0.03:
        return
    p = event.parameters or {}
    verdict = str(p.get("verdict", "good")).lower()
    raw = str(
        p.get("text") or p.get("headline") or p.get("title") or ("BEST CHOICE" if verdict == "good" else "AVOID THIS")
    )
    if any(bad_w in raw.lower() for bad_w in ("bad", "avoid", "no ", "dont", "heavy", "high cost", "problem")):
        verdict = "bad"
    label = simplify_for_five_year_old(raw, max_words=3) or ("GOOD" if verdict == "good" else "AVOID")

    pal = _scene_pal_for_event(progress, event, ctx, seed=label)
    from app.core.color_palettes import get_active_studio_palette

    if get_active_studio_palette() is not None:
        badge_rgb = pal["bottom_rgb"] if verdict == "good" else pal.get("secondary_rgb", pal["bottom_rgb"])
        tint_rgba = pal.get("card_tint_rgba", (14, 18, 26, 222))
    else:
        badge_rgb = (34, 197, 94) if verdict == "good" else (244, 63, 94)
        tint_rgba = (14, 18, 26, 218)
    w, h = ctx.width, ctx.height
    base = min(w, h)
    pop = ease_out_back(min(1.0, progress * 3.8))
    cy = int(_top_safe_y(event, ctx) + (1.0 - pop) * 24)

    draw = ImageDraw.Draw(canvas, "RGBA")
    f_lbl = fit_styled_font(draw, label, int(w * 0.62), int(base * 0.058), role="sans_bold", min_size=24)
    lb = draw.textbbox((0, 0), label, font=f_lbl)
    lw, lh = lb[2] - lb[0], lb[3] - lb[1]
    icon_r = max(24, int(base * 0.038))
    pad = int(base * 0.032)
    pill_w = min(w - 36, icon_r * 2 + lw + pad * 3)
    pill_h = max(icon_r * 2 + 20, lh + int(base * 0.05))
    x1, y1 = (w - pill_w) // 2, max(20, cy - pill_h // 2)

    draw_frosted_glass_pill(
        canvas,
        (x1, y1, x1 + pill_w, y1 + pill_h),
        base_frame_bgr=ctx.current_frame_bgr,
        tint_rgba=tint_rgba,
        border_rgba=(*badge_rgb, 235),
        radius=pill_h // 2,
        glow_rgb=badge_rgb,
        glow_center_rel=(0.2, 0.5),
        opacity=alpha,
    )
    draw = ImageDraw.Draw(canvas, "RGBA")
    icx = x1 + pad + icon_r
    icy = y1 + pill_h // 2
    draw.ellipse((icx - icon_r, icy - icon_r, icx + icon_r, icy + icon_r), fill=(*badge_rgb, int(250 * alpha)))
    s = int(icon_r * 0.46)
    if verdict == "good":
        draw.line(
            [(icx - s, icy), (icx - s // 4, icy + int(s * 0.75)), (icx + s, icy - int(s * 0.75))],
            fill=(255, 255, 255, int(255 * alpha)),
            width=6,
        )
    else:
        draw.line([(icx - s, icy - s), (icx + s, icy + s)], fill=(255, 255, 255, int(255 * alpha)), width=6)
        draw.line([(icx - s, icy + s), (icx + s, icy - s)], fill=(255, 255, 255, int(255 * alpha)), width=6)

    tx = icx + icon_r + pad
    ty = y1 + (pill_h - lh) // 2 - lb[1]
    draw.text((tx + 2, ty + 2), label, font=f_lbl, fill=(0, 0, 0, int(215 * alpha)))
    draw.text((tx, ty), label, font=f_lbl, fill=(255, 255, 255, int(255 * alpha)))


# 3. VS SPLIT PILL (`LEAD` VS `LITHIUM`)
def draw_vs_split_pill_rgba(canvas: Image.Image, progress: float, frame_idx: int, event: Any, ctx: EffectRenderContext):
    alpha = _fade_envelope(progress, event)
    if alpha <= 0.03:
        return
    p = event.parameters or {}
    left_txt = simplify_for_five_year_old(str(p.get("left_label") or "OPTION A"), max_words=2) or "OLD"
    right_txt = simplify_for_five_year_old(str(p.get("right_label") or "OPTION B"), max_words=2) or "NEW"
    pal = _scene_pal_for_event(progress, event, ctx, seed=left_txt + right_txt)
    col_a = pal.get("primary_rgb", pal["bottom_rgb"])
    col_b = pal["bottom_rgb"] if "primary_rgb" in pal else pal.get("secondary_rgb", (56, 189, 248))

    w, h = ctx.width, ctx.height
    base = min(w, h)
    cy = _top_safe_y(event, ctx)
    pill_w = int(w * (0.86 if h > w else 0.52))
    pill_h = int(base * 0.115)
    x1, y1 = (w - pill_w) // 2, max(20, cy - pill_h // 2)
    mid_x = w // 2

    draw = ImageDraw.Draw(canvas, "RGBA")
    rad = pill_h // 2
    draw.rounded_rectangle((x1, y1, mid_x + 12, y1 + pill_h), radius=rad, fill=(*col_a, int(238 * alpha)))
    draw.rounded_rectangle((mid_x - 12, y1, x1 + pill_w, y1 + pill_h), radius=rad, fill=(*col_b, int(238 * alpha)))
    draw.rounded_rectangle(
        (x1, y1, x1 + pill_w, y1 + pill_h), radius=rad, outline=(255, 255, 255, int(220 * alpha)), width=3
    )

    half_w = pill_w // 2 - 48
    f_l = fit_styled_font(draw, left_txt, half_w, int(base * 0.046), role="sans_bold", min_size=18)
    f_r = fit_styled_font(draw, right_txt, half_w, int(base * 0.046), role="sans_bold", min_size=18)
    bl = draw.textbbox((0, 0), left_txt, font=f_l)
    br = draw.textbbox((0, 0), right_txt, font=f_r)
    draw.text(
        (x1 + (pill_w // 2 - 24 - (bl[2] - bl[0])) // 2, y1 + (pill_h - (bl[3] - bl[1])) // 2 - bl[1]),
        left_txt,
        font=f_l,
        fill=text_color_on_rgb(col_a),
    )
    draw.text(
        (mid_x + 24 + (pill_w // 2 - 24 - (br[2] - br[0])) // 2, y1 + (pill_h - (br[3] - br[1])) // 2 - br[1]),
        right_txt,
        font=f_r,
        fill=text_color_on_rgb(col_b),
    )

    vs_r = int(pill_h * 0.42)
    draw.ellipse(
        (mid_x - vs_r, cy - vs_r, mid_x + vs_r, cy + vs_r),
        fill=(12, 15, 24, int(255 * alpha)),
        outline=(255, 255, 255, int(245 * alpha)),
        width=3,
    )
    f_vs = fit_styled_font(draw, "VS", vs_r * 2 - 8, int(base * 0.034), role="sans_bold", min_size=14)
    bv = draw.textbbox((0, 0), "VS", font=f_vs)
    draw.text(
        (mid_x - (bv[2] - bv[0]) // 2, cy - (bv[3] - bv[1]) // 2 - bv[1]),
        "VS",
        font=f_vs,
        fill=(255, 255, 255, int(255 * alpha)),
    )


# 4. ROUGH CIRCLE HIGHLIGHT (`rough-stuff/rough-notation` hand-sketched circle)
def draw_rough_circle_rgba(canvas: Image.Image, progress: float, frame_idx: int, event: Any, ctx: EffectRenderContext):
    alpha = _fade_envelope(progress, event)
    if alpha <= 0.03:
        return
    p = event.parameters or {}
    word = (
        simplify_for_five_year_old(
            str(p.get("text") or p.get("headline") or p.get("title") or "IMPORTANT"), max_words=4
        )
        or "KEY POINT"
    )
    pal = _scene_pal_for_event(progress, event, ctx, seed=word)
    col = pal["bottom_rgb"]

    w, h = ctx.width, ctx.height
    base = min(w, h)
    cy = _top_safe_y(event, ctx)
    draw = ImageDraw.Draw(canvas, "RGBA")
    f_w = fit_styled_font(draw, word, int(w * 0.68), int(base * 0.068), role="sans_bold", min_size=28)
    bb = draw.textbbox((0, 0), word, font=f_w)
    tw, th = bb[2] - bb[0], bb[3] - bb[1]

    pad_x, pad_y = 44, 28
    draw_frosted_glass_pill(
        canvas,
        ((w - tw) // 2 - pad_x, cy - th // 2 - pad_y, (w + tw) // 2 + pad_x, cy + th // 2 + pad_y),
        base_frame_bgr=ctx.current_frame_bgr,
        tint_rgba=(12, 16, 26, 232),
        border_rgba=(*col, 210),
        radius=30,
        opacity=alpha,
    )
    draw = ImageDraw.Draw(canvas, "RGBA")
    tx, ty = (w - tw) // 2, cy - th // 2 - bb[1]
    draw.text((tx + 3, ty + 3), word, font=f_w, fill=(0, 0, 0, int(225 * alpha)))
    draw.text((tx, ty), word, font=f_w, fill=(255, 255, 255, int(255 * alpha)))

    # Animated double sketchy Rough-Notation ellipse sweeping 0..380 deg
    sweep = ease_in_out_cubic(min(1.0, progress / 0.55))
    rx, ry = tw // 2 + 30, th // 2 + 20
    for pass_i in range(2):
        pts = []
        max_steps = int(42 * sweep)
        for s in range(max_steps + 1):
            ang = (s / 40.0) * math.pi * 2.08 + pass_i * 0.25
            jitter = math.sin(s * 0.9 + pass_i * 2.1) * 2.5
            px = int(w // 2 + math.cos(ang) * (rx + pass_i * 3 + jitter))
            py = int(cy + math.sin(ang) * (ry - pass_i * 2 + jitter))
            pts.append((px, py))
        if len(pts) >= 2:
            draw.line(pts, fill=(*col, int((245 if pass_i == 0 else 170) * alpha)), width=6 if pass_i == 0 else 3)


# 5. ROUGH MARKER HIGHLIGHT SWIPE (`rough-stuff/rough-notation` highlighter)
def draw_rough_marker_rgba(canvas: Image.Image, progress: float, frame_idx: int, event: Any, ctx: EffectRenderContext):
    alpha = _fade_envelope(progress, event)
    if alpha <= 0.03:
        return
    p = event.parameters or {}
    word = (
        simplify_for_five_year_old(str(p.get("text") or p.get("headline") or p.get("title") or "BIG IDEA"), max_words=3)
        or "BIG IDEA"
    )
    pal = _scene_pal_for_event(progress, event, ctx, seed=word)
    col = pal["bottom_rgb"]

    w, h = ctx.width, ctx.height
    base = min(w, h)
    cy = _top_safe_y(event, ctx)
    draw = ImageDraw.Draw(canvas, "RGBA")
    f_w = fit_styled_font(draw, word, int(w * 0.78), int(base * 0.068), role="sans_bold", min_size=26)
    bb = draw.textbbox((0, 0), word, font=f_w)
    tw, th = bb[2] - bb[0], bb[3] - bb[1]

    # Fast 16% snap-swipe so the highlighter bar covers the full phrase immediately without text spilling off-bar!
    swipe = ease_in_out_cubic(min(1.0, progress / 0.16))
    mx1 = (w - tw) // 2 - 26
    mx2 = mx1 + int((tw + 52) * swipe)
    my1, my2 = cy - th // 2 - 14, cy + th // 2 + 16
    if mx2 > mx1 + 8:
        draw.polygon(
            [(mx1 + 8, my1), (mx2, my1 - 3), (mx2 - 8, my2), (mx1, my2 + 3)],
            fill=(*col, int(245 * alpha)),
        )
    tx, ty = (w - tw) // 2 - bb[0], cy - th // 2 - bb[1]
    ink = text_color_on_rgb(col) if swipe > 0.5 else (255, 255, 255, int(255 * alpha))
    draw.text(
        (tx, ty),
        word,
        font=f_w,
        fill=(ink[0], ink[1], ink[2], int(255 * alpha)),
        stroke_width=2,
        stroke_fill=(10, 12, 18, int(210 * alpha)),
    )


# 6. SIMPLE STEP BADGE (`#1 DAILY USE`, `#2 LONG LIFE`, `#3 LOW COST`)
def draw_simple_step_badge_rgba(
    canvas: Image.Image, progress: float, frame_idx: int, event: Any, ctx: EffectRenderContext
):
    alpha = _fade_envelope(progress, event)
    if alpha <= 0.03:
        return
    p = event.parameters or {}
    step_num = int(p.get("step_number") or 1)
    raw = str(p.get("title") or p.get("headline") or p.get("text") or "FIRST POINT")
    m = re.match(r"^#?(\d+)[\s:.)-]+(.*)$", raw.strip())
    if m:
        step_num = int(m.group(1))
        raw = m.group(2)
    label = simplify_for_five_year_old(raw, max_words=3) or f"POINT {step_num}"
    pal = _scene_pal_for_event(progress, event, ctx, seed=f"step_{step_num}_{label}")
    col = pal["bottom_rgb"]

    w, h = ctx.width, ctx.height
    base = min(w, h)
    pop = ease_out_back(min(1.0, progress * 3.8))
    cy = int(_top_safe_y(event, ctx) + (1.0 - pop) * 22)

    draw = ImageDraw.Draw(canvas, "RGBA")
    f_lbl = fit_styled_font(draw, label, int(w * 0.60), int(base * 0.056), role="sans_bold", min_size=24)
    lb = draw.textbbox((0, 0), label, font=f_lbl)
    lw, lh = lb[2] - lb[0], lb[3] - lb[1]
    r = max(28, int(base * 0.044))
    pad = int(base * 0.028)
    pill_w = min(w - 36, r * 2 + lw + pad * 3)
    pill_h = max(r * 2 + 16, lh + int(base * 0.048))
    x1, y1 = (w - pill_w) // 2, max(20, cy - pill_h // 2)

    draw_frosted_glass_pill(
        canvas,
        (x1, y1, x1 + pill_w, y1 + pill_h),
        base_frame_bgr=ctx.current_frame_bgr,
        tint_rgba=pal.get("card_tint_rgba", (14, 18, 28, 215)),
        border_rgba=(*col, 230),
        radius=pill_h // 2,
        glow_rgb=pal["glow_rgb"],
        glow_center_rel=(0.2, 0.5),
        opacity=alpha,
    )
    draw = ImageDraw.Draw(canvas, "RGBA")
    cx_b, cy_b = x1 + pad + r, y1 + pill_h // 2
    draw.ellipse((cx_b - r, cy_b - r, cx_b + r, cy_b + r), fill=(*col, int(250 * alpha)))
    num_txt = f"#{step_num}"
    f_n = fit_styled_font(draw, num_txt, r * 2 - 10, int(base * 0.044), role="sans_bold", min_size=18)
    bn = draw.textbbox((0, 0), num_txt, font=f_n)
    draw.text(
        (cx_b - (bn[2] - bn[0]) // 2, cy_b - (bn[3] - bn[1]) // 2 - bn[1]),
        num_txt,
        font=f_n,
        fill=text_color_on_rgb(col),
    )

    tx = cx_b + r + pad
    ty = y1 + (pill_h - lh) // 2 - lb[1]
    draw.text((tx + 2, ty + 2), label, font=f_lbl, fill=(0, 0, 0, int(215 * alpha)))
    draw.text((tx, ty), label, font=f_lbl, fill=(255, 255, 255, int(255 * alpha)))


# 7. COLORFUL METER BAR (`BATTERY LIFE 85%`)
def draw_colorful_meter_rgba(
    canvas: Image.Image, progress: float, frame_idx: int, event: Any, ctx: EffectRenderContext
):
    alpha = _fade_envelope(progress, event)
    if alpha <= 0.03:
        return
    p = event.parameters or {}
    label = (
        simplify_for_five_year_old(str(p.get("label") or p.get("title") or p.get("headline") or "SCORE"), max_words=2)
        or "POWER"
    )
    pct = max(5, min(100, int(float(p.get("percent", 85)))))
    pal = _scene_pal_for_event(progress, event, ctx, seed=label)
    col = pal["bottom_rgb"]

    w, h = ctx.width, ctx.height
    base = min(w, h)
    cy = _top_safe_y(event, ctx)
    cw = int(w * (0.82 if h > w else 0.44))
    ch = int(base * 0.145)
    x1, y1 = (w - cw) // 2, max(20, cy - ch // 2)

    draw_frosted_glass_pill(
        canvas,
        (x1, y1, x1 + cw, y1 + ch),
        base_frame_bgr=ctx.current_frame_bgr,
        tint_rgba=pal.get("card_tint_rgba", (14, 18, 28, 215)),
        border_rgba=(*col, 210),
        radius=26,
        glow_rgb=pal["glow_rgb"],
        opacity=alpha,
    )
    draw = ImageDraw.Draw(canvas, "RGBA")
    t_fill = min(1.0, progress / 0.24)
    fill_p = 1.0 - (1.0 - t_fill) ** 3
    shown_pct = int(round(pct * (0.35 + 0.65 * fill_p))) if progress < 0.24 else pct

    f_l = fit_styled_font(draw, label, int(cw * 0.65), int(base * 0.042), role="sans_bold", min_size=20)
    pct_str = f"{shown_pct}%"
    f_p = fit_styled_font(draw, pct_str, int(cw * 0.28), int(base * 0.046), role="sans_bold", min_size=20)
    draw.text((x1 + 28, y1 + 18), label, font=f_l, fill=(255, 255, 255, int(255 * alpha)))
    bp = draw.textbbox((0, 0), pct_str, font=f_p)
    draw.text((x1 + cw - 28 - (bp[2] - bp[0]), y1 + 16), pct_str, font=f_p, fill=(*col, int(255 * alpha)))

    bx1, bx2 = x1 + 28, x1 + cw - 28
    by1, by2 = y1 + ch - 42, y1 + ch - 18
    draw.rounded_rectangle((bx1, by1, bx2, by2), radius=12, fill=(255, 255, 255, int(45 * alpha)))
    fw = max(24, int((bx2 - bx1) * (shown_pct / 100.0)))
    draw.rounded_rectangle((bx1, by1, bx1 + fw, by2), radius=12, fill=(*col, int(250 * alpha)))


# 8. DONUT RING STAT (`90% SAFE`)
def draw_donut_ring_rgba(canvas: Image.Image, progress: float, frame_idx: int, event: Any, ctx: EffectRenderContext):
    alpha = _fade_envelope(progress, event)
    if alpha <= 0.03:
        return
    p = event.parameters or {}
    pct = max(10, min(100, int(float(p.get("percent", 90)))))
    label = (
        simplify_for_five_year_old(str(p.get("label") or p.get("title") or p.get("headline") or "SUCCESS"), max_words=2)
        or "RESULT"
    )
    pal = _scene_pal_for_event(progress, event, ctx, seed=label)
    col = pal["bottom_rgb"]

    w, h = ctx.width, ctx.height
    base = min(w, h)
    cy = _top_safe_y(event, ctx)
    cw = int(w * (0.78 if h > w else 0.40))
    ch = int(base * 0.155)
    x1, y1 = (w - cw) // 2, max(20, cy - ch // 2)

    draw_frosted_glass_pill(
        canvas,
        (x1, y1, x1 + cw, y1 + ch),
        base_frame_bgr=ctx.current_frame_bgr,
        tint_rgba=pal.get("card_tint_rgba", (14, 18, 28, 215)),
        border_rgba=(*col, 215),
        radius=30,
        glow_rgb=pal["glow_rgb"],
        opacity=alpha,
    )
    draw = ImageDraw.Draw(canvas, "RGBA")
    r = int(ch * 0.36)
    rcx, rcy = x1 + 36 + r, y1 + ch // 2
    t_fill = min(1.0, progress / 0.24)
    fill_p = 1.0 - (1.0 - t_fill) ** 3
    end_deg = -90.0 + 360.0 * (pct / 100.0) * fill_p
    draw.arc((rcx - r, rcy - r, rcx + r, rcy + r), start=0, end=360, fill=(255, 255, 255, int(45 * alpha)), width=12)
    draw.arc((rcx - r, rcy - r, rcx + r, rcy + r), start=-90, end=end_deg, fill=(*col, int(252 * alpha)), width=12)

    shown_val = int(round(pct * (0.40 + 0.60 * fill_p))) if progress < 0.24 else pct
    val_s = f"{shown_val}%"
    f_v = fit_styled_font(draw, val_s, r * 2 - 22, int(base * 0.034), role="sans_bold", min_size=16)
    bv = draw.textbbox((0, 0), val_s, font=f_v)
    draw.text(
        (rcx - (bv[2] - bv[0]) // 2, rcy - (bv[3] - bv[1]) // 2 - bv[1]),
        val_s,
        font=f_v,
        fill=(255, 255, 255, int(255 * alpha)),
    )

    tx = rcx + r + 28
    f_l = fit_styled_font(draw, label, x1 + cw - tx - 24, int(base * 0.052), role="sans_bold", min_size=22)
    bl = draw.textbbox((0, 0), label, font=f_l)
    draw.text((tx, rcy - (bl[3] - bl[1]) // 2 - bl[1]), label, font=f_l, fill=(255, 255, 255, int(255 * alpha)))


# 9. ARROW CHANGE BADGE (`↑ 3X MORE` or `↓ LOW COST`)
def draw_arrow_change_rgba(canvas: Image.Image, progress: float, frame_idx: int, event: Any, ctx: EffectRenderContext):
    alpha = _fade_envelope(progress, event)
    if alpha <= 0.03:
        return
    p = event.parameters or {}
    direction = str(p.get("direction", "up")).lower()
    raw = str(
        p.get("text") or p.get("headline") or p.get("title") or ("3X HIGHER" if direction == "up" else "LOW COST")
    )
    if any(dw in raw.lower() for dw in ("low", "less", "drop", "down", "cheap", "save")):
        direction = "down"
    label = simplify_for_five_year_old(raw, max_words=2) or ("UP" if direction == "up" else "DOWN")
    pal = _scene_pal_for_event(progress, event, ctx, seed=label)
    col = pal["bottom_rgb"]

    w, h = ctx.width, ctx.height
    base = min(w, h)
    cy = _top_safe_y(event, ctx)
    draw = ImageDraw.Draw(canvas, "RGBA")
    f_l = fit_styled_font(draw, label, int(w * 0.56), int(base * 0.058), role="sans_bold", min_size=24)
    bl = draw.textbbox((0, 0), label, font=f_l)
    lw, lh = bl[2] - bl[0], bl[3] - bl[1]

    ar = max(24, int(base * 0.038))
    pill_w = min(w - 36, ar * 2 + lw + 88)
    pill_h = max(ar * 2 + 20, lh + 42)
    x1, y1 = (w - pill_w) // 2, max(20, cy - pill_h // 2)

    draw_frosted_glass_pill(
        canvas,
        (x1, y1, x1 + pill_w, y1 + pill_h),
        base_frame_bgr=ctx.current_frame_bgr,
        tint_rgba=pal.get("card_tint_rgba", (14, 18, 28, 215)),
        border_rgba=(*col, 230),
        radius=pill_h // 2,
        glow_rgb=pal["glow_rgb"],
        opacity=alpha,
    )
    draw = ImageDraw.Draw(canvas, "RGBA")
    bounce = int(math.sin(progress * math.pi * 3.0) * 5) * (-1 if direction == "up" else 1)
    acx, acy = x1 + 32 + ar, y1 + pill_h // 2 + bounce
    s = int(ar * 0.65)
    draw.line((acx, acy - s, acx, acy + s), fill=(*col, int(255 * alpha)), width=7)
    if direction == "up":
        draw.line([(acx - s, acy - 2), (acx, acy - s), (acx + s, acy - 2)], fill=(*col, int(255 * alpha)), width=7)
    else:
        draw.line([(acx - s, acy + 2), (acx, acy + s), (acx + s, acy + 2)], fill=(*col, int(255 * alpha)), width=7)

    tx = acx + ar + 22
    ty = y1 + (pill_h - lh) // 2 - bl[1]
    draw.text((tx, ty), label, font=f_l, fill=(255, 255, 255, int(255 * alpha)))


# 10. SCENE MOOD COLORFUL AURA (`lifeprompt-team/remotion-scenes` + `Pylette` edge glow)
def apply_scene_mood_aura_frame(
    frame_bgr: np.ndarray, progress: float, frame_idx: int, event: Any, ctx: EffectRenderContext
) -> np.ndarray:
    h, w = frame_bgr.shape[:2]
    pal = _scene_pal_for_event(progress, event, ctx, seed="aura")
    strength = float((event.parameters or {}).get("intensity", 0.26)) * math.sin(progress * math.pi)
    if strength <= 0.01:
        return frame_bgr
    rgb = pal["bottom_rgb"]
    bgr_glow = np.array([rgb[2], rgb[1], rgb[0]], dtype=np.float32)

    yy = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None, None]
    top_falloff = np.exp(-yy * 5.5)
    bot_falloff = np.exp(-(1.0 - yy) * 6.5)
    mask = np.clip((top_falloff + bot_falloff * 0.7) * strength, 0.0, 0.42)
    out = frame_bgr.astype(np.float32) * (1.0 - mask) + bgr_glow * mask
    return np.clip(out, 0, 255).astype(np.uint8)
