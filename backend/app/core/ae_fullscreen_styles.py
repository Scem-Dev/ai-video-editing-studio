"""After Effects-Style Full-Screen Motion Graphics Renderers (Zero Cutout / Zero Matting Artifacts!).

Automatically deployed whenever foreground/background separation is low (e.g. dark wall, black chair behind
head, busy background) — and also available directly in the skill catalog.

Every skill strictly obeys the active Top-40 ColorHunt 6-color Studio Palette (`surface_dark`, `primary`,
`secondary`, `accent`, `highlight`, `surface_light`), supports both 9:16 portrait and 16:9 landscape, and
reserves a clean dark-anchored lower subtitle band so captions remain 100% legible.
"""

from __future__ import annotations

import math
import re
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw

from app.core.adaptive_style_engine import resolve_adaptive_style
from app.core.caption_curator import sanitize_onscreen_text
from app.core.color_palettes import PALETTES_BY_ID, StudioColorPalette, get_active_studio_palette
from app.core.editorial_caption_renderer import _draw_starburst_8
from app.core.render_primitives import (
    EffectRenderContext,
    alpha_composite_bgr_over_rgba,
    ease_out_back,
    fit_styled_font,
    hex_to_rgba,
)


def _clamp01(x: float) -> float:
    return max(0.0, min(1.0, float(x)))


def _ease_out_quart(t: float) -> float:
    u = _clamp01(t)
    return 1.0 - (1.0 - u) ** 4


def _ink_on_rgba(rgba: tuple[int, int, int, int], dark: tuple[int, int, int, int], light: tuple[int, int, int, int]):
    luma = 0.299 * rgba[0] + 0.587 * rgba[1] + 0.114 * rgba[2]
    return dark if luma > 152.0 else light


def _resolve_ae_palette(
    frame_bgr: np.ndarray, event: Any, ctx: EffectRenderContext
) -> dict[str, tuple[int, int, int, int]]:
    pal: StudioColorPalette | None = get_active_studio_palette()
    if pal is None:
        raw_meta = getattr(ctx, "adaptive_style", None)
        pid = str(raw_meta.get("color_palette_id") or "") if isinstance(raw_meta, dict) else ""
        pal = PALETTES_BY_ID.get(pid)
    if pal is not None:
        dark = hex_to_rgba(pal.surface_dark_hex, 255)
        accent = hex_to_rgba(pal.accent_hex, 255)
        light = hex_to_rgba(pal.surface_light_hex, 255)
        return {
            "dark": dark,
            "primary": hex_to_rgba(pal.primary_hex, 255),
            "secondary": hex_to_rgba(pal.secondary_hex, 255),
            "accent": accent,
            "highlight": hex_to_rgba(pal.highlight_hex, 255),
            "light": light,
            "ink_on_accent": _ink_on_rgba(accent, dark, light),
        }
    ad = resolve_adaptive_style(frame_bgr, event, ctx)
    dark = hex_to_rgba(ad.backdrop_dark_hex, 255)
    accent = hex_to_rgba(ad.accent_hex, 255)
    light = hex_to_rgba(ad.backdrop_light_hex, 255)
    return {
        "dark": dark,
        "primary": hex_to_rgba(ad.wall_swap_hex, 255),
        "secondary": hex_to_rgba(ad.secondary_hex, 255),
        "accent": accent,
        "highlight": accent,
        "light": light,
        "ink_on_accent": _ink_on_rgba(accent, dark, light),
    }


def _make_ae_backdrop_bgr(
    w: int,
    h: int,
    pal: dict[str, tuple[int, int, int, int]],
    progress: float,
    *,
    variant: str = "mesh_grid",
) -> np.ndarray:
    """Build a rich After Effects-grade animated vector backdrop (subtle gradient mesh + moving dot/grid + glow)."""
    d = pal["dark"]
    p = pal["primary"]
    a = pal["accent"]
    s = pal["secondary"]

    # Smooth vertical + diagonal gradient from `dark` -> `primary`
    yy = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None]
    xx = np.linspace(0.0, 1.0, w, dtype=np.float32)[None, :]
    mix_v = np.clip(0.55 * (1.0 - yy) + 0.25 * xx, 0.0, 1.0)

    r = d[0] * (1.0 - mix_v) + p[0] * mix_v
    g = d[1] * (1.0 - mix_v) + p[1] * mix_v
    b = d[2] * (1.0 - mix_v) + p[2] * mix_v

    # Soft moving ambient After Effects light orb
    orb_cx = 0.78 - 0.14 * math.sin(progress * math.pi)
    orb_cy = 0.22 + 0.06 * math.cos(progress * math.pi)
    dist2 = ((xx - orb_cx) / 0.55) ** 2 + ((yy - orb_cy) / 0.42) ** 2
    glow = np.clip(1.0 - dist2, 0.0, 1.0) ** 2.2 * 0.26
    r = r * (1.0 - glow) + a[0] * glow
    g = g * (1.0 - glow) + a[1] * glow
    b = b * (1.0 - glow) + a[2] * glow

    # Subtle bottom-left secondary depth glow
    dist2_b = ((xx - 0.18) / 0.50) ** 2 + ((yy - 0.72) / 0.36) ** 2
    glow_b = np.clip(1.0 - dist2_b, 0.0, 1.0) ** 2.4 * 0.16
    r = r * (1.0 - glow_b) + s[0] * glow_b
    g = g * (1.0 - glow_b) + s[1] * glow_b
    b = b * (1.0 - glow_b) + s[2] * glow_b

    # Subtle dark anchor at very bottom for crystal-clear subtitles
    bot_dark = np.clip((yy - 0.72) / 0.28, 0.0, 1.0) ** 1.4 * 0.48
    r = r * (1.0 - bot_dark) + (d[0] * 0.55) * bot_dark
    g = g * (1.0 - bot_dark) + (d[1] * 0.55) * bot_dark
    b = b * (1.0 - bot_dark) + (d[2] * 0.55) * bot_dark

    bgr = np.stack([b, g, r], axis=-1).clip(0, 255).astype(np.uint8)

    # Crisp subtle moving architectural grid lines or dot matrix
    grid_layer = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    dr = ImageDraw.Draw(grid_layer, "RGBA")
    step = max(36, int(min(w, h) * 0.085))
    drift = int(progress * step * 0.65)
    line_col = (pal["light"][0], pal["light"][1], pal["light"][2], 18)
    dot_col = (pal["highlight"][0], pal["highlight"][1], pal["highlight"][2], 42)
    if variant == "mesh_grid":
        for gx in range(-step + (drift % step), w + step, step):
            dr.line((gx, 0, gx, h), fill=line_col, width=1)
        for gy in range(-step + (drift % step), h + step, step):
            dr.line((0, gy, w, gy), fill=line_col, width=1)
        for gx in range(step // 2, w, step * 2):
            for gy in range(step // 2, int(h * 0.78), step * 2):
                dr.ellipse((gx - 2, gy - 2, gx + 2, gy + 2), fill=dot_col)
    else:
        for gx in range(step // 2, w, step):
            for gy in range(step // 2, int(h * 0.80), step):
                dr.ellipse((gx - 2, gy - 2, gx + 2, gy + 2), fill=dot_col)

    return alpha_composite_bgr_over_rgba(bgr, grid_layer)


def _blend_ae_transition(src_bgr: np.ndarray, ae_bgr: np.ndarray, progress: float) -> np.ndarray:
    """Snappy After Effects slide/dissolve transition into & out of full-screen motion graphic (zero harsh pop)."""
    h, w = src_bgr.shape[:2]
    if progress < 0.10:
        t = _ease_out_quart(progress / 0.10)
        # Clean directional wipe + cross-dissolve
        cut_y = int(h * (1.0 - t))
        out = src_bgr.copy()
        if cut_y < h:
            blended = cv2.addWeighted(ae_bgr[cut_y:], min(1.0, t * 1.15), src_bgr[cut_y:], max(0.0, 1.0 - t * 1.15), 0)
            out[cut_y:] = blended
        return out
    if progress > 0.90:
        t = _ease_out_quart((1.0 - progress) / 0.10)
        return cv2.addWeighted(ae_bgr, t, src_bgr, 1.0 - t, 0)
    return ae_bgr


def _wrap_lines(draw: ImageDraw.ImageDraw, text: str, font: Any, max_w: int, max_lines: int = 3) -> list[str]:
    words = [w for w in text.strip().split() if w]
    if not words:
        return []
    lines: list[str] = []
    cur = words[0]
    for wd in words[1:]:
        cand = f"{cur} {wd}"
        bb = draw.textbbox((0, 0), cand, font=font)
        if (bb[2] - bb[0]) <= max_w:
            cur = cand
        else:
            lines.append(cur)
            cur = wd
            if len(lines) >= max_lines - 1:
                break
    remaining_idx = sum(len(ln.split()) for ln in lines) + len(cur.split())
    if remaining_idx < len(words) and len(lines) == max_lines - 1:
        tail = " ".join([cur, *words[remaining_idx:]])
        lines.append(tail[:32])
    else:
        lines.append(cur)
    return lines[:max_lines]


# ---------------------------------------------------------------------------
# 1. AE KINETIC TITLE SLATE (`ae_kinetic_title_slate`)
# ---------------------------------------------------------------------------
def render_ae_kinetic_title_slate(
    frame_bgr: np.ndarray,
    progress: float,
    frame_idx: int,
    event: Any,
    ctx: EffectRenderContext,
) -> np.ndarray:
    """Full-screen After Effects kinetic typography slate with geometric accent ribbon & staggered mask reveal."""
    h, w = frame_bgr.shape[:2]
    is_portrait = h > w
    base = min(w, h)
    p = event.parameters or {}
    pal = _resolve_ae_palette(frame_bgr, event, ctx)

    kicker = sanitize_onscreen_text(str(p.get("kicker") or p.get("micro_label") or "KEY INSIGHT"), max_words=3).upper()
    headline = sanitize_onscreen_text(
        str(p.get("headline") or p.get("text") or p.get("title") or "LEVEL UP YOUR SYSTEM"), max_words=6
    ).upper()
    subline = sanitize_onscreen_text(str(p.get("subtitle") or p.get("subline") or ""), max_words=8)

    ae_bgr = _make_ae_backdrop_bgr(w, h, pal, progress, variant="mesh_grid")
    overlay = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay, "RGBA")

    enter = _ease_out_quart(min(1.0, progress / 0.14))
    bar_p = _ease_out_quart(min(1.0, max(0.0, (progress - 0.06) / 0.18)))
    pad_x = int(w * (0.085 if is_portrait else 0.10))
    content_w = w - pad_x * 2

    # Top kinetic accent bar + framing ticks (vertically balanced above subtitle zone when compact!)
    top_y = int(h * (0.21 if (is_portrait and not subline) else (0.14 if is_portrait else 0.16)))
    draw.rounded_rectangle(
        (pad_x, top_y, pad_x + int(content_w * 0.22 * enter), top_y + 7), radius=4, fill=pal["accent"]
    )

    # Rotating editorial starburst top-right
    star_r = max(16, int(base * 0.032))
    _draw_starburst_8(
        draw,
        w - pad_x - star_r,
        top_y + star_r // 2,
        star_r,
        pal["highlight"],
        angle_offset_rad=progress * math.pi * 0.9,
    )

    # Kicker pill sliding in cleanly
    ky = top_y + int(base * 0.055)
    f_k = fit_styled_font(draw, kicker, int(content_w * 0.72), int(base * 0.032), role="sans_bold", min_size=16)
    kb = draw.textbbox((0, 0), kicker, font=f_k)
    kw, kh = kb[2] - kb[0], kb[3] - kb[1]
    kp_x = int(pad_x - (1.0 - enter) * 40)
    draw.rounded_rectangle(
        (kp_x, ky, kp_x + kw + 30, ky + kh + 18),
        radius=max(10, (kh + 18) // 2),
        fill=(pal["accent"][0], pal["accent"][1], pal["accent"][2], 245),
    )
    k_ink = _ink_on_rgba(pal["accent"], pal["dark"], pal["light"])
    draw.text((kp_x + 15 - kb[0], ky + 9 - kb[1]), kicker, font=f_k, fill=k_ink)

    # Giant staggered After Effects display typography — strictly auto-fitted so NO wrapped line clips off-edge!
    max_line_w = int(content_w * 0.94)
    start_px = int(base * (0.115 if is_portrait else 0.098))
    f_head = fit_styled_font(
        draw,
        headline if len(headline) <= 14 else headline[:14],
        max_line_w,
        start_px,
        role="display_condensed",
        min_size=30,
    )
    lines = _wrap_lines(draw, headline, f_head, max_line_w, max_lines=3)
    # Re-verify every wrapped line actually fits inside `max_line_w`; shrink font cleanly if any line overflows!
    longest_ln = (
        max(
            lines,
            key=lambda s: draw.textbbox((0, 0), s, font=f_head)[2] - draw.textbbox((0, 0), s, font=f_head)[0],
        )
        if lines
        else headline
    )
    lb_chk = draw.textbbox((0, 0), longest_ln, font=f_head)
    if (lb_chk[2] - lb_chk[0]) > max_line_w:
        f_head = fit_styled_font(
            draw,
            longest_ln,
            max_line_w,
            max(28, int(start_px * (max_line_w / float(max(1, lb_chk[2] - lb_chk[0]))))),
            role="display_condensed",
            min_size=26,
        )
        lines = _wrap_lines(draw, headline, f_head, max_line_w, max_lines=3)
    cur_y = ky + kh + int(base * 0.075)
    line_gap = int(base * 0.022)
    # Ensure high-contrast bright ink on dark backdrops (never unreadable dark grey during reveal!)
    bright_light = pal["light"]
    if (0.299 * bright_light[0] + 0.587 * bright_light[1] + 0.114 * bright_light[2]) < 205.0:
        bright_light = (248, 250, 252, 255)
    for idx, ln in enumerate(lines):
        ln_t = _ease_out_quart(min(1.0, max(0.0, (progress - 0.01 - idx * 0.025) / 0.10)))
        bb = draw.textbbox((0, 0), ln, font=f_head)
        lh = bb[3] - bb[1]
        dy = int((1.0 - ln_t) * 24)
        col = pal["highlight"] if idx == len(lines) - 1 and len(lines) > 1 else bright_light
        if (0.299 * col[0] + 0.587 * col[1] + 0.114 * col[2]) < 185.0:
            col = bright_light
        a_ln = int(255 * max(0.86, ln_t))
        # Soft drop shadow
        draw.text((pad_x + 3, cur_y + dy + 5 - bb[1]), ln, font=f_head, fill=(0, 0, 0, int(155 * max(0.7, ln_t))))
        draw.text((pad_x, cur_y + dy - bb[1]), ln, font=f_head, fill=(col[0], col[1], col[2], a_ln))
        cur_y += lh + line_gap

    # Animated horizontal divider wipe (morphed into icon_chain, wave_sine, sketch_boil, dashed, neon, etc.)
    div_y = cur_y + int(base * 0.028)
    morph = p.get("_morph") if isinstance(p.get("_morph"), dict) else {}
    m_line_style = str(morph.get("line_style") or "solid_sleek")
    m_vec_id = str(morph.get("vector_id") or "")
    m_motion = str(morph.get("vector_motion") or "float_bob")
    m_finish = str(morph.get("surface_finish") or "sticker_diecut")
    p_hex = f"#{pal['primary'][0]:02x}{pal['primary'][1]:02x}{pal['primary'][2]:02x}"
    s_hex = f"#{pal['secondary'][0]:02x}{pal['secondary'][1]:02x}{pal['secondary'][2]:02x}"
    a_hex = f"#{pal['accent'][0]:02x}{pal['accent'][1]:02x}{pal['accent'][2]:02x}"

    if m_line_style != "solid_sleek" or m_vec_id:
        from app.core.skill_morph_engine import draw_morphed_divider, paste_animated_vault_vector

        draw_morphed_divider(
            overlay,
            pad_x,
            div_y + 3,
            pad_x + max(24, int(content_w * bar_p)),
            div_y + 3,
            line_style=m_line_style,
            color_rgba=pal["highlight"],
            primary_hex=p_hex,
            secondary_hex=s_hex,
            accent_hex=a_hex,
            vector_id=m_vec_id or None,
            frame_idx=frame_idx,
            progress=progress,
            width=5,
        )
        if m_vec_id:
            v_sz = max(136, int(base * 0.255))
            paste_animated_vault_vector(
                overlay,
                m_vec_id,
                w - pad_x - v_sz * 0.42,
                ky + v_sz * 0.34,
                v_sz,
                progress,
                frame_idx,
                motion=m_motion,
                finish=m_finish,
                primary_hex=a_hex,
                secondary_hex=s_hex,
                accent_hex=p_hex,
            )
    else:
        draw.rounded_rectangle(
            (pad_x, div_y, pad_x + int(content_w * bar_p), div_y + 6),
            radius=3,
            fill=pal["secondary"],
        )
        draw.rounded_rectangle(
            (pad_x, div_y, pad_x + int(content_w * 0.36 * bar_p), div_y + 6),
            radius=3,
            fill=pal["highlight"],
        )

    if subline:
        f_sub = fit_styled_font(draw, subline, content_w, int(base * 0.044), role="sans_light", min_size=18)
        sub_lines = _wrap_lines(draw, subline, f_sub, content_w, max_lines=2)
        sy = div_y + int(base * 0.036)
        sub_a = int(235 * _ease_out_quart(min(1.0, max(0.0, (progress - 0.20) / 0.24))))
        for sl in sub_lines:
            sb = draw.textbbox((0, 0), sl, font=f_sub)
            draw.text(
                (pad_x, sy - sb[1]), sl, font=f_sub, fill=(pal["light"][0], pal["light"][1], pal["light"][2], sub_a)
            )
            sy += (sb[3] - sb[1]) + 10

    ae_bgr = alpha_composite_bgr_over_rgba(ae_bgr, overlay)
    return _blend_ae_transition(frame_bgr, ae_bgr, progress)


# ---------------------------------------------------------------------------
# 2. AE SPLIT STAT BOARD (`ae_split_stat_board`)
# ---------------------------------------------------------------------------
def render_ae_split_stat_board(
    frame_bgr: np.ndarray,
    progress: float,
    frame_idx: int,
    event: Any,
    ctx: EffectRenderContext,
) -> np.ndarray:
    """Full-screen After Effects Bento Stat + Insight Board (counting numeral + animated meter + insight panel)."""
    h, w = frame_bgr.shape[:2]
    is_portrait = h > w
    base = min(w, h)
    p = event.parameters or {}
    pal = _resolve_ae_palette(frame_bgr, event, ctx)

    raw_num = str(p.get("stat_value") or p.get("number") or "").strip()
    headline = sanitize_onscreen_text(
        str(p.get("headline") or p.get("title") or p.get("text") or "KEY METRIC"), max_words=5
    ).upper()
    if not raw_num:
        m = re.search(r"[$₹]?\d[\d,.+%xX]*", headline)
        raw_num = m.group(0) if m else "3X"
    subline = sanitize_onscreen_text(str(p.get("subtitle") or p.get("label") or "PROVEN RESULT"), max_words=6).upper()
    pct = max(12, min(100, int(float(p.get("percent") or 86))))

    ae_bgr = _make_ae_backdrop_bgr(w, h, pal, progress, variant="dots")
    overlay = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay, "RGBA")

    pop1 = ease_out_back(min(1.0, progress / 0.26))
    pop2 = _ease_out_quart(min(1.0, max(0.0, (progress - 0.12) / 0.26)))
    pad = int(w * (0.07 if is_portrait else 0.08))
    gap = int(base * 0.032)

    if is_portrait:
        card_w = w - pad * 2
        c1_h = int(h * 0.29)
        c2_h = int(h * 0.21)
        c1_x, c1_y = pad, int(h * 0.14 + (1.0 - pop1) * 32)
        c2_x, c2_y = pad, c1_y + c1_h + gap + int((1.0 - pop2) * 24)
        c1_box = (c1_x, c1_y, c1_x + card_w, c1_y + c1_h)
        c2_box = (c2_x, c2_y, c2_x + card_w, c2_y + c2_h)
    else:
        col_w = (w - pad * 2 - gap) // 2
        ch = int(h * 0.56)
        cy = int(h * 0.16)
        c1_box = (pad, cy + int((1.0 - pop1) * 28), pad + col_w, cy + ch + int((1.0 - pop1) * 28))
        c2_box = (pad + col_w + gap, cy + int((1.0 - pop2) * 28), w - pad, cy + ch + int((1.0 - pop2) * 28))

    rad = max(20, int(base * 0.038))
    # Card 1: Vibrant Palette Accent Bento Card holding giant hero numeral
    draw.rounded_rectangle(
        (c1_box[0] + 4, c1_box[1] + 8, c1_box[2] + 4, c1_box[3] + 8), radius=rad, fill=(0, 0, 0, 120)
    )
    draw.rounded_rectangle(c1_box, radius=rad, fill=pal["accent"], outline=pal["highlight"], width=3)
    c1_ink = _ink_on_rgba(pal["accent"], pal["dark"], pal["light"])

    # Animate count-up if raw_num has digits
    disp_num = raw_num
    m_digits = re.search(r"(\d+)", raw_num)
    if m_digits and progress < 0.34:
        target_v = int(m_digits.group(1))
        cur_v = max(1, int(round(target_v * (0.25 + 0.75 * _ease_out_quart(progress / 0.34)))))
        disp_num = raw_num[: m_digits.start(1)] + str(cur_v) + raw_num[m_digits.end(1) :]

    c1_w = c1_box[2] - c1_box[0]
    c1_h_px = c1_box[3] - c1_box[1]
    f_num = fit_styled_font(
        draw, disp_num, int(c1_w * 0.84), int(c1_h_px * 0.52), role="display_condensed", min_size=42
    )
    nb = draw.textbbox((0, 0), disp_num, font=f_num)
    nw, nh = nb[2] - nb[0], nb[3] - nb[1]
    draw.text(
        (c1_box[0] + (c1_w - nw) // 2 - nb[0], c1_box[1] + int(c1_h_px * 0.44) - nh // 2 - nb[1]),
        disp_num,
        font=f_num,
        fill=c1_ink,
    )
    f_lbl = fit_styled_font(draw, subline, int(c1_w * 0.82), int(base * 0.038), role="sans_bold", min_size=16)
    lb = draw.textbbox((0, 0), subline, font=f_lbl)
    draw.text(
        (c1_box[0] + (c1_w - (lb[2] - lb[0])) // 2 - lb[0], c1_box[3] - int(c1_h_px * 0.22) - lb[1]),
        subline,
        font=f_lbl,
        fill=(c1_ink[0], c1_ink[1], c1_ink[2], 225),
    )

    # Card 2: Deep Glass Insight Card + animated progress gauge
    draw.rounded_rectangle(
        c2_box,
        radius=rad,
        fill=(pal["dark"][0], pal["dark"][1], pal["dark"][2], 230),
        outline=pal["secondary"],
        width=3,
    )
    c2_w = c2_box[2] - c2_box[0]
    c2_pad = int(base * 0.042)
    f_h2 = fit_styled_font(draw, headline, c2_w - c2_pad * 2, int(base * 0.056), role="sans_bold", min_size=20)
    h2_lines = _wrap_lines(draw, headline, f_h2, c2_w - c2_pad * 2, max_lines=2)
    ty = c2_box[1] + c2_pad
    for ln in h2_lines:
        hb = draw.textbbox((0, 0), ln, font=f_h2)
        draw.text((c2_box[0] + c2_pad, ty - hb[1]), ln, font=f_h2, fill=pal["light"])
        ty += (hb[3] - hb[1]) + 10

    # Animated progress meter bar inside Card 2
    bar_x1 = c2_box[0] + c2_pad
    bar_x2 = c2_box[2] - c2_pad
    bar_y2 = c2_box[3] - c2_pad
    bar_y1 = bar_y2 - max(14, int(base * 0.024))
    draw.rounded_rectangle((bar_x1, bar_y1, bar_x2, bar_y2), radius=10, fill=pal["primary"])
    fill_frac = (pct / 100.0) * _ease_out_quart(min(1.0, progress / 0.36))
    fill_x2 = bar_x1 + max(18, int((bar_x2 - bar_x1) * fill_frac))
    draw.rounded_rectangle((bar_x1, bar_y1, fill_x2, bar_y2), radius=10, fill=pal["highlight"])

    _morph_sb = p.get("_morph") if isinstance(p.get("_morph"), dict) else {}
    if _morph_sb.get("vector_id"):
        from app.core.skill_morph_engine import paste_animated_vault_vector

        v_sz = max(128, int(base * 0.24))
        paste_animated_vault_vector(
            overlay,
            str(_morph_sb["vector_id"]),
            w - int(w * 0.17),
            int(h * 0.17),
            v_sz,
            progress,
            frame_idx,
            motion=str(_morph_sb.get("vector_motion") or "float_bob"),
            finish=str(_morph_sb.get("surface_finish") or "sticker_diecut"),
            primary_hex=f"#{pal['accent'][0]:02x}{pal['accent'][1]:02x}{pal['accent'][2]:02x}",
            secondary_hex=f"#{pal['secondary'][0]:02x}{pal['secondary'][1]:02x}{pal['secondary'][2]:02x}",
            accent_hex=f"#{pal['primary'][0]:02x}{pal['primary'][1]:02x}{pal['primary'][2]:02x}",
        )

    ae_bgr = alpha_composite_bgr_over_rgba(ae_bgr, overlay)
    return _blend_ae_transition(frame_bgr, ae_bgr, progress)


# ---------------------------------------------------------------------------
# 3. AE STEP TIMELINE CARD (`ae_step_timeline_card`)
# ---------------------------------------------------------------------------
def render_ae_step_timeline_card(
    frame_bgr: np.ndarray,
    progress: float,
    frame_idx: int,
    event: Any,
    ctx: EffectRenderContext,
) -> np.ndarray:
    """Full-screen After Effects animated step-by-step process timeline with glowing sequential nodes."""
    h, w = frame_bgr.shape[:2]
    is_portrait = h > w
    base = min(w, h)
    p = event.parameters or {}
    pal = _resolve_ae_palette(frame_bgr, event, ctx)

    title = sanitize_onscreen_text(str(p.get("headline") or p.get("title") or "HOW IT WORKS"), max_words=4).upper()
    raw_items = p.get("items") or p.get("steps")
    if isinstance(raw_items, list) and len(raw_items) >= 2:
        steps = [sanitize_onscreen_text(str(x), max_words=4).upper() for x in raw_items[:3] if str(x).strip()]
    else:
        left_l = sanitize_onscreen_text(str(p.get("left_label") or ""), max_words=3).upper()
        right_l = sanitize_onscreen_text(str(p.get("right_label") or ""), max_words=3).upper()
        if left_l and right_l:
            steps = [
                left_l,
                right_l,
                sanitize_onscreen_text(str(p.get("third_label") or "RESULT"), max_words=3).upper(),
            ]
        else:
            steps = ["CLEAR GOAL", "PROVEN METHOD", "STEADY GROWTH"]

    ae_bgr = _make_ae_backdrop_bgr(w, h, pal, progress, variant="mesh_grid")
    overlay = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay, "RGBA")

    pad_x = int(w * (0.08 if is_portrait else 0.10))
    top_y = int(h * (0.11 if is_portrait else 0.12))
    f_tit = fit_styled_font(draw, title, w - pad_x * 2, int(base * 0.068), role="display_condensed", min_size=28)
    tb = draw.textbbox((0, 0), title, font=f_tit)
    draw.text((pad_x, top_y - tb[1]), title, font=f_tit, fill=pal["highlight"])

    start_y = top_y + (tb[3] - tb[1]) + int(base * 0.065)
    avail_h = int(h * (0.50 if is_portrait else 0.56))
    n = max(2, len(steps))
    row_h = max(72, (avail_h - (n - 1) * 18) // n)
    spine_x = pad_x + int(base * 0.055)

    # Vertical animated connector spine drawing top -> bottom (snappy 26% reveal so cards never sit blank!)
    spine_y0 = start_y + row_h // 2
    spine_y1 = start_y + (n - 1) * (row_h + 18) + row_h // 2
    draw.line((spine_x, spine_y0, spine_x, spine_y1), fill=pal["primary"], width=6)
    spine_prog = _ease_out_quart(min(1.0, progress / 0.28))
    draw.line(
        (spine_x, spine_y0, spine_x, int(spine_y0 + (spine_y1 - spine_y0) * spine_prog)),
        fill=pal["accent"],
        width=6,
    )

    node_r = max(22, int(base * 0.042))
    card_x1 = spine_x + node_r + 22
    card_x2 = w - pad_x
    for idx, step_txt in enumerate(steps):
        st_t = _ease_out_quart(min(1.0, max(0.0, (progress - idx * 0.05) / 0.14)))
        cy = start_y + idx * (row_h + 18) + row_h // 2
        active_node = progress >= idx * 0.06
        node_fill = pal["accent"] if active_node else pal["primary"]
        node_ink = _ink_on_rgba(node_fill, pal["dark"], pal["light"])
        draw.ellipse(
            (spine_x - node_r, cy - node_r, spine_x + node_r, cy + node_r),
            fill=node_fill,
            outline=pal["highlight"] if active_node else pal["secondary"],
            width=3,
        )
        num_s = f"0{idx + 1}"
        f_n = fit_styled_font(draw, num_s, node_r * 2 - 10, int(node_r * 0.95), role="sans_bold", min_size=14)
        nb = draw.textbbox((0, 0), num_s, font=f_n)
        draw.text(
            (spine_x - (nb[2] - nb[0]) // 2 - nb[0], cy - (nb[3] - nb[1]) // 2 - nb[1]),
            num_s,
            font=f_n,
            fill=node_ink,
        )

        # Slide-in step card
        dx = int((1.0 - st_t) * 44)
        c_box = (card_x1 + dx, cy - row_h // 2 + 4, card_x2 + dx, cy + row_h // 2 - 4)
        draw.rounded_rectangle(
            c_box,
            radius=18,
            fill=(pal["dark"][0], pal["dark"][1], pal["dark"][2], int(228 * st_t)),
            outline=(pal["accent"][0], pal["accent"][1], pal["accent"][2], int(225 * st_t))
            if active_node
            else (pal["secondary"][0], pal["secondary"][1], pal["secondary"][2], int(170 * st_t)),
            width=2,
        )
        f_st = fit_styled_font(
            draw, step_txt, (card_x2 - card_x1) - 36, int(base * 0.048), role="sans_bold", min_size=18
        )
        sb = draw.textbbox((0, 0), step_txt, font=f_st)
        draw.text(
            (c_box[0] + 20, cy - (sb[3] - sb[1]) // 2 - sb[1]),
            step_txt,
            font=f_st,
            fill=(pal["light"][0], pal["light"][1], pal["light"][2], int(255 * st_t)),
        )

    _morph_tl = p.get("_morph") if isinstance(p.get("_morph"), dict) else {}
    if _morph_tl.get("vector_id"):
        from app.core.skill_morph_engine import paste_animated_vault_vector

        v_sz = max(120, int(base * 0.22))
        paste_animated_vault_vector(
            overlay,
            str(_morph_tl["vector_id"]),
            w - int(w * 0.16),
            int(h * 0.14),
            v_sz,
            progress,
            frame_idx,
            motion=str(_morph_tl.get("vector_motion") or "float_bob"),
            finish=str(_morph_tl.get("surface_finish") or "sticker_diecut"),
            primary_hex=f"#{pal['accent'][0]:02x}{pal['accent'][1]:02x}{pal['accent'][2]:02x}",
            secondary_hex=f"#{pal['secondary'][0]:02x}{pal['secondary'][1]:02x}{pal['secondary'][2]:02x}",
            accent_hex=f"#{pal['primary'][0]:02x}{pal['primary'][1]:02x}{pal['primary'][2]:02x}",
        )

    ae_bgr = alpha_composite_bgr_over_rgba(ae_bgr, overlay)
    return _blend_ae_transition(frame_bgr, ae_bgr, progress)


# ---------------------------------------------------------------------------
# 4. AE EDITORIAL QUOTE / COMPARISON CARD (`ae_editorial_quote_card`)
# ---------------------------------------------------------------------------
def render_ae_editorial_quote_card(
    frame_bgr: np.ndarray,
    progress: float,
    frame_idx: int,
    event: Any,
    ctx: EffectRenderContext,
) -> np.ndarray:
    """Full-screen After Effects editorial frame with bold center statement or contrast pills & corner ticks."""
    h, w = frame_bgr.shape[:2]
    is_portrait = h > w
    base = min(w, h)
    p = event.parameters or {}
    pal = _resolve_ae_palette(frame_bgr, event, ctx)

    kicker = sanitize_onscreen_text(str(p.get("kicker") or p.get("badge") or "BIG TAKEAWAY"), max_words=3).upper()
    quote = sanitize_onscreen_text(
        str(p.get("headline") or p.get("quote") or p.get("text") or p.get("title") or "FOCUS CREATES RESULTS"),
        max_words=9,
    )
    left_tag = sanitize_onscreen_text(str(p.get("left_label") or ""), max_words=2).upper()
    right_tag = sanitize_onscreen_text(str(p.get("right_label") or ""), max_words=2).upper()

    ae_bgr = _make_ae_backdrop_bgr(w, h, pal, progress, variant="dots")
    overlay = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay, "RGBA")

    enter = _ease_out_quart(min(1.0, progress / 0.18))
    pad = int(w * (0.075 if is_portrait else 0.10))
    card_top = int(h * (0.17 if is_portrait else 0.14))
    card_bot = int(h * (0.61 if is_portrait else 0.74))
    card_box = (pad, card_top, w - pad, card_bot)
    rad = max(22, int(base * 0.04))

    # Morphed Editorial Card Silhouette (cloud_bubble, notched_ticket, taped_polaroid, hud_chamfer, comic_burst, etc.)
    morph = p.get("_morph") if isinstance(p.get("_morph"), dict) else {}
    m_frame_style = str(morph.get("frame_style") or "rounded_glass")
    m_line_style = str(morph.get("line_style") or "solid_sleek")
    m_vec_id = str(morph.get("vector_id") or "")
    m_motion = str(morph.get("vector_motion") or "float_bob")
    m_finish = str(morph.get("surface_finish") or "sticker_diecut")
    p_hex = f"#{pal['primary'][0]:02x}{pal['primary'][1]:02x}{pal['primary'][2]:02x}"
    s_hex = f"#{pal['secondary'][0]:02x}{pal['secondary'][1]:02x}{pal['secondary'][2]:02x}"
    a_hex = f"#{pal['accent'][0]:02x}{pal['accent'][1]:02x}{pal['accent'][2]:02x}"

    if m_frame_style != "rounded_glass":
        from app.core.skill_morph_engine import draw_morphed_frame

        draw_morphed_frame(
            overlay,
            card_box,
            frame_style=m_frame_style,
            fill_rgba=pal["light"],
            border_rgba=pal["accent"],
            accent_rgba=pal["secondary"],
            frame_idx=frame_idx,
        )
    else:
        draw.rounded_rectangle(
            (card_box[0] + 6, card_box[1] + 10, card_box[2] + 6, card_box[3] + 10), radius=rad, fill=(0, 0, 0, 130)
        )
        draw.rounded_rectangle(card_box, radius=rad, fill=pal["light"], outline=pal["accent"], width=4)

    # Top morphed accent divider inside poster card
    stripe_w = int((card_box[2] - card_box[0] - 48) * enter)
    if m_line_style != "solid_sleek":
        from app.core.skill_morph_engine import draw_morphed_divider

        draw_morphed_divider(
            overlay,
            card_box[0] + 28,
            card_box[1] + 26,
            card_box[0] + 28 + max(24, stripe_w),
            card_box[1] + 26,
            line_style=m_line_style,
            color_rgba=pal["accent"],
            primary_hex=p_hex,
            secondary_hex=s_hex,
            accent_hex=a_hex,
            vector_id=m_vec_id or None,
            frame_idx=frame_idx,
            progress=progress,
            width=4,
        )
    else:
        draw.rounded_rectangle(
            (card_box[0] + 24, card_box[1] + 22, card_box[0] + 24 + max(16, stripe_w), card_box[1] + 30),
            radius=4,
            fill=pal["accent"],
        )

    inner_w = (card_box[2] - card_box[0]) - 64
    cx = w // 2

    # Kicker pill
    f_k = fit_styled_font(draw, kicker, inner_w, int(base * 0.036), role="sans_bold", min_size=17)
    kb = draw.textbbox((0, 0), kicker, font=f_k)
    kw_k, kh_k = kb[2] - kb[0], kb[3] - kb[1]
    draw.rounded_rectangle(
        (cx - kw_k // 2 - 18, card_box[1] + 44, cx + kw_k // 2 + 18, card_box[1] + 44 + kh_k + 16),
        radius=max(10, (kh_k + 16) // 2),
        fill=(pal["accent"][0], pal["accent"][1], pal["accent"][2], 32),
    )
    draw.text((cx - kw_k // 2 - kb[0], card_box[1] + 52 - kb[1]), kicker, font=f_k, fill=pal["primary"])

    # Main editorial typography (generous editorial scale so card feels balanced & punchy!)
    f_q = fit_styled_font(
        draw,
        quote if len(quote) <= 15 else quote[:15],
        inner_w,
        int(base * (0.098 if is_portrait else 0.082)),
        role="serif_bold",
        min_size=32,
    )
    q_lines = _wrap_lines(draw, quote, f_q, inner_w, max_lines=3)
    block_h = sum(
        (draw.textbbox((0, 0), ln, font=f_q)[3] - draw.textbbox((0, 0), ln, font=f_q)[1]) + 14 for ln in q_lines
    )
    qy = card_box[1] + (card_bot - card_top - block_h) // 2 + int((1.0 - enter) * 20)
    for idx, ln in enumerate(q_lines):
        qb = draw.textbbox((0, 0), ln, font=f_q)
        col = pal["accent"] if idx == len(q_lines) - 1 and len(q_lines) > 1 else pal["dark"]
        draw.text((cx - (qb[2] - qb[0]) // 2 - qb[0], qy - qb[1]), ln, font=f_q, fill=col)
        qy += (qb[3] - qb[1]) + 14

    # Optional bottom paired badge pills (great when auto-converting 2-badge behind-head skills!)
    if left_tag and right_tag:
        pill_y = card_bot - int(base * 0.105)
        pill_h = max(40, int(base * 0.068))
        pill_w = (inner_w - 18) // 2
        bx1 = card_box[0] + 32
        bx2 = bx1 + pill_w + 18
        draw.rounded_rectangle((bx1, pill_y, bx1 + pill_w, pill_y + pill_h), radius=pill_h // 2, fill=pal["primary"])
        draw.rounded_rectangle((bx2, pill_y, bx2 + pill_w, pill_y + pill_h), radius=pill_h // 2, fill=pal["accent"])
        f_p = fit_styled_font(
            draw, max(left_tag, right_tag, key=len), pill_w - 20, int(base * 0.034), role="sans_bold", min_size=14
        )
        for bx, txt, bg_c in ((bx1, left_tag, pal["primary"]), (bx2, right_tag, pal["accent"])):
            bb = draw.textbbox((0, 0), txt, font=f_p)
            ink = _ink_on_rgba(bg_c, pal["dark"], pal["light"])
            draw.text(
                (bx + (pill_w - (bb[2] - bb[0])) // 2 - bb[0], pill_y + (pill_h - (bb[3] - bb[1])) // 2 - bb[1]),
                txt,
                font=f_p,
                fill=ink,
            )

    if m_vec_id:
        from app.core.skill_morph_engine import paste_animated_vault_vector

        v_sz = max(136, int(base * 0.245))
        paste_animated_vault_vector(
            overlay,
            m_vec_id,
            card_box[2] - v_sz * 0.22,
            card_box[1] + v_sz * 0.04,
            v_sz,
            progress,
            frame_idx,
            motion=m_motion,
            finish=m_finish,
            primary_hex=a_hex,
            secondary_hex=s_hex,
            accent_hex=p_hex,
        )

    ae_bgr = alpha_composite_bgr_over_rgba(ae_bgr, overlay)
    return _blend_ae_transition(frame_bgr, ae_bgr, progress)


# ---------------------------------------------------------------------------
# 5. AE SIGNAL / PROCESS FLOW DIAGRAM (`ae_signal_flow_diagram`)
#    Visualizes invisible tech/system chains (e.g. MIC -> AI -> CAR -> AC ON)
#    either as a non-blocking `hud_overlay` over live demos OR `fullscreen` AE!
# ---------------------------------------------------------------------------
_FLOW_ICON_ALIASES: dict[str, str] = {
    "mic": "mic",
    "microphone": "mic",
    "voice": "mic",
    "audio": "mic",
    "speak": "mic",
    "ai": "ai",
    "cpu": "ai",
    "chip": "ai",
    "brain": "ai",
    "neural": "ai",
    "processor": "ai",
    "engine": "ai",
    "ac": "ac",
    "climate": "ac",
    "fan": "ac",
    "cool": "ac",
    "cooling": "ac",
    "snowflake": "ac",
    "temp": "ac",
    "temperature": "ac",
    "window": "window",
    "windows": "window",
    "glass": "window",
    "door": "window",
    "sunroof": "window",
    "radar": "radar",
    "adas": "radar",
    "sensor": "radar",
    "sensors": "radar",
    "shield": "radar",
    "safety": "radar",
    "screen": "screen",
    "display": "screen",
    "touch": "screen",
    "touchscreen": "screen",
    "dashboard": "screen",
    "car": "car",
    "vehicle": "car",
    "ev": "car",
    "auto": "car",
    "check": "check",
    "checkmark": "check",
    "done": "check",
    "ok": "check",
    "tick": "check",
    "success": "check",
    "bolt": "bolt",
    "power": "bolt",
}


def _normalize_flow_icon(raw_icon: str | None, label: str) -> str:
    key = re.sub(r"[^a-z0-9]+", "", str(raw_icon or "").strip().lower())
    if key in _FLOW_ICON_ALIASES:
        return _FLOW_ICON_ALIASES[key]
    return _infer_flow_icon(label)


def _infer_flow_icon(label: str) -> str:
    low = (label or "").lower()
    if any(k in low for k in ("turned on", "done", "active", "ready", "confirm", "success", "complete")):
        return "check"
    if any(k in low for k in ("mic", "voice", "speak", "audio", "command", "hey", "call")):
        return "mic"
    if any(k in low for k in ("ai", "brain", "smart", "process", "understand", "neural", "assist", "chip")):
        return "ai"
    if any(k in low for k in ("ac", "cool", "climate", "air", "temp", "fan")):
        return "ac"
    if any(k in low for k in ("window", "glass", "door", "open", "sunroof")):
        return "window"
    if any(k in low for k in ("adas", "radar", "sensor", "safety", "lane", "shield", "protect")):
        return "radar"
    if any(k in low for k in ("screen", "touch", "display", "dashboard", "nav", "map", "hub")):
        return "screen"
    if any(k in low for k in ("car", "drive", "vehicle", "vinfast", "ev", "auto")):
        return "car"
    return "bolt"


def _draw_flow_vector_icon(
    draw: ImageDraw.ImageDraw,
    cx: int,
    cy: int,
    r: int,
    icon_kind: str,
    ink: tuple[int, int, int, int],
    *,
    phase: float = 0.0,
) -> None:
    """Draw crisp minimalist After Effects vector icons inside a circular signal node."""
    lw = max(2, r // 8)
    s = max(6, int(r * 0.56))
    if icon_kind == "mic":
        # Capsule mic + stand arc + animated soundwave arcs
        mw, mh = max(4, int(s * 0.42)), max(6, int(s * 0.72))
        draw.rounded_rectangle((cx - mw, cy - mh, cx + mw, cy + int(mh * 0.35)), radius=mw, outline=ink, width=lw)
        draw.arc(
            (cx - int(s * 0.72), cy - int(s * 0.25), cx + int(s * 0.72), cy + int(s * 0.75)), 0, 180, fill=ink, width=lw
        )
        draw.line((cx, cy + int(s * 0.75), cx, cy + s), fill=ink, width=lw)
        draw.line((cx - int(s * 0.45), cy + s, cx + int(s * 0.45), cy + s), fill=ink, width=lw)
        # Live sound wave blip
        wave_a = int(ink[3] * (0.45 + 0.55 * abs(math.sin(phase * math.pi * 3.0))))
        w_col = (ink[0], ink[1], ink[2], wave_a)
        draw.arc(
            (cx + mw + 3, cy - int(s * 0.55), cx + mw + int(s * 0.55), cy + int(s * 0.25)),
            -55,
            55,
            fill=w_col,
            width=max(1, lw - 1),
        )
    elif icon_kind == "ai":
        # Neural processor chip with 4 glowing pins + center diamond
        cs = int(s * 0.58)
        draw.rounded_rectangle((cx - cs, cy - cs, cx + cs, cy + cs), radius=max(3, cs // 3), outline=ink, width=lw)
        pin_len = max(4, int(s * 0.32))
        for off in (-cs // 2, cs // 2):
            draw.line((cx + off, cy - cs - pin_len, cx + off, cy - cs), fill=ink, width=lw)
            draw.line((cx + off, cy + cs, cx + off, cy + cs + pin_len), fill=ink, width=lw)
            draw.line((cx - cs - pin_len, cy + off, cx - cs, cy + off), fill=ink, width=lw)
            draw.line((cx + cs, cy + off, cx + cs + pin_len, cy + off), fill=ink, width=lw)
        ds = max(3, int(cs * 0.48))
        draw.polygon([(cx, cy - ds), (cx + ds, cy), (cx, cy + ds), (cx - ds, cy)], fill=ink)
    elif icon_kind == "ac":
        # Crisp 6-spoke snowflake / cooling fan icon
        ang0 = phase * math.pi * 1.4
        for k in range(6):
            ang = ang0 + k * (math.pi / 3.0)
            x2 = cx + int(math.cos(ang) * s)
            y2 = cy + int(math.sin(ang) * s)
            draw.line((cx, cy, x2, y2), fill=ink, width=lw)
            # Tiny branch tick
            bx = cx + int(math.cos(ang) * s * 0.65)
            by = cy + int(math.sin(ang) * s * 0.65)
            draw.ellipse((bx - 2, by - 2, bx + 2, by + 2), fill=ink)
        draw.ellipse((cx - max(3, lw), cy - max(3, lw), cx + max(3, lw), cy + max(3, lw)), fill=ink)
    elif icon_kind == "window":
        # Car window trapezoid + animated open down/up arrows
        pts = [
            (cx - int(s * 0.85), cy + int(s * 0.55)),
            (cx - int(s * 0.45), cy - int(s * 0.55)),
            (cx + int(s * 0.85), cy - int(s * 0.55)),
            (cx + int(s * 0.85), cy + int(s * 0.55)),
        ]
        draw.polygon(pts, outline=ink, width=lw)
        draw.line((cx, cy - int(s * 0.25), cx, cy + int(s * 0.30)), fill=ink, width=lw)
        draw.line((cx - 5, cy + int(s * 0.12), cx, cy + int(s * 0.32)), fill=ink, width=lw)
        draw.line((cx + 5, cy + int(s * 0.12), cx, cy + int(s * 0.32)), fill=ink, width=lw)
    elif icon_kind == "radar":
        # Shield / Radar sensor waves
        draw.arc((cx - s, cy - s, cx + s, cy + s), -145, -35, fill=ink, width=lw)
        s2 = int(s * 0.62)
        draw.arc((cx - s2, cy - s2, cx + s2, cy + s2), -145, -35, fill=ink, width=lw)
        draw.rounded_rectangle(
            (cx - int(s * 0.55), cy + int(s * 0.05), cx + int(s * 0.55), cy + int(s * 0.65)),
            radius=max(3, lw * 2),
            outline=ink,
            width=lw,
        )
    elif icon_kind == "screen":
        draw.rounded_rectangle(
            (cx - s, cy - int(s * 0.68), cx + s, cy + int(s * 0.68)), radius=max(4, lw * 2), outline=ink, width=lw
        )
        draw.line((cx - int(s * 0.45), cy + int(s * 0.92), cx + int(s * 0.45), cy + int(s * 0.92)), fill=ink, width=lw)
        draw.ellipse((cx - 3, cy - 3, cx + 3, cy + 3), fill=ink)
    elif icon_kind == "car":
        draw.rounded_rectangle(
            (cx - s, cy - int(s * 0.15), cx + s, cy + int(s * 0.45)), radius=max(4, lw * 2), outline=ink, width=lw
        )
        draw.polygon(
            [
                (cx - int(s * 0.68), cy - int(s * 0.15)),
                (cx - int(s * 0.38), cy - int(s * 0.62)),
                (cx + int(s * 0.42), cy - int(s * 0.62)),
                (cx + int(s * 0.72), cy - int(s * 0.15)),
            ],
            outline=ink,
            width=lw,
        )
        wr = max(3, int(s * 0.22))
        draw.ellipse(
            (cx - int(s * 0.62) - wr, cy + int(s * 0.30), cx - int(s * 0.62) + wr, cy + int(s * 0.30) + wr * 2),
            fill=ink,
        )
        draw.ellipse(
            (cx + int(s * 0.62) - wr, cy + int(s * 0.30), cx + int(s * 0.62) + wr, cy + int(s * 0.30) + wr * 2),
            fill=ink,
        )
    elif icon_kind == "check":
        draw.line(
            (cx - int(s * 0.65), cy + int(s * 0.05), cx - int(s * 0.12), cy + int(s * 0.58)), fill=ink, width=lw + 1
        )
        draw.line(
            (cx - int(s * 0.12), cy + int(s * 0.58), cx + int(s * 0.72), cy - int(s * 0.52)), fill=ink, width=lw + 1
        )
    else:
        # Energy bolt
        pts = [
            (cx + int(s * 0.15), cy - s),
            (cx - int(s * 0.55), cy + int(s * 0.10)),
            (cx + int(s * 0.05), cy + int(s * 0.10)),
            (cx - int(s * 0.18), cy + s),
            (cx + int(s * 0.58), cy - int(s * 0.12)),
            (cx - int(s * 0.02), cy - int(s * 0.12)),
        ]
        draw.polygon(pts, fill=ink)


def render_ae_signal_flow_diagram(
    frame_bgr: np.ndarray,
    progress: float,
    frame_idx: int,
    event: Any,
    ctx: EffectRenderContext,
) -> np.ndarray:
    """After Effects animated signal/process flow (`MIC -> AI -> SYSTEM -> ACTION`) in HUD or Fullscreen mode."""
    h, w = frame_bgr.shape[:2]
    is_portrait = h > w
    base = min(w, h)
    p = event.parameters or {}
    pal = _resolve_ae_palette(frame_bgr, event, ctx)

    headline = sanitize_onscreen_text(str(p.get("headline") or p.get("title") or "HOW IT WORKS"), max_words=5).upper()
    layout_mode = str(p.get("layout") or "hud_overlay").strip().lower()
    raw_nodes = (
        p.get("nodes")
        or p.get("steps")
        or p.get("items")
        or [
            "VOICE MIC",
            "AI ENGINE",
            "CAR SYSTEM",
            "ACTION ON",
        ]
    )
    if isinstance(raw_nodes, str):
        raw_nodes = [x.strip() for x in re.split(r"[|>\-,]+", raw_nodes) if x.strip()]
    from app.core.render_primitives import clip_text_words

    nodes = [
        clip_text_words(sanitize_onscreen_text(str(x), max_words=3).upper(), 18)
        for x in raw_nodes
        if str(x).strip()
    ][:4]
    if len(nodes) < 2:
        nodes = ["VOICE INPUT", "AI PROCESS", "SMART ACTION"]
    raw_icons = p.get("icons") if isinstance(p.get("icons"), list) else []
    icons = [_normalize_flow_icon(raw_icons[i] if i < len(raw_icons) else None, lbl) for i, lbl in enumerate(nodes)]

    n_nodes = len(nodes)
    enter = _ease_out_quart(min(1.0, progress / 0.18))
    exit_a = 1.0 if progress < 0.88 else max(0.0, (1.0 - progress) / 0.12)
    alpha_scale = min(1.0, enter) * exit_a
    if alpha_scale <= 0.02:
        return frame_bgr

    # Sequential signal progress: activates node 0 -> pulse 0..1 -> node 1 -> ... -> final node!
    flow_pos = min(float(n_nodes - 1), max(0.0, (progress - 0.08) / 0.74 * float(n_nodes - 1)))

    if layout_mode == "fullscreen":
        ae_bgr = _make_ae_backdrop_bgr(w, h, pal, progress, variant="grid")
        overlay = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        draw = ImageDraw.Draw(overlay, "RGBA")

        pad_x = int(w * (0.07 if is_portrait else 0.08))
        top_y = int(h * (0.10 if is_portrait else 0.10))
        # Status chip + bold headline (never duplicate chip text if headline already says LIVE SYSTEM FLOW!)
        badge_txt = "STEP-BY-STEP FLOW" if headline.upper() == "LIVE SYSTEM FLOW" else "LIVE SYSTEM FLOW"
        f_b = fit_styled_font(draw, badge_txt, w - pad_x * 2, int(base * 0.030), role="sans_bold", min_size=14)
        bb_b = draw.textbbox((0, 0), badge_txt, font=f_b)
        bw = (bb_b[2] - bb_b[0]) + 34
        bh = (bb_b[3] - bb_b[1]) + 16
        draw.rounded_rectangle((pad_x, top_y, pad_x + bw, top_y + bh), radius=bh // 2, fill=pal["accent"])
        draw.text((pad_x + 17 - bb_b[0], top_y + 8 - bb_b[1]), badge_txt, font=f_b, fill=pal["ink_on_accent"])

        f_hl = fit_styled_font(draw, headline, w - pad_x * 2, int(base * 0.070), role="sans_heavy", min_size=24)
        hb = draw.textbbox((0, 0), headline, font=f_hl)
        draw.text((pad_x - hb[0], top_y + bh + 16 - hb[1]), headline, font=f_hl, fill=pal["light"])

        # Vertical sleek AE flow cards in portrait, horizontal in landscape
        if is_portrait:
            y_start = int(h * 0.25)
            y_end = int(h * 0.64)
            step_gap = (y_end - y_start) // max(1, n_nodes - 1) if n_nodes > 1 else 0
            node_r = max(28, int(base * 0.056))
            rail_x = pad_x + node_r + 10

            # Background rail + glowing active signal rail + moving pulse orb
            draw.line(
                (rail_x, y_start, rail_x, y_end),
                fill=(pal["secondary"][0], pal["secondary"][1], pal["secondary"][2], 140),
                width=5,
            )
            active_y = int(y_start + (y_end - y_start) * (flow_pos / max(1.0, float(n_nodes - 1))))
            draw.line((rail_x, y_start, rail_x, active_y), fill=pal["accent"], width=7)
            # Travelling neon pulse packet
            pulse_r = max(8, int(base * 0.018))
            draw.ellipse(
                (rail_x - pulse_r * 2, active_y - pulse_r * 2, rail_x + pulse_r * 2, active_y + pulse_r * 2),
                fill=(pal["highlight"][0], pal["highlight"][1], pal["highlight"][2], 110),
            )
            draw.ellipse(
                (rail_x - pulse_r, active_y - pulse_r, rail_x + pulse_r, active_y + pulse_r), fill=pal["highlight"]
            )

            for idx, (lbl, ic) in enumerate(zip(nodes, icons, strict=False)):
                cy = y_start + idx * step_gap
                reached = flow_pos >= float(idx) - 0.12
                is_cur = abs(flow_pos - float(idx)) < 0.45
                if is_cur:
                    rr = node_r + int(10 + 6 * math.sin(progress * math.pi * 6.0))
                    draw.ellipse(
                        (rail_x - rr, cy - rr, rail_x + rr, cy + rr),
                        outline=(pal["highlight"][0], pal["highlight"][1], pal["highlight"][2], 150),
                        width=3,
                    )
                fill_c = pal["accent"] if reached else pal["primary"]
                draw.ellipse(
                    (rail_x - node_r, cy - node_r, rail_x + node_r, cy + node_r),
                    fill=fill_c,
                    outline=pal["highlight"] if reached else pal["secondary"],
                    width=3,
                )
                ic_ink = pal["ink_on_accent"] if reached else pal["light"]
                _draw_flow_vector_icon(draw, rail_x, cy, node_r, ic, ic_ink, phase=progress)

                # Step card on right
                cx1 = rail_x + node_r + 22
                cx2 = w - pad_x
                ch = max(56, int(node_r * 1.65))
                draw.rounded_rectangle(
                    (cx1, cy - ch // 2, cx2, cy + ch // 2),
                    radius=16,
                    fill=(pal["dark"][0], pal["dark"][1], pal["dark"][2], 235),
                    outline=pal["accent"] if reached else pal["secondary"],
                    width=3 if is_cur else 2,
                )
                f_lbl = fit_styled_font(draw, lbl, (cx2 - cx1) - 36, int(base * 0.046), role="sans_bold", min_size=18)
                lb = draw.textbbox((0, 0), lbl, font=f_lbl)
                draw.text(
                    (cx1 + 18 - lb[0], cy - (lb[3] - lb[1]) // 2 - lb[1]),
                    lbl,
                    font=f_lbl,
                    fill=pal["light"] if reached else (200, 210, 225, 210),
                )
        else:
            # Horizontal After Effects node diagram on 16:9
            x_start = int(w * 0.14)
            x_end = int(w * 0.86)
            step_gap = (x_end - x_start) // max(1, n_nodes - 1) if n_nodes > 1 else 0
            cy = int(h * 0.50)
            node_r = max(36, int(base * 0.072))
            draw.line(
                (x_start, cy, x_end, cy),
                fill=(pal["secondary"][0], pal["secondary"][1], pal["secondary"][2], 140),
                width=6,
            )
            active_x = int(x_start + (x_end - x_start) * (flow_pos / max(1.0, float(n_nodes - 1))))
            draw.line((x_start, cy, active_x, cy), fill=pal["accent"], width=8)
            for idx, (lbl, ic) in enumerate(zip(nodes, icons, strict=False)):
                cx = x_start + idx * step_gap
                reached = flow_pos >= float(idx) - 0.12
                fill_c = pal["accent"] if reached else pal["primary"]
                draw.ellipse(
                    (cx - node_r, cy - node_r, cx + node_r, cy + node_r),
                    fill=fill_c,
                    outline=pal["highlight"] if reached else pal["secondary"],
                    width=3,
                )
                _draw_flow_vector_icon(
                    draw, cx, cy, node_r, ic, pal["ink_on_accent"] if reached else pal["light"], phase=progress
                )
                f_lbl = fit_styled_font(
                    draw, lbl, max(120, step_gap - 20), int(base * 0.038), role="sans_bold", min_size=16
                )
                lb = draw.textbbox((0, 0), lbl, font=f_lbl)
                draw.text(
                    (cx - (lb[2] - lb[0]) // 2 - lb[0], cy + node_r + 18 - lb[1]), lbl, font=f_lbl, fill=pal["light"]
                )

        ae_bgr = alpha_composite_bgr_over_rgba(ae_bgr, overlay)
        return _blend_ae_transition(frame_bgr, ae_bgr, progress)

    # DEFAULT: `hud_overlay` — frosted-glass AE Flow HUD in upper zone so live product demos stay visible!
    overlay = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay, "RGBA")

    pad_x = int(w * (0.045 if is_portrait else 0.06))
    hud_top = int(h * (0.055 if is_portrait else 0.06)) - int((1.0 - enter) * 26)
    hud_h = int(h * (0.21 if is_portrait else 0.25))
    hud_box = (pad_x, hud_top, w - pad_x, hud_top + hud_h)
    rad = max(18, int(base * 0.032))

    bg_a = int(218 * alpha_scale)
    bd_a = int(235 * alpha_scale)
    draw.rounded_rectangle(
        (hud_box[0] + 4, hud_box[1] + 8, hud_box[2] + 4, hud_box[3] + 8),
        radius=rad,
        fill=(0, 0, 0, int(115 * alpha_scale)),
    )
    draw.rounded_rectangle(
        hud_box,
        radius=rad,
        fill=(pal["dark"][0], pal["dark"][1], pal["dark"][2], bg_a),
        outline=(pal["accent"][0], pal["accent"][1], pal["accent"][2], bd_a),
        width=2,
    )

    # Top bar inside HUD: pulsing dot + headline
    dot_r = max(5, int(base * 0.009))
    dot_x = hud_box[0] + 22
    dot_y = hud_box[1] + 22
    dot_pulse = int(255 * alpha_scale * (0.55 + 0.45 * abs(math.sin(progress * math.pi * 6.0))))
    draw.ellipse(
        (dot_x - dot_r, dot_y - dot_r, dot_x + dot_r, dot_y + dot_r),
        fill=(pal["highlight"][0], pal["highlight"][1], pal["highlight"][2], dot_pulse),
    )

    f_hdr = fit_styled_font(
        draw, headline, (hud_box[2] - hud_box[0]) - 64, int(base * 0.034), role="sans_heavy", min_size=15
    )
    hb = draw.textbbox((0, 0), headline, font=f_hdr)
    draw.text(
        (dot_x + dot_r + 12 - hb[0], dot_y - (hb[3] - hb[1]) // 2 - hb[1]),
        headline,
        font=f_hdr,
        fill=(pal["light"][0], pal["light"][1], pal["light"][2], int(255 * alpha_scale)),
    )

    # Horizontal animated node chain inside HUD
    inner_l = hud_box[0] + int((hud_box[2] - hud_box[0]) * 0.13)
    inner_r = hud_box[2] - int((hud_box[2] - hud_box[0]) * 0.13)
    node_cy = hud_box[1] + int(hud_h * 0.54)
    node_r = max(22, min(int(hud_h * 0.22), int(base * 0.048)))
    step_x = (inner_r - inner_l) / float(max(1, n_nodes - 1))

    # Rail + live glowing progress + travelling signal orb
    draw.line(
        (inner_l, node_cy, inner_r, node_cy),
        fill=(pal["secondary"][0], pal["secondary"][1], pal["secondary"][2], int(150 * alpha_scale)),
        width=4,
    )
    active_x = int(inner_l + (inner_r - inner_l) * (flow_pos / max(1.0, float(n_nodes - 1))))
    draw.line(
        (inner_l, node_cy, active_x, node_cy),
        fill=(pal["accent"][0], pal["accent"][1], pal["accent"][2], int(255 * alpha_scale)),
        width=6,
    )
    orb_r = max(6, int(base * 0.013))
    draw.ellipse(
        (active_x - orb_r * 2, node_cy - orb_r * 2, active_x + orb_r * 2, node_cy + orb_r * 2),
        fill=(pal["highlight"][0], pal["highlight"][1], pal["highlight"][2], int(125 * alpha_scale)),
    )
    draw.ellipse(
        (active_x - orb_r, node_cy - orb_r, active_x + orb_r, node_cy + orb_r),
        fill=(pal["highlight"][0], pal["highlight"][1], pal["highlight"][2], int(255 * alpha_scale)),
    )

    max_lbl_w = max(72, int(step_x * 0.92))
    for idx, (lbl, ic) in enumerate(zip(nodes, icons, strict=False)):
        cx = int(inner_l + idx * step_x)
        reached = flow_pos >= float(idx) - 0.12
        is_cur = abs(flow_pos - float(idx)) < 0.45
        if is_cur:
            ring_r = node_r + int(7 + 4 * math.sin(progress * math.pi * 6.0))
            draw.ellipse(
                (cx - ring_r, node_cy - ring_r, cx + ring_r, node_cy + ring_r),
                outline=(pal["highlight"][0], pal["highlight"][1], pal["highlight"][2], int(175 * alpha_scale)),
                width=2,
            )
        nc = pal["accent"] if reached else pal["primary"]
        oc = pal["highlight"] if reached else pal["secondary"]
        draw.ellipse(
            (cx - node_r, node_cy - node_r, cx + node_r, node_cy + node_r),
            fill=(nc[0], nc[1], nc[2], int(245 * alpha_scale)),
            outline=(oc[0], oc[1], oc[2], int(245 * alpha_scale)),
            width=3 if is_cur else 2,
        )
        raw_ink = pal["ink_on_accent"] if reached else pal["light"]
        ic_ink = (raw_ink[0], raw_ink[1], raw_ink[2], int(255 * alpha_scale))
        _draw_flow_vector_icon(draw, cx, node_cy, node_r, ic, ic_ink, phase=progress)

        # Crisp short label right below each node
        f_nl = fit_styled_font(draw, lbl, max_lbl_w, int(base * 0.025), role="sans_bold", min_size=12)
        lb = draw.textbbox((0, 0), lbl, font=f_nl)
        l_col = (
            (pal["highlight"][0], pal["highlight"][1], pal["highlight"][2], int(255 * alpha_scale))
            if is_cur
            else (pal["light"][0], pal["light"][1], pal["light"][2], int((245 if reached else 175) * alpha_scale))
        )
        draw.text((cx - (lb[2] - lb[0]) // 2 - lb[0], node_cy + node_r + 10 - lb[1]), lbl, font=f_nl, fill=l_col)

    return alpha_composite_bgr_over_rgba(frame_bgr, overlay)
