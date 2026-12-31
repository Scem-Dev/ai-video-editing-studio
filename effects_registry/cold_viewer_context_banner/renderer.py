"""Cold-Viewer Story Context Header (`cold_viewer_context_banner`) headless Pillow fallback renderer.

Renders a crisp documentary-style opening header (0.0s-5.2s) pinned in the face-safe upper zone
so first-time viewers understand WHO, WHERE, WHAT, and WHY within 1 second with zero added runtime.
"""

from __future__ import annotations

from typing import Any

from PIL import Image, ImageDraw

from app.core.adaptive_style_engine import compute_face_safe_layout
from app.core.color_palettes import get_active_studio_palette
from app.core.render_primitives import (
    EffectRenderContext,
    clip_text_words,
    ease_out_back,
    fit_styled_font,
    hex_to_rgba,
)


def _wrap_two_lines(
    draw: ImageDraw.ImageDraw,
    text: str,
    font: Any,
    max_width: int,
) -> list[str]:
    """Split text cleanly into 1 or 2 balanced lines that fit strictly within `max_width`."""
    words = [w for w in text.split() if w]
    if not words:
        return []
    full = " ".join(words)
    bb = draw.textbbox((0, 0), full, font=font)
    if (bb[2] - bb[0]) <= max_width or len(words) == 1:
        return [full]

    best_split = max(1, len(words) // 2)
    best_max_w = 10**9
    for idx in range(1, len(words)):
        l1 = " ".join(words[:idx])
        l2 = " ".join(words[idx:])
        w1 = draw.textbbox((0, 0), l1, font=font)[2]
        w2 = draw.textbbox((0, 0), l2, font=font)[2]
        cur = max(w1, w2)
        if cur < best_max_w:
            best_max_w = cur
            best_split = idx
    return [" ".join(words[:best_split]), " ".join(words[best_split:])]


def draw_overlay_rgba(
    canvas: Image.Image,
    progress: float,
    _frame_idx: int,
    event: Any,
    context: EffectRenderContext,
) -> None:
    params = event.parameters or {}
    location_tag = clip_text_words(str(params.get("location_tag") or "").strip().upper(), 40)
    question = clip_text_words(str(params.get("question") or "").strip(), 84)
    headline = clip_text_words(str(params.get("headline") or params.get("title") or "").strip(), 78)
    series_label = clip_text_words(str(params.get("series_label") or "").strip().upper(), 24)

    # Prefer Setup Question when explicitly supplied, otherwise bold context headline
    main_copy = question or headline
    if not main_copy and not location_tag:
        return

    dur = max(0.5, float(event.end_sec - event.start_sec))
    t_rel = progress * dur
    enter = ease_out_back(min(1.0, t_rel / 0.28))
    exit_p = min(1.0, max(0.0, (dur - t_rel) / 0.30)) if dur > 0.8 else 1.0
    alpha = max(0.0, min(1.0, min(enter, exit_p)))
    if alpha <= 0.02:
        return

    w, h = context.width, context.height
    is_portrait = h > w
    base_dim = min(w, h)
    draw = ImageDraw.Draw(canvas, "RGBA")

    pal = get_active_studio_palette()
    accent_hex = str(params.get("accent_color") or (pal.accent_hex if pal else "#f59e0b"))
    accent_rgba = hex_to_rgba(accent_hex, int(255 * alpha))
    accent_luma = 0.299 * accent_rgba[0] + 0.587 * accent_rgba[1] + 0.114 * accent_rgba[2]
    badge_ink = (15, 23, 42, int(255 * alpha)) if accent_luma > 145 else (255, 255, 255, int(255 * alpha))

    bg_rgba = (12, 16, 26, int(224 * alpha))
    border_rgba = (255, 255, 255, int(52 * alpha))
    text_rgba = (248, 250, 252, int(255 * alpha))

    card_w = int(w * (0.88 if is_portrait else 0.56))
    pad_x = max(16, int(card_w * 0.038))
    pad_y = max(12, int(base_dim * 0.018))
    inner_w = card_w - pad_x * 2 - 8  # reserve left accent bar

    # Measure top tag row (location + optional series tag)
    tag_h = 0
    f_tag = None
    f_ser = None
    if location_tag:
        f_tag = fit_styled_font(draw, location_tag, int(inner_w * 0.68), max(14, int(base_dim * 0.026)), role="sans_bold", min_size=12)
        tb = draw.textbbox((0, 0), location_tag, font=f_tag)
        tag_h = max(tag_h, (tb[3] - tb[1]) + 10)
    if series_label:
        f_ser = fit_styled_font(draw, series_label, int(inner_w * 0.34), max(13, int(base_dim * 0.023)), role="sans_bold", min_size=11)
        sb = draw.textbbox((0, 0), series_label, font=f_ser)
        tag_h = max(tag_h, (sb[3] - sb[1]) + 10)

    # Measure wrapped 1-2 line main copy cleanly inside `inner_w`
    lines: list[str] = []
    f_main = None
    line_heights: list[int] = []
    if main_copy:
        start_px = max(20, int(base_dim * (0.041 if is_portrait else 0.034)))
        # Fit font so at most 2 lines fit cleanly without horizontal overflow
        px = start_px
        while px >= 15:
            cand_f = fit_styled_font(draw, "W" * 12, inner_w * 2, px, role="sans_bold", min_size=14)
            cand_lines = _wrap_two_lines(draw, main_copy, cand_f, inner_w)
            widest = max((draw.textbbox((0, 0), ln, font=cand_f)[2] for ln in cand_lines), default=0)
            if widest <= inner_w or px <= 16:
                f_main = cand_f
                lines = cand_lines
                break
            px = max(15, int(px * 0.88))
        for ln in lines:
            lb = draw.textbbox((0, 0), ln, font=f_main)
            line_heights.append(max(16, lb[3] - lb[1]))

    gap_tag_main = 10 if (tag_h > 0 and lines) else 0
    line_gap = 6
    text_block_h = sum(line_heights) + max(0, len(line_heights) - 1) * line_gap
    card_h = pad_y * 2 + tag_h + gap_tag_main + text_block_h

    # Face-safe upper placement (always cleanly above head/eye-line, never over subtitles!)
    tel = context.telemetry_at(float(getattr(event, "start_sec", 0.0)))
    fbox = list(tel.face_box_norm) if (tel and tel.face_box_norm) else None
    layout = compute_face_safe_layout(w, h, fbox)
    if is_portrait:
        top_min = max(28, int(h * 0.055))
        safe_y1 = max(top_min, min(int(h * 0.14), int(layout.head_top_y - card_h - 14)))
        y1 = int(safe_y1 - (1.0 - min(1.0, enter)) * 22)
    else:
        y1 = int(max(24, int(h * 0.055)) - (1.0 - min(1.0, enter)) * 18)
    x1 = (w - card_w) // 2
    x2 = x1 + card_w
    y2 = y1 + card_h

    # Elevation shadow + sleek frosted documentary card
    rad = max(12, int(base_dim * 0.020))
    draw.rounded_rectangle((x1 + 3, y1 + 6, x2 + 3, y2 + 6), radius=rad, fill=(0, 0, 0, int(130 * alpha)))
    draw.rounded_rectangle((x1, y1, x2, y2), radius=rad, fill=bg_rgba, outline=border_rgba, width=2)

    # Left vertical accent bar
    bar_w = max(5, int(base_dim * 0.008))
    draw.rounded_rectangle((x1 + 8, y1 + 10, x1 + 8 + bar_w, y2 - 10), radius=bar_w // 2, fill=accent_rgba)

    cur_x = x1 + 8 + bar_w + 12
    cur_y = y1 + pad_y

    # Top row: location pill + right-aligned series badge
    if location_tag and f_tag is not None:
        tb = draw.textbbox((0, 0), location_tag, font=f_tag)
        tw, th = tb[2] - tb[0], tb[3] - tb[1]
        pill_w = tw + 18
        pill_h = th + 8
        draw.rounded_rectangle((cur_x, cur_y, cur_x + pill_w, cur_y + pill_h), radius=pill_h // 2, fill=accent_rgba)
        draw.text((cur_x + 9 - tb[0], cur_y + 4 - tb[1]), location_tag, font=f_tag, fill=badge_ink)

    if series_label and f_ser is not None:
        sb = draw.textbbox((0, 0), series_label, font=f_ser)
        sw, sh = sb[2] - sb[0], sb[3] - sb[1]
        sp_w = sw + 16
        sp_h = sh + 8
        sx1 = x2 - pad_x - sp_w
        draw.rounded_rectangle(
            (sx1, cur_y, sx1 + sp_w, cur_y + sp_h),
            radius=sp_h // 2,
            fill=(255, 255, 255, int(28 * alpha)),
            outline=(255, 255, 255, int(65 * alpha)),
            width=1,
        )
        draw.text((sx1 + 8 - sb[0], cur_y + 4 - sb[1]), series_label, font=f_ser, fill=text_rgba)

    if tag_h > 0:
        cur_y += tag_h + gap_tag_main

    # Main 1-2 line context headline or setup question
    if f_main is not None:
        for ln, lh in zip(lines, line_heights, strict=False):
            lb = draw.textbbox((0, 0), ln, font=f_main)
            draw.text((cur_x - lb[0], cur_y - lb[1]), ln, font=f_main, fill=text_rgba)
            cur_y += lh + line_gap
