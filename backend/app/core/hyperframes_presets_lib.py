"""Trending Motion Graphic Presets inspired by HyperFrames, Animated-Diagrams, Tegaki, & SaaS Motion Kit.

Provides deterministic OpenCV/Pillow renderers for:
1. `split_showcase_list`: Editorial Serif+Starburst header + left numbered list + right live video/B-roll card.
2. `neon_repo_list_card`: Stacked bold header with Cyber-Lime highlight + staggered `01..10` monospace glass rows.
3. `animated_architecture_diagram`: Frosted node cards connected by glowing curves with traveling data-pulse orbs.
4. `tegaki_handwriting_note`: Progressive stroke-by-stroke cursive handwriting reveal + animated hand-drawn underline.
5. `product_launch_cta`: Dribbble-grade frosted CTA button + gliding cursor + spring click + shockwave ring.
"""

from __future__ import annotations

import math
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw

from app.core.caption_curator import sanitize_onscreen_text
from app.core.design_tokens import resolve_palette
from app.core.editorial_caption_renderer import _draw_starburst_8
from app.core.render_primitives import (
    EffectRenderContext,
    alpha_composite_bgr_over_rgba,
    composite_foreground_over,
    draw_frosted_glass_pill,
    draw_gradient_glow_text,
    draw_rounded_card,
    ease_in_out_cubic,
    ease_out_back,
    fit_styled_font,
)


def _resize_cover_bgr(frame_bgr: np.ndarray, tw: int, th: int) -> np.ndarray:
    sh, sw = frame_bgr.shape[:2]
    if sw == tw and sh == th:
        return frame_bgr
    scale = max(tw / float(max(1, sw)), th / float(max(1, sh)))
    nw, nh = max(tw, int(round(sw * scale))), max(th, int(round(sh * scale)))
    resized = cv2.resize(frame_bgr, (nw, nh), interpolation=cv2.INTER_LINEAR)
    x0, y0 = (nw - tw) // 2, (nh - th) // 2
    return resized[y0 : y0 + th, x0 : x0 + tw]


# ---------------------------------------------------------------------------
# 1. SPLIT SHOWCASE LIST ("10 Claude ✳ Animation styles" + Right Video Card)
# ---------------------------------------------------------------------------
def apply_split_showcase_list_frame(
    frame_bgr: np.ndarray,
    progress: float,
    frame_idx: int,
    event: Any,
    context: EffectRenderContext,
) -> np.ndarray:
    h, w = frame_bgr.shape[:2]
    is_portrait = h > w
    base_dim = min(w, h)
    p = event.parameters or {}

    bg = np.full((h, w, 3), (12, 10, 10), dtype=np.uint8)
    overlay = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay, "RGBA")

    # Starry cosmic dust particles
    for idx in range(38):
        px = int(((idx * 173 + 29) % 997) / 997.0 * w)
        py = int((((idx * 311 + 71) % 991) / 991.0 * h - progress * 24) % h)
        r = 1 + (idx % 3)
        alpha = 45 + (idx * 19) % 95
        draw.ellipse((px - r, py - r, px + r, py + r), fill=(255, 248, 240, alpha))

    pal = resolve_palette(str(p.get("palette", "coral_editorial")), phrase_seed="showcase")
    accent_rgb = pal["bottom_rgb"]

    # Validate spoken items FIRST so count_prefix matches actual count (NEVER hardcoded "10 TRENDING"!)
    _DUMMY_SHOWCASE = {"claymation", "anime", "pixel art", "flat vector", "comic book", "3d animation", "toy bricks"}
    raw_items = p.get("items")
    items = (
        [str(x)[:26] for x in raw_items[:10] if str(x).strip() and str(x).strip().lower() not in _DUMMY_SHOWCASE]
        if isinstance(raw_items, list) and raw_items
        else []
    )
    if not items:
        return frame_bgr

    raw_prefix = str(p.get("count_prefix") or "").strip()
    count_prefix = raw_prefix if (raw_prefix and raw_prefix != "10") else str(len(items))
    raw_serif = str(p.get("serif_keyword") or "").strip()
    serif_word = (
        sanitize_onscreen_text(raw_serif, max_words=2) if (raw_serif and raw_serif.lower() != "trending") else "KEY"
    ) or "KEY"
    title_line2 = sanitize_onscreen_text(str(p.get("headline", "HIGHLIGHTS")), max_words=4) or "HIGHLIGHTS"
    subtitle = sanitize_onscreen_text(str(p.get("subtitle", "")), max_words=4)

    # Top multi-font header: Bold Sans + Italic Coral Serif + Starburst ✳
    top_y = int(h * (0.09 if is_portrait else 0.07))
    f_num = fit_styled_font(draw, count_prefix, int(w * 0.25), int(base_dim * 0.068), role="sans_bold")
    f_ser = fit_styled_font(draw, serif_word, int(w * 0.55), int(base_dim * 0.074), role="serif_italic")
    nb = draw.textbbox((0, 0), count_prefix, font=f_num)
    sb = draw.textbbox((0, 0), serif_word, font=f_ser)
    nw_t, sw_t = nb[2] - nb[0], sb[2] - sb[0]
    star_r = max(14, int(base_dim * 0.024))
    row1_w = nw_t + 16 + sw_t + 14 + star_r * 2
    rx0 = (w - row1_w) // 2

    draw.text((rx0, top_y - nb[1]), count_prefix, font=f_num, fill=(255, 255, 255, 255))
    draw_gradient_glow_text(
        overlay,
        (rx0 + nw_t + 16, top_y),
        serif_word,
        font=f_ser,
        top_rgb=pal["top_rgb"],
        bottom_rgb=accent_rgb,
        glow_rgb=pal["glow_rgb"],
        glow_sigma=9.0,
    )
    draw = ImageDraw.Draw(overlay, "RGBA")
    _draw_starburst_8(
        draw,
        rx0 + nw_t + 16 + sw_t + 14 + star_r,
        top_y + int((sb[3] - sb[1]) * 0.48),
        star_r,
        (*accent_rgb, 248),
        angle_offset_rad=progress * math.pi * 0.8,
    )

    y_l2 = top_y + max(nb[3] - nb[1], sb[3] - sb[1]) + 10
    f_l2 = fit_styled_font(draw, title_line2, int(w * 0.86), int(base_dim * 0.066), role="sans_bold")
    b2 = draw.textbbox((0, 0), title_line2, font=f_l2)
    draw.text(((w - (b2[2] - b2[0])) // 2, y_l2 - b2[1]), title_line2, font=f_l2, fill=(255, 255, 255, 255))

    if subtitle:
        y_sub = y_l2 + (b2[3] - b2[1]) + 10
        f_sub = fit_styled_font(draw, subtitle, int(w * 0.72), int(base_dim * 0.036), role="sans_light")
        bs = draw.textbbox((0, 0), subtitle, font=f_sub)
        draw.text(((w - (bs[2] - bs[0])) // 2, y_sub - bs[1]), subtitle, font=f_sub, fill=(226, 232, 240, 235))

    n_items = len(items)
    explicit_active = p.get("active_index")
    if isinstance(explicit_active, int) and 0 <= explicit_active < n_items:
        active_idx = explicit_active
    else:
        active_idx = min(n_items - 1, int(progress * n_items))

    list_top = int(h * (0.30 if is_portrait else 0.28))
    list_bot = int(h * (0.72 if is_portrait else 0.84))
    row_step = (list_bot - list_top) // max(1, n_items)
    lx = int(w * 0.05)
    max_lw = int(w * 0.37)

    for idx, label in enumerate(items):
        ry = list_top + idx * row_step
        is_act = idx == active_idx
        num_str = f"{idx + 1})"
        f_idx = fit_styled_font(draw, num_str, 70, int(base_dim * 0.030), role="sans_bold")
        f_txt = fit_styled_font(
            draw,
            label,
            max_lw - 56,
            int(base_dim * (0.032 if is_act else 0.029)),
            role="sans_bold" if is_act else "sans_light",
        )
        num_col = (*accent_rgb, 255) if is_act else (248, 250, 252, 225)
        txt_col = (255, 255, 255, 255) if is_act else (168, 178, 192, 210)
        draw.text((lx, ry), num_str, font=f_idx, fill=num_col)
        draw.text((lx + int(base_dim * 0.055), ry), label, font=f_txt, fill=txt_col)

    out = alpha_composite_bgr_over_rgba(bg, overlay)

    # Right rounded video showcase card
    card_x1 = int(w * 0.45)
    card_w = int(w * 0.50)
    card_y1 = int(h * (0.28 if is_portrait else 0.26))
    card_h = int(h * (0.44 if is_portrait else 0.58))
    enter = ease_out_back(min(1.0, progress * 3.8))
    cy_anim = max(16, min(h - card_h - 16, int(card_y1 + (1.0 - enter) * 36)))

    pip_bgr = _resize_cover_bgr(frame_bgr, card_w, card_h)
    mask_img = Image.new("L", (card_w, card_h), 0)
    ImageDraw.Draw(mask_img).rounded_rectangle((0, 0, card_w - 1, card_h - 1), radius=26, fill=255)
    roi = out[cy_anim : cy_anim + card_h, card_x1 : card_x1 + card_w]
    out[cy_anim : cy_anim + card_h, card_x1 : card_x1 + card_w] = composite_foreground_over(
        roi, pip_bgr, np.asarray(mask_img, dtype=np.uint8)
    )

    rim = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    ImageDraw.Draw(rim, "RGBA").rounded_rectangle(
        (card_x1, cy_anim, card_x1 + card_w, cy_anim + card_h),
        radius=26,
        outline=(255, 255, 255, 165),
        width=2,
    )
    return alpha_composite_bgr_over_rgba(out, rim)


# ---------------------------------------------------------------------------
# 2. NEON REPO / RESOURCE LIST CARD (Image 2 "ALL 10 LINKS..." + 01..10 rows)
# ---------------------------------------------------------------------------
def draw_neon_repo_list_rgba(
    canvas: Image.Image,
    progress: float,
    frame_idx: int,
    event: Any,
    context: EffectRenderContext,
) -> None:
    w, h = context.width, context.height
    is_portrait = h > w
    base_dim = min(w, h)
    p = event.parameters or {}

    pal = resolve_palette(str(p.get("palette", "cyber_lime")), phrase_seed="repolist")
    accent_rgb = pal["bottom_rgb"]

    line1 = sanitize_onscreen_text(str(p.get("headline", "")), max_words=5).upper()
    line2 = sanitize_onscreen_text(str(p.get("highlight_line", "")), max_words=4).upper()
    # Never render hardcoded video-editing dummy placeholders in real videos!
    _DUMMY_PHRASES = {
        "HOOK FAST",
        "CRISP CUTS",
        "GLASS CAPTIONS",
        "SMART B-ROLL",
        "CLEAN AUDIO",
        "SUMMARY BELOW",
        "ALL KEY POINTS",
    }
    if line2 in _DUMMY_PHRASES:
        line2 = ""
    raw_items = p.get("items")
    rows: list[str] = []
    if isinstance(raw_items, list):
        for x in raw_items[:6]:
            s = str(x).strip()
            if s and s.upper() not in _DUMMY_PHRASES:
                rows.append(s[:38])

    if not line1 and not rows:
        return

    # Compact, face-safe card height hugging ONLY the actual content (never blurs 70% of the speaker!)
    card_x1 = int(w * (0.05 if is_portrait else 0.18))
    card_x2 = int(w * (0.95 if is_portrait else 0.82))
    inner_w = (card_x2 - card_x1) - 52
    card_y1 = int(h * (0.045 if is_portrait else 0.055))
    est_row_h = int(base_dim * 0.058)
    est_header_h = int(base_dim * (0.125 if line2 else 0.080))
    est_body_h = (len(rows) * est_row_h + 44) if rows else 18
    max_card_h = int(h * (0.37 if is_portrait else 0.46))
    card_y2 = min(card_y1 + max_card_h, card_y1 + est_header_h + est_body_h + 24)

    draw_frosted_glass_pill(
        canvas,
        (card_x1, card_y1, card_x2, card_y2),
        base_frame_bgr=context.current_frame_bgr,
        tint_rgba=(10, 12, 18, 215),
        border_rgba=(255, 255, 255, 110),
        radius=24,
        blur_sigma=14.0,
        glow_rgb=pal["glow_rgb"],
        glow_center_rel=(0.5, 0.25),
    )
    draw = ImageDraw.Draw(canvas, "RGBA")

    hx = card_x1 + 26
    hy = card_y1 + int(base_dim * 0.025)
    f_h1 = fit_styled_font(draw, line1 or "KEY POINT", inner_w, int(base_dim * 0.056), role="sans_bold")
    b1 = draw.textbbox((0, 0), line1 or "KEY POINT", font=f_h1)
    draw.text((hx, hy - b1[1]), line1 or "KEY POINT", font=f_h1, fill=(255, 255, 255, 255))

    cursor_y = hy + (b1[3] - b1[1]) + 8
    if line2:
        f_h2 = fit_styled_font(draw, line2, inner_w, int(base_dim * 0.052), role="sans_bold")
        draw_gradient_glow_text(
            canvas,
            (hx, cursor_y),
            line2,
            font=f_h2,
            top_rgb=pal["top_rgb"],
            bottom_rgb=accent_rgb,
            glow_rgb=pal["glow_rgb"],
            glow_sigma=8.0,
        )
        draw = ImageDraw.Draw(canvas, "RGBA")
        b2 = draw.textbbox((0, 0), line2, font=f_h2)
        cursor_y += (b2[3] - b2[1]) + 10

    if not rows:
        return

    # Subtle animated down-arrow above rows
    bounce = int(math.sin(progress * math.pi * 4.0) * 4)
    ay0 = cursor_y + 2 + bounce
    ax_mid = (card_x1 + card_x2) // 2
    arr_col = (*accent_rgb, 240)
    draw.line((ax_mid, ay0, ax_mid, ay0 + 16), fill=arr_col, width=4)
    draw.line((ax_mid - 8, ay0 + 8, ax_mid, ay0 + 18), fill=arr_col, width=4)
    draw.line((ax_mid + 8, ay0 + 8, ax_mid, ay0 + 18), fill=arr_col, width=4)

    list_y = ay0 + 22
    avail_h = max(56, card_y2 - list_y - 14)
    row_h = min(est_row_h, avail_h // max(1, len(rows)))
    longest_row = max(rows, key=len) if rows else "SMART FEATURE"
    num_col_w = int(base_dim * 0.075)
    f_num = fit_styled_font(draw, "01", num_col_w, int(row_h * 0.72), role="mono", min_size=18)
    f_row = fit_styled_font(
        draw, longest_row, max(120, inner_w - num_col_w - 8), int(row_h * 0.72), role="sans_bold", min_size=18
    )

    for i, item in enumerate(rows):
        reveal = min(1.0, max(0.0, (progress * 1.45) - i * 0.09))
        if reveal <= 0.02:
            continue
        ry = list_y + i * row_h + int((1.0 - ease_out_back(reveal)) * 12)
        a_val = int(248 * reveal)
        num_txt = f"{i + 1:02d}"
        draw.line((hx, ry + row_h - 3, card_x2 - 26, ry + row_h - 3), fill=(255, 255, 255, int(30 * reveal)), width=1)
        draw.text((hx, ry + 2), num_txt, font=f_num, fill=(*accent_rgb, a_val))
        draw.text((hx + num_col_w, ry + 2), item, font=f_row, fill=(248, 250, 252, a_val))


# ---------------------------------------------------------------------------
# 3. ANIMATED ARCHITECTURE DIAGRAM (`omkamal/animated-diagrams-skill`)
# ---------------------------------------------------------------------------
def draw_animated_diagram_rgba(
    canvas: Image.Image,
    progress: float,
    frame_idx: int,
    event: Any,
    context: EffectRenderContext,
) -> None:
    w, h = context.width, context.height
    is_portrait = h > w
    base_dim = min(w, h)
    p = event.parameters or {}
    pal = resolve_palette(str(p.get("palette", "electric_cyan")), phrase_seed="diagram")
    accent_rgb = pal["bottom_rgb"]

    title = sanitize_onscreen_text(str(p.get("title", "HOW IT WORKS")), max_words=4).upper() or "HOW IT WORKS"
    raw_nodes = p.get("nodes") or p.get("items") or p.get("steps")
    nodes = (
        [sanitize_onscreen_text(str(x), max_words=3) or f"Node {i + 1}" for i, x in enumerate(raw_nodes[:4])]
        if isinstance(raw_nodes, list) and len(raw_nodes) >= 2
        else ["1. Input", "2. AI Engine", "3. Output"]
    )
    n = len(nodes)

    board_x1 = int(w * (0.06 if is_portrait else 0.16))
    board_x2 = int(w * (0.94 if is_portrait else 0.84))
    board_y1 = int(h * (0.12 if is_portrait else 0.14))
    board_y2 = int(h * (0.58 if is_portrait else 0.72))

    draw_frosted_glass_pill(
        canvas,
        (board_x1, board_y1, board_x2, board_y2),
        base_frame_bgr=context.current_frame_bgr,
        tint_rgba=(12, 16, 28, 212),
        border_rgba=(*accent_rgb, 165),
        radius=28,
        blur_sigma=14.0,
        glow_rgb=pal["glow_rgb"],
    )
    draw = ImageDraw.Draw(canvas, "RGBA")

    f_t = fit_styled_font(draw, title, (board_x2 - board_x1) - 48, int(base_dim * 0.038), role="mono")
    bt = draw.textbbox((0, 0), title, font=f_t)
    draw.text(((w - (bt[2] - bt[0])) // 2, board_y1 + 20 - bt[1]), title, font=f_t, fill=(*accent_rgb, 245))

    # Compute node centers (vertical zig-zag on 9:16 portrait, horizontal pipeline on 16:9)
    centers: list[tuple[int, int]] = []
    if is_portrait:
        y_start = board_y1 + 116
        y_end = board_y2 - 64
        step_y = (y_end - y_start) // max(1, n - 1) if n > 1 else 0
        for i in range(n):
            cx = int(w * (0.34 if i % 2 == 0 else 0.66)) if n >= 3 else w // 2
            cy = y_start + i * step_y
            centers.append((cx, cy))
    else:
        x_start = board_x1 + 130
        x_end = board_x2 - 130
        step_x = (x_end - x_start) // max(1, n - 1) if n > 1 else 0
        mid_y = (board_y1 + board_y2) // 2 + 16
        for i in range(n):
            centers.append((x_start + i * step_x, mid_y))

    # Draw glowing connector curves + traveling data-pulse orbs
    for i in range(n - 1):
        p0 = centers[i]
        p1 = centers[i + 1]
        seg_prog = min(1.0, max(0.0, progress * 1.6 - i * 0.25))
        if seg_prog <= 0.0:
            continue
        pts = []
        steps_curve = 24
        for s in range(int(steps_curve * seg_prog) + 1):
            t = s / float(steps_curve)
            t_ease = ease_in_out_cubic(t)
            mx = int(p0[0] + (p1[0] - p0[0]) * t_ease)
            my = int(p0[1] + (p1[1] - p0[1]) * t)
            pts.append((mx, my))
        if len(pts) >= 2:
            draw.line(pts, fill=(*accent_rgb, 90), width=8)
            draw.line(pts, fill=(255, 255, 255, 215), width=3)
            # Traveling data packet orb along active connector
            pulse_t = (progress * 2.4 - i * 0.3) % 1.0
            px = int(p0[0] + (p1[0] - p0[0]) * ease_in_out_cubic(pulse_t))
            py = int(p0[1] + (p1[1] - p0[1]) * pulse_t)
            draw.ellipse((px - 11, py - 11, px + 11, py + 11), fill=(*accent_rgb, 115))
            draw.ellipse((px - 5, py - 5, px + 5, py + 5), fill=(255, 255, 255, 255))

    # Draw frosted node cards
    nw_box = int((board_x2 - board_x1) * (0.46 if is_portrait else 0.25))
    nh_box = int(base_dim * 0.082)
    for i, (cx, cy) in enumerate(centers):
        pop = ease_out_back(min(1.0, max(0.0, progress * 2.2 - i * 0.18)))
        if pop <= 0.05:
            continue
        bw_i = max(40, int(nw_box * min(1.05, pop)))
        bh_i = max(28, int(nh_box * min(1.05, pop)))
        nx1, ny1 = cx - bw_i // 2, cy - bh_i // 2
        is_current = i == min(n - 1, int(progress * n))
        draw_rounded_card(
            draw,
            (nx1, ny1, nx1 + bw_i, ny1 + bh_i),
            fill=(20, 28, 46, 242),
            outline=(*accent_rgb, 245) if is_current else (255, 255, 255, 120),
            radius=16,
            width=3 if is_current else 2,
        )
        lbl = nodes[i]
        f_n = fit_styled_font(draw, lbl, bw_i - 24, int(base_dim * 0.030), role="sans_bold", min_size=15)
        bn = draw.textbbox((0, 0), lbl, font=f_n)
        draw.text(
            (cx - (bn[2] - bn[0]) // 2, cy - (bn[3] - bn[1]) // 2 - bn[1]),
            lbl,
            font=f_n,
            fill=(255, 255, 255, 255),
        )


# ---------------------------------------------------------------------------
# 4. TEGAKI HANDWRITING REVEAL (`gkurt/tegaki` stroke-by-stroke style)
# ---------------------------------------------------------------------------
def draw_tegaki_handwriting_rgba(
    canvas: Image.Image,
    progress: float,
    frame_idx: int,
    event: Any,
    context: EffectRenderContext,
) -> None:
    w, h = context.width, context.height
    is_portrait = h > w
    base_dim = min(w, h)
    p = event.parameters or {}

    raw_text = str(p.get("text") or p.get("headline") or p.get("title") or "Important Note!")
    note_text = sanitize_onscreen_text(raw_text, max_words=5) or "Key Takeaway!"
    pal = resolve_palette(str(p.get("palette", "golden_glow")), phrase_seed=note_text.lower())

    temp = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    tdraw = ImageDraw.Draw(temp, "RGBA")
    f_hw = fit_styled_font(
        tdraw,
        note_text,
        int(w * (0.82 if is_portrait else 0.50)),
        int(base_dim * 0.082),
        role="handwriting",
        min_size=28,
    )
    bb = tdraw.textbbox((0, 0), note_text, font=f_hw)
    tw, th = bb[2] - bb[0], bb[3] - bb[1]

    y_norm = float(event.position.y_norm if event.position else (0.20 if is_portrait else 0.24))
    tx = (w - tw) // 2
    ty = max(30, min(h - th - 50, int(h * y_norm - th // 2)))

    # Progressive left-to-right Tegaki pen reveal (`0.0 -> 0.42`) with synced expanding pill.
    write_prog = ease_in_out_cubic(min(1.0, progress / 0.42))
    if write_prog <= 0.04:
        return
    pill_x1 = tx - 28
    pill_x2 = int(pill_x1 + max(48, (tw + 56) * write_prog))
    draw_frosted_glass_pill(
        canvas,
        (pill_x1, ty - 16, min(tx + tw + 28, pill_x2), ty + th + 24),
        base_frame_bgr=context.current_frame_bgr,
        tint_rgba=(14, 18, 28, int(195 * min(1.0, write_prog * 1.5))),
        border_rgba=(255, 255, 255, int(130 * min(1.0, write_prog * 1.5))),
        radius=22,
        blur_sigma=10.0,
        glow_rgb=pal["glow_rgb"],
    )

    draw_gradient_glow_text(
        temp,
        (tx, ty),
        note_text,
        font=f_hw,
        top_rgb=pal["top_rgb"],
        bottom_rgb=pal["bottom_rgb"],
        glow_rgb=pal["glow_rgb"],
        glow_sigma=9.0,
    )

    reveal_x = int(tx - 16 + (tw + 32) * write_prog)
    temp_np = np.asarray(temp, dtype=np.uint8).copy()
    if reveal_x < w:
        feather = 18
        for fx in range(max(0, reveal_x), min(w, reveal_x + feather)):
            fade = 1.0 - (fx - reveal_x) / float(feather)
            temp_np[:, fx, 3] = (temp_np[:, fx, 3].astype(np.float32) * fade).astype(np.uint8)
        if reveal_x + feather < w:
            temp_np[:, reveal_x + feather :, 3] = 0
    canvas.alpha_composite(Image.fromarray(temp_np, mode="RGBA"))

    # Hand-drawn organic underline sweep (`0.50 -> 0.92`)
    ul_prog = ease_in_out_cubic(min(1.0, max(0.0, (progress - 0.45) / 0.42)))
    if ul_prog > 0.04:
        draw = ImageDraw.Draw(canvas, "RGBA")
        pts = []
        steps = max(3, int(28 * ul_prog))
        uy_base = ty + th + 10
        for s in range(steps + 1):
            u = s / 28.0
            ux = int(tx + tw * u)
            uy = int(uy_base - math.sin(u * math.pi) * 7 + math.sin(u * 14.0) * 1.8)
            pts.append((ux, uy))
        if len(pts) >= 2:
            draw.line(pts, fill=(*pal["bottom_rgb"], 245), width=5)


# ---------------------------------------------------------------------------
# 5. PRODUCT LAUNCH CTA + CURSOR CLICK RIPPLE (`AbubakrChan/product-launch-motion`)
# ---------------------------------------------------------------------------
def _draw_social_follow_pill_rgba(
    canvas: Image.Image,
    progress: float,
    event: Any,
    context: EffectRenderContext,
) -> None:
    """Compact Instagram-style Follow -> Following animated click pill placed in face-safe upper zone."""
    from app.core.adaptive_style_engine import compute_face_safe_layout

    w, h = context.width, context.height
    is_portrait = h > w
    base_dim = min(w, h)
    p = event.parameters or {}

    raw_handle = str(p.get("handle") or "").strip()[:22]
    is_placeholder = (not raw_handle) or (raw_handle.lower() in ("@creator", "creator", "@yourhandle", "@channel"))
    top_label = str(p.get("top_label") or ("Stay Tuned" if is_placeholder else "Follow")).strip()[:18]
    display_handle = str(p.get("display_handle") or ("Subscribe & Follow" if is_placeholder else raw_handle)).strip()[:24]
    enter = ease_out_back(min(1.0, progress * 4.5))
    exit_fade = min(1.0, (1.0 - progress) * 7.0)
    alpha = max(0.0, min(1.0, min(enter, exit_fade)))
    if alpha <= 0.02:
        return

    clicked = progress >= 0.52
    click_dist = abs(progress - 0.52)
    btn_press = 1.0 - 0.12 * math.exp(-((click_dist / 0.05) ** 2))

    card_w = int(w * (0.62 if is_portrait else 0.28))
    card_h = max(60, int(base_dim * (0.096 if is_portrait else 0.088)))
    cx = int(float(getattr(event.position, "x_norm", 0.5)) * w)
    cx = max(card_w // 2 + 16, min(w - card_w // 2 - 16, cx))

    fbox = None
    tel = context.telemetry_at(float(getattr(event, "start_sec", 0.0)))
    if tel and tel.face_box_norm:
        fbox = list(tel.face_box_norm)
    layout = compute_face_safe_layout(w, h, fbox)
    ev_y = float(getattr(event.position, "y_norm", 0.14 if is_portrait else 0.16))
    if is_portrait:
        # Place cleanly in open upper wall space above head (NEVER over chin, beard, or bottom subtitles!)
        safe_cy = max(card_h // 2 + 28, min(int(h * 0.22), int(layout.head_top_y - card_h * 0.72)))
        cy = int(min(safe_cy, h * ev_y)) if ev_y <= 0.35 else safe_cy
    else:
        cy = int(max(card_h // 2 + 24, min(h * 0.78, h * ev_y)))
    cy = int(cy + (1.0 - enter) * 18)
    x1, y1 = cx - card_w // 2, cy - card_h // 2
    x2, y2 = x1 + card_w, y1 + card_h

    draw = ImageDraw.Draw(canvas, "RGBA")
    from app.core.color_palettes import get_active_studio_palette
    from app.core.render_primitives import hex_to_rgba

    active_pal = get_active_studio_palette()
    card_fill = (
        hex_to_rgba(active_pal.surface_light_hex, int(250 * alpha)) if active_pal else (255, 255, 255, int(250 * alpha))
    )
    card_outline = (
        hex_to_rgba(active_pal.secondary_hex, int(235 * alpha)) if active_pal else (148, 163, 184, int(235 * alpha))
    )
    ring_fill = hex_to_rgba(active_pal.accent_hex, int(255 * alpha)) if active_pal else (225, 48, 108, int(255 * alpha))
    av_bg = hex_to_rgba(active_pal.surface_dark_hex, int(255 * alpha)) if active_pal else (30, 41, 59, int(255 * alpha))
    ink_primary = (
        hex_to_rgba(active_pal.surface_dark_hex, int(255 * alpha)) if active_pal else (15, 23, 42, int(255 * alpha))
    )
    ink_sub = hex_to_rgba(active_pal.primary_hex, int(245 * alpha)) if active_pal else (71, 85, 105, int(245 * alpha))

    rad = max(14, int(card_h * 0.24))
    # Soft elevation shadow
    draw.rounded_rectangle((x1 + 3, y1 + 6, x2 + 3, y2 + 6), radius=rad, fill=(0, 0, 0, int(135 * alpha)))
    # Crisp light card harmonized with active ColorHunt palette
    draw.rounded_rectangle(
        (x1, y1, x2, y2),
        radius=rad,
        fill=card_fill,
        outline=card_outline,
        width=2,
    )

    # Palette-matched avatar ring on left
    av_r = int(card_h * 0.31)
    av_cx = x1 + int(card_h * 0.50)
    av_cy = cy
    draw.ellipse(
        (av_cx - av_r - 3, av_cy - av_r - 3, av_cx + av_r + 3, av_cy + av_r + 3),
        fill=ring_fill,
    )
    draw.ellipse((av_cx - av_r, av_cy - av_r, av_cx + av_r, av_cy + av_r), fill=av_bg)
    init_ch = ("+" if is_placeholder else (display_handle.lstrip("@")[:1] or "F")).upper()
    f_init = fit_styled_font(draw, init_ch, av_r * 2, int(av_r * 1.15), role="sans_bold", min_size=14)
    ibb = draw.textbbox((0, 0), init_ch, font=f_init)
    draw.text(
        (av_cx - (ibb[2] - ibb[0]) // 2 - ibb[0], av_cy - (ibb[3] - ibb[1]) // 2 - ibb[1]),
        init_ch,
        font=f_init,
        fill=(255, 255, 255, int(255 * alpha)),
    )

    # Right animated `Follow` -> `Following` pill button
    btn_label = "Following" if clicked else "Follow"
    btn_w = int(card_w * 0.34 * btn_press)
    btn_h = int(card_h * 0.52 * btn_press)
    bx2 = x2 - int(card_h * 0.22)
    bx1 = bx2 - btn_w
    by1 = cy - btn_h // 2
    by2 = by1 + btn_h
    if active_pal:
        btn_active_rgba = hex_to_rgba(active_pal.accent_hex, int(255 * alpha))
        btn_clicked_rgba = hex_to_rgba(active_pal.secondary_hex, int(235 * alpha))
        btn_fill = btn_clicked_rgba if clicked else btn_active_rgba
        btn_luma = 0.299 * btn_fill[0] + 0.587 * btn_fill[1] + 0.114 * btn_fill[2]
        btn_ink = ink_primary if btn_luma > 155 else (255, 255, 255, int(255 * alpha))
    else:
        btn_fill = (226, 232, 240, int(255 * alpha)) if clicked else (0, 149, 246, int(255 * alpha))
        btn_ink = (30, 41, 59, int(255 * alpha)) if clicked else (255, 255, 255, int(255 * alpha))
    draw.rounded_rectangle((bx1, by1, bx2, by2), radius=max(8, btn_h // 4), fill=btn_fill)
    f_b = fit_styled_font(draw, btn_label, btn_w - 14, int(btn_h * 0.50), role="sans_bold", min_size=13)
    bbb = draw.textbbox((0, 0), btn_label, font=f_b)
    draw.text(
        (bx1 + (btn_w - (bbb[2] - bbb[0])) // 2 - bbb[0], by1 + (btn_h - (bbb[3] - bbb[1])) // 2 - bbb[1]),
        btn_label,
        font=f_b,
        fill=btn_ink,
    )

    # Middle label: brand/platform + handle (never literal "@creator")
    mid_x = av_cx + av_r + 12
    mid_max_w = max(40, bx1 - mid_x - 10)
    f_top = fit_styled_font(draw, top_label, mid_max_w, int(card_h * 0.23), role="serif_italic", min_size=12)
    f_hdl = fit_styled_font(draw, display_handle, mid_max_w, int(card_h * 0.25), role="sans_bold", min_size=12)
    draw.text((mid_x, y1 + int(card_h * 0.18)), top_label, font=f_top, fill=ink_sub)
    draw.text((mid_x, y1 + int(card_h * 0.49)), display_handle, font=f_hdl, fill=ink_primary)

    # Small crisp cursor gliding onto the Follow button & clicking at progress == 0.52
    if 0.12 <= progress <= 0.85:
        cur_t = ease_in_out_cubic(min(1.0, max(0.0, (progress - 0.12) / 0.38)))
        cur_x = int((bx2 + 44) * (1.0 - cur_t) + (bx1 + btn_w * 0.55) * cur_t)
        cur_y = int((by2 + 38) * (1.0 - cur_t) + (by1 + btn_h * 0.55) * cur_t)
        s = max(14, int(base_dim * 0.024))
        poly = [
            (cur_x, cur_y),
            (cur_x, cur_y + s),
            (cur_x + int(s * 0.32), cur_y + int(s * 0.74)),
            (cur_x + int(s * 0.56), cur_y + int(s * 1.12)),
            (cur_x + int(s * 0.74), cur_y + int(s * 1.02)),
            (cur_x + int(s * 0.48), cur_y + int(s * 0.64)),
            (cur_x + int(s * 0.82), cur_y + int(s * 0.62)),
        ]
        draw.polygon([(px + 2, py + 2) for px, py in poly], fill=(0, 0, 0, int(150 * alpha)))
        draw.polygon(poly, fill=(255, 255, 255, int(255 * alpha)), outline=(15, 23, 42, int(255 * alpha)))


def draw_product_launch_cta_rgba(
    canvas: Image.Image,
    progress: float,
    frame_idx: int,
    event: Any,
    context: EffectRenderContext,
) -> None:
    p = event.parameters or {}
    if str(p.get("style_mode") or "").strip().lower() == "social_follow_pill":
        _draw_social_follow_pill_rgba(canvas, progress, event, context)
        return

    w, h = context.width, context.height
    is_portrait = h > w
    base_dim = min(w, h)

    btn_text = sanitize_onscreen_text(str(p.get("button_text") or p.get("headline") or "Watch Full Guide"), max_words=4)
    if not btn_text:
        btn_text = "Learn More"
    pal = resolve_palette(str(p.get("palette", "violet_aurora")), phrase_seed=btn_text.lower())
    accent_rgb = pal["bottom_rgb"]

    # Click compression spring around progress == 0.46
    click_dist = abs(progress - 0.46)
    press_scale = 1.0 - 0.09 * math.exp(-((click_dist / 0.06) ** 2))
    enter = ease_out_back(min(1.0, progress * 3.8))

    draw = ImageDraw.Draw(canvas, "RGBA")
    f_btn = fit_styled_font(
        draw, btn_text, int(w * (0.68 if is_portrait else 0.36)), int(base_dim * 0.048), role="sans_bold", min_size=22
    )
    bb = draw.textbbox((0, 0), btn_text, font=f_btn)
    tw, th = bb[2] - bb[0], bb[3] - bb[1]

    bw = int((tw + base_dim * 0.12) * press_scale)
    bh = int((th + base_dim * 0.062) * press_scale)
    cx = w // 2
    y_norm = float(event.position.y_norm if event.position else (0.18 if is_portrait else 0.22))
    # Never let CTA pill or gliding cursor collide with portrait subtitle band (0.64–0.88)!
    if is_portrait and 0.54 <= y_norm <= 0.88:
        y_norm = 0.18
    cy = int(h * y_norm + (1.0 - enter) * 28)

    # Expanding shockwave ring after click (progress > 0.46)
    if progress >= 0.46:
        rip_t = min(1.0, (progress - 0.46) / 0.42)
        rip_pad = int(rip_t * 46)
        rip_a = int((1.0 - rip_t) * 210)
        if rip_a > 8:
            draw.rounded_rectangle(
                (cx - bw // 2 - rip_pad, cy - bh // 2 - rip_pad, cx + bw // 2 + rip_pad, cy + bh // 2 + rip_pad),
                radius=bh // 2 + rip_pad,
                outline=(*accent_rgb, rip_a),
                width=4,
            )

    draw_frosted_glass_pill(
        canvas,
        (cx - bw // 2, cy - bh // 2, cx + bw // 2, cy + bh // 2),
        base_frame_bgr=context.current_frame_bgr,
        tint_rgba=pal.get("card_tint_rgba", (22, 20, 36, 198)),
        border_rgba=(*accent_rgb, 235),
        radius=bh // 2,
        blur_sigma=13.0,
        glow_rgb=pal["glow_rgb"],
    )
    draw = ImageDraw.Draw(canvas, "RGBA")
    draw.text(
        (cx - tw // 2, cy - th // 2 - bb[1]),
        btn_text,
        font=f_btn,
        fill=(255, 255, 255, 255),
    )

    # Gliding macOS-style vector pointer cursor
    cur_t = ease_in_out_cubic(min(1.0, progress / 0.44))
    cur_x = int((cx + bw // 2 + 110) * (1.0 - cur_t) + (cx + bw // 4) * cur_t)
    cur_y = int((cy + bh + 90) * (1.0 - cur_t) + (cy + bh // 5) * cur_t)
    s = max(18, int(base_dim * 0.032))
    cursor_poly = [
        (cur_x, cur_y),
        (cur_x, cur_y + s),
        (cur_x + int(s * 0.32), cur_y + int(s * 0.74)),
        (cur_x + int(s * 0.56), cur_y + int(s * 1.12)),
        (cur_x + int(s * 0.74), cur_y + int(s * 1.02)),
        (cur_x + int(s * 0.48), cur_y + int(s * 0.64)),
        (cur_x + int(s * 0.82), cur_y + int(s * 0.62)),
    ]
    draw.polygon([(x + 2, y + 3) for x, y in cursor_poly], fill=(0, 0, 0, 185))
    draw.polygon(cursor_poly, fill=(255, 255, 255, 255), outline=(15, 23, 42, 255))
