"""Bespoke Pillow & OpenCV headless renderers for Style Packs A & B (Bento, Viral, Commercial Matting, Vlog)."""

from __future__ import annotations

import math
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

from app.core.render_primitives import (
    EffectRenderContext,
    StreamingClipReader,
    alpha_composite_bgr_over_rgba,
    composite_foreground_over,
    draw_rounded_card,
    ease_out_back,
    fit_font,
    hex_to_rgba,
    load_font,
)
from app.services.broll_engine import resolve_broll_clip
from app.services.visual_analysis import compute_foreground_mask


def _resize_cover(frame_bgr: np.ndarray, tw: int, th: int) -> np.ndarray:
    sh, sw = frame_bgr.shape[:2]
    if sw == tw and sh == th:
        return frame_bgr
    scale = max(tw / float(max(1, sw)), th / float(max(1, sh)))
    nw, nh = max(tw, int(round(sw * scale))), max(th, int(round(sh * scale)))
    resized = cv2.resize(frame_bgr, (nw, nh), interpolation=cv2.INTER_LINEAR)
    x0, y0 = (nw - tw) // 2, (nh - th) // 2
    return resized[y0 : y0 + th, x0 : x0 + tw]


def _draw_dot_grid(canvas: Image.Image, spacing: int = 34) -> None:
    draw = ImageDraw.Draw(canvas, "RGBA")
    w, h = canvas.size
    for gx in range(spacing // 2, w, spacing):
        for gy in range(spacing // 2, h, spacing):
            draw.ellipse((gx - 2, gy - 2, gx + 2, gy + 2), fill=(255, 255, 255, 22))


def render_bento_pip_frame(frame_bgr: np.ndarray, progress: float, frame_idx: int, event, ctx: EffectRenderContext):
    """Dark dot-grid canvas with rounded-rect PiP A-roll at bottom + mixed sans/gold title slot."""
    h, w = frame_bgr.shape[:2]
    p = event.parameters
    mode = str(p.get("mode", "pip"))
    if mode == "fullscreen":
        return frame_bgr

    enter = ease_out_back(min(1.0, progress * 4.0))
    from app.core.color_palettes import get_active_studio_palette

    _apal = get_active_studio_palette()
    bg_hex = _apal.surface_dark_hex if _apal else str(p.get("bg_color", "#0a0a0c"))
    accent = hex_to_rgba(_apal.accent_hex if _apal else str(p.get("accent_color", "#f59e0b")))
    bg_rgba = hex_to_rgba(bg_hex, 255)
    out = np.full((h, w, 3), (bg_rgba[2], bg_rgba[1], bg_rgba[0]), dtype=np.uint8)

    overlay = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    _draw_dot_grid(overlay, spacing=max(24, int(min(w, h) * 0.038)))
    draw = ImageDraw.Draw(overlay, "RGBA")

    title = str(p.get("title", "")).strip()
    accent_phrase = str(p.get("accent_phrase", "")).strip()
    base_dim = min(w, h)
    if title or accent_phrase:
        header_y = int(h * 0.06)
        if title:
            f_t = fit_font(draw, title, int(w * 0.88), int(base_dim * 0.056), bold=True)
            bb = draw.textbbox((0, 0), title, font=f_t)
            draw.text(((w - (bb[2] - bb[0])) // 2, header_y), title, font=f_t, fill=(248, 250, 252, 255))
            header_y += (bb[3] - bb[1]) + 10
        if accent_phrase:
            f_a = fit_font(draw, accent_phrase, int(w * 0.88), int(base_dim * 0.052), bold=True)
            bb = draw.textbbox((0, 0), accent_phrase, font=f_a)
            draw.text(((w - (bb[2] - bb[0])) // 2, header_y), accent_phrase, font=f_a, fill=accent)

    out = alpha_composite_bgr_over_rgba(out, overlay)

    # Bottom rounded PiP window holding the live A-roll speaker
    pip_w = int(w * (0.86 if h > w else 0.42))
    pip_h = int(h * (0.34 if h > w else 0.46))
    x1 = (w - pip_w) // 2
    y1 = int(h * (0.60 if h > w else 0.48) + (1.0 - enter) * 40)
    y1 = max(12, min(h - pip_h - 16, y1))
    pip_frame = _resize_cover(frame_bgr, pip_w, pip_h)

    # Rounded corner mask
    mask_img = Image.new("L", (pip_w, pip_h), 0)
    ImageDraw.Draw(mask_img).rounded_rectangle((0, 0, pip_w - 1, pip_h - 1), radius=28, fill=255)
    mask_u8 = np.asarray(mask_img, dtype=np.uint8)
    roi = out[y1 : y1 + pip_h, x1 : x1 + pip_w]
    out[y1 : y1 + pip_h, x1 : x1 + pip_w] = composite_foreground_over(roi, pip_frame, mask_u8)

    # Crisp thin accent border around PiP
    border_img = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    ImageDraw.Draw(border_img, "RGBA").rounded_rectangle(
        (x1, y1, x1 + pip_w, y1 + pip_h), radius=28, outline=(255, 255, 255, 110), width=3
    )
    return alpha_composite_bgr_over_rgba(out, border_img)


def render_split_broll_header_frame(
    frame_bgr: np.ndarray, progress: float, frame_idx: int, event, ctx: EffectRenderContext
):
    """Viral 0-3s Split-Screen Hook: top 34% moving B-roll + bold headline + red progress bar + light-leak exit."""
    h, w = frame_bgr.shape[:2]
    p = event.parameters or {}
    cache_key = f"split_hdr_reader_{event.event_id}"
    hdr_h = int(h * (0.34 if h > w else 0.40))
    hdr_h = max(2, hdr_h - (hdr_h % 2))
    if cache_key not in ctx.cache:
        resolved = p.get("resolved_path")
        clip_path = Path(resolved) if resolved and Path(resolved).is_file() else None
        if clip_path is None:
            asset = resolve_broll_clip(
                str(p.get("search_keywords", "cinematic background")),
                ai_prompt=str(p.get("ai_prompt") or "") or None,
                min_duration_sec=max(1.0, event.end_sec - event.start_sec),
                width=w,
                height=hdr_h,
            )
            clip_path = asset.path if asset else None
        reader = StreamingClipReader(clip_path, w, hdr_h) if (clip_path and clip_path.is_file()) else None
        if reader is not None and not reader.is_valid():
            reader.close()
            reader = None
        ctx.cache[cache_key] = reader

    reader = ctx.cache.get(cache_key)
    if reader is None:
        return frame_bgr

    dur = max(0.1, event.end_sec - event.start_sec)
    bfr = reader.read_at(int(progress * dur * ctx.fps))
    if bfr is None:
        return frame_bgr
    hdr_h = bfr.shape[0]
    out = frame_bgr.copy()

    # Subtle darkening over top B-roll so bold hook title pops cleanly (like Video 2's OOTY / KODAIKANAL banner!)
    fade_in = min(1.0, progress * 7.0)
    fade_out = min(1.0, (1.0 - progress) * 8.0)
    alpha = min(fade_in, fade_out)

    top_dark = (bfr.astype(np.float32) * 0.80).astype(np.float32)
    top_roi = out[:hdr_h, :, :].astype(np.float32)
    out[:hdr_h, :, :] = np.clip(top_dark * alpha + top_roi * (1.0 - alpha), 0, 255).astype(np.uint8)

    # Render bold display Hook Headline + optional subtitle + racing red progress bar on the split seam
    overlay = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay, "RGBA")
    base_dim = min(w, h)
    from app.core.color_palettes import get_active_studio_palette

    _apal = get_active_studio_palette()
    headline = str(p.get("headline") or "").strip()
    subtitle = str(p.get("subtitle") or "").strip()
    accent_rgba = hex_to_rgba(_apal.highlight_hex if _apal else str(p.get("accent_color", "#FDE047")), int(255 * alpha))
    bar_track_rgba = hex_to_rgba(_apal.surface_dark_hex, int(210 * alpha)) if _apal else (15, 23, 42, int(200 * alpha))
    bar_fill_rgba = hex_to_rgba(_apal.accent_hex, int(252 * alpha)) if _apal else (239, 68, 68, int(250 * alpha))

    if headline:
        from app.core.render_primitives import fit_styled_font

        hl_up = headline.upper()[:28]
        f_hl = fit_styled_font(
            draw,
            hl_up,
            int(w * 0.88),
            int(base_dim * (0.095 if h > w else 0.075)),
            role="display_condensed",
            min_size=28,
        )
        bb = draw.textbbox((0, 0), hl_up, font=f_hl)
        tw, th = bb[2] - bb[0], bb[3] - bb[1]
        tx = (w - tw) // 2 - bb[0]
        top_box_y = (hdr_h - th) // 2 - (int(base_dim * 0.026) if subtitle else 0)
        ty = top_box_y - bb[1]
        for ox, oy in ((-3, 0), (3, 0), (0, -3), (0, 3), (3, 4)):
            draw.text((tx + ox, ty + oy), hl_up, font=f_hl, fill=(0, 0, 0, int(225 * alpha)))
        draw.text((tx, ty), hl_up, font=f_hl, fill=accent_rgba)

        if subtitle:
            sub_txt = subtitle[:44]
            f_sub = fit_styled_font(draw, sub_txt, int(w * 0.82), int(base_dim * 0.032), role="sans_bold", min_size=16)
            sbb = draw.textbbox((0, 0), sub_txt, font=f_sub)
            stw = sbb[2] - sbb[0]
            sx = (w - stw) // 2 - sbb[0]
            sy = top_box_y + th + max(14, int(base_dim * 0.024)) - sbb[1]
            draw.text((sx + 2, sy + 2), sub_txt, font=f_sub, fill=(0, 0, 0, int(215 * alpha)))
            draw.text((sx, sy), sub_txt, font=f_sub, fill=(255, 255, 255, int(245 * alpha)))

    # Crisp split seam + animated palette-matched progress bar racing left -> right
    if p.get("show_progress_bar", True):
        bar_h = max(6, int(base_dim * 0.009))
        bar_y1 = max(0, hdr_h - bar_h // 2)
        bar_y2 = min(h, bar_y1 + bar_h)
        draw.rectangle((0, bar_y1, w, bar_y2), fill=bar_track_rgba)
        fill_w = max(8, int(w * min(1.0, max(0.02, progress))))
        draw.rectangle((0, bar_y1, fill_w, bar_y2), fill=bar_fill_rgba)

    out = alpha_composite_bgr_over_rgba(out, overlay)

    # Palette-matched light-leak flash transition in the final 12% of the hook
    if p.get("light_leak_exit", True) and progress >= 0.88:
        flash_t = (progress - 0.88) / 0.12
        intensity = math.sin(min(1.0, max(0.0, flash_t)) * math.pi) * 0.42
        if intensity > 0.01:
            if _apal:
                tr, tg, tb, _ = hex_to_rgba(_apal.accent_hex, 255)
                tint = np.full_like(out, (tb, tg, tr), dtype=np.uint8)
            else:
                tint = np.full_like(out, (195, 90, 235), dtype=np.uint8)
            out = cv2.addWeighted(out, 1.0 - intensity, tint, intensity, 0.0)
    return out


def render_behind_subject_carousel_frame(
    frame_bgr: np.ndarray, progress: float, frame_idx: int, event, ctx: EffectRenderContext
):
    """Product/image cards sliding horizontally BEHIND the matted foreground speaker."""
    h, w = frame_bgr.shape[:2]
    p = event.parameters
    items = p.get("items") or ["Option A", "Option B", "Option C"]
    from app.core.color_palettes import get_active_studio_palette

    _apal = get_active_studio_palette()
    accent = hex_to_rgba(_apal.accent_hex if _apal else str(p.get("accent_color", "#facc15")))
    card_bg = hex_to_rgba(_apal.surface_dark_hex, 235) if _apal else (24, 24, 34, 235)
    base_dim = min(w, h)

    canvas = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(canvas, "RGBA")
    card_w = int(base_dim * 0.42)
    card_h = int(base_dim * 0.34)
    y1 = int(h * 0.16)
    gap = int(base_dim * 0.06)
    total_span = len(items) * (card_w + gap)
    offset_x = int(w - progress * (w + total_span * 0.65))

    for idx, label in enumerate(items[:5]):
        cx1 = offset_x + idx * (card_w + gap)
        cx2 = cx1 + card_w
        if cx2 < 0 or cx1 > w:
            continue
        draw_rounded_card(draw, (cx1, y1, cx2, y1 + card_h), fill=card_bg, outline=accent, radius=20, width=4)
        txt = str(label)[:24]
        f = fit_font(draw, txt, card_w - 28, int(base_dim * 0.042), bold=True)
        bb = draw.textbbox((0, 0), txt, font=f)
        draw.text(
            (cx1 + (card_w - (bb[2] - bb[0])) // 2, y1 + (card_h - (bb[3] - bb[1])) // 2), txt, font=f, fill=accent
        )

    bg_with_cards = alpha_composite_bgr_over_rgba(frame_bgr, canvas)
    mask = compute_foreground_mask(frame_bgr)
    return composite_foreground_over(bg_with_cards, frame_bgr, mask)


def render_behind_subject_pip_frame(
    frame_bgr: np.ndarray, progress: float, frame_idx: int, event, ctx: EffectRenderContext
):
    """Pops 1-2 stylized cards/thumbnails behind speaker's left & right shoulders."""
    h, w = frame_bgr.shape[:2]
    p = event.parameters
    left_lbl = str(p.get("left_label", "HIGHLIGHT"))
    right_lbl = str(p.get("right_label", ""))
    from app.core.color_palettes import get_active_studio_palette

    _apal = get_active_studio_palette()
    accent = hex_to_rgba(_apal.accent_hex if _apal else str(p.get("accent_color", "#f59e0b")))
    card_bg = hex_to_rgba(_apal.surface_dark_hex, 232) if _apal else (15, 23, 42, 230)
    enter = ease_out_back(min(1.0, progress * 3.8))
    base_dim = min(w, h)

    canvas = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(canvas, "RGBA")
    cw, ch = int(w * 0.34), int(base_dim * 0.24)
    y1 = int(h * 0.26 + (1.0 - enter) * 35)

    draw_rounded_card(draw, (18, y1, 18 + cw, y1 + ch), fill=card_bg, outline=accent, radius=18, width=3)
    f_l = fit_font(draw, left_lbl, cw - 20, int(base_dim * 0.036), bold=True)
    draw.text((28, y1 + ch // 2 - 14), left_lbl[:20], font=f_l, fill=(248, 250, 252, 255))

    if right_lbl:
        rx1 = w - cw - 18
        draw_rounded_card(draw, (rx1, y1, rx1 + cw, y1 + ch), fill=card_bg, outline=accent, radius=18, width=3)
        f_r = fit_font(draw, right_lbl, cw - 20, int(base_dim * 0.036), bold=True)
        draw.text((rx1 + 12, y1 + ch // 2 - 14), right_lbl[:20], font=f_r, fill=accent)

    bg = alpha_composite_bgr_over_rgba(frame_bgr, canvas)
    mask = compute_foreground_mask(frame_bgr)
    return composite_foreground_over(bg, frame_bgr, mask)


def render_triptych_split_frame(
    frame_bgr: np.ndarray, progress: float, frame_idx: int, event, ctx: EffectRenderContext
):
    """3-column vertical triptych split revealing 3 synchronized panels with crisp dividers."""
    h, w = frame_bgr.shape[:2]
    col_w = w // 3
    out = np.zeros_like(frame_bgr)
    labels = event.parameters.get("labels") or ["", "", ""]

    # Three distinct zooms/crops of the frame (or alternating warm/cool/clean panels)
    crops = [
        _resize_cover(frame_bgr[:, : int(w * 0.7)], col_w, h),
        _resize_cover(frame_bgr, col_w, h),
        _resize_cover(frame_bgr[:, int(w * 0.3) :], w - 2 * col_w, h),
    ]
    thresholds = [0.0, 0.18, 0.36]
    for idx, (panel, thr) in enumerate(zip(crops, thresholds, strict=False)):
        x1 = idx * col_w
        x2 = x1 + panel.shape[1]
        if progress >= thr:
            out[:, x1:x2] = panel
        else:
            out[:, x1:x2] = frame_bgr[:, x1:x2]

    # Crisp white vertical dividers
    cv2.line(out, (col_w, 0), (col_w, h), (245, 245, 245), thickness=max(3, w // 220))
    cv2.line(out, (2 * col_w, 0), (2 * col_w, h), (245, 245, 245), thickness=max(3, w // 220))

    if any(labels):
        ov = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        dr = ImageDraw.Draw(ov, "RGBA")
        for idx, lbl in enumerate(labels[:3]):
            if not lbl:
                continue
            f = fit_font(dr, str(lbl), col_w - 16, int(min(w, h) * 0.032), bold=True)
            bb = dr.textbbox((0, 0), str(lbl), font=f)
            lx = idx * col_w + (col_w - (bb[2] - bb[0])) // 2
            dr.text((lx, int(h * 0.5)), str(lbl), font=f, fill=(255, 255, 255, 245))
        out = alpha_composite_bgr_over_rgba(out, ov)
    return out


def render_screen_pin_frame(frame_bgr: np.ndarray, progress: float, frame_idx: int, event, ctx: EffectRenderContext):
    """Composites active A-roll inside a clean stylized device/frame mockup with perspective framing."""
    h, w = frame_bgr.shape[:2]
    p = event.parameters
    device = str(p.get("device", "phone"))
    from app.core.color_palettes import resolve_active_accent_hex

    accent = hex_to_rgba(resolve_active_accent_hex(str(p.get("accent_color", "#f59e0b"))))
    # Warm dark radial studio backdrop
    out = np.full((h, w, 3), (18, 22, 32), dtype=np.uint8)

    if device == "laptop":
        sw, sh = int(w * 0.78), int(h * 0.36)
    else:
        sw, sh = int(w * 0.56), int(h * 0.58)
    x1, y1 = (w - sw) // 2, (h - sh) // 2
    pip = _resize_cover(frame_bgr, sw, sh)
    out[y1 : y1 + sh, x1 : x1 + sw] = pip

    ov = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    dr = ImageDraw.Draw(ov, "RGBA")
    dr.rounded_rectangle(
        (x1 - 10, y1 - 14, x1 + sw + 10, y1 + sh + 14), radius=28, outline=(226, 232, 240, 220), width=8
    )
    title = str(p.get("headline", "")).strip()
    if title:
        f = fit_font(dr, title, int(w * 0.84), int(min(w, h) * 0.052), bold=True)
        bb = dr.textbbox((0, 0), title, font=f)
        dr.text(((w - (bb[2] - bb[0])) // 2, max(24, y1 - 90)), title, font=f, fill=accent)
    return alpha_composite_bgr_over_rgba(out, ov)


def render_whip_pan_blur_frame(frame_bgr: np.ndarray, progress: float, frame_idx: int, event, ctx: EffectRenderContext):
    """Directional motion-blur whip-pan transition."""
    strength = math.sin(math.pi * max(0.0, min(1.0, progress)))
    k = max(3, int(strength * 45) | 1)
    direction = str(event.parameters.get("direction", "left"))
    kernel = np.zeros((k, k), dtype=np.float32)
    if direction in ("left", "right"):
        kernel[k // 2, :] = 1.0 / k
    else:
        kernel[:, k // 2] = 1.0 / k
    return cv2.filter2D(frame_bgr, -1, kernel)


def render_flash_cut_frame(frame_bgr: np.ndarray, progress: float, frame_idx: int, event, ctx: EffectRenderContext):
    """Bright white/gold flash cut transition."""
    peak = math.sin(math.pi * max(0.0, min(1.0, progress))) ** 1.5
    intensity = float(event.parameters.get("intensity", 0.88)) * peak
    white = np.full_like(frame_bgr, 255)
    return cv2.addWeighted(white, min(0.95, intensity), frame_bgr, 1.0 - min(0.95, intensity), 0.0)


def render_cinematic_grade_frame(
    frame_bgr: np.ndarray, progress: float, frame_idx: int, event, ctx: EffectRenderContext
):
    """Clean cinematic color grading presets (warm_lifestyle, high_contrast_creator, clean_studio)."""
    preset = str(event.parameters.get("preset", "warm_lifestyle"))
    f = frame_bgr.astype(np.float32)
    if preset == "warm_lifestyle":
        f[:, :, 2] *= 1.08  # warm reds
        f[:, :, 1] *= 1.03  # gentle gold mids
        f[:, :, 0] *= 0.92  # reduce cold blue
        f = (f - 128.0) * 1.08 + 130.0
    elif preset == "high_contrast_creator":
        f = (f - 128.0) * 1.18 + 128.0
    else:  # clean_studio
        f = (f - 128.0) * 1.05 + 132.0
    return np.clip(f, 0, 255).astype(np.uint8)


def render_style_pack_overlay(
    style: str,
    canvas: Image.Image,
    progress: float,
    frame_idx: int,
    event,
    ctx: EffectRenderContext,
) -> None:
    """Bespoke Pillow RGBA renderers for Pack A & Pack B Remotion 2D/3D overlays (9:16 & 16:9 native)."""
    draw = ImageDraw.Draw(canvas, "RGBA")
    p = event.parameters
    enter = ease_out_back(min(1.0, progress * 3.8))
    from app.core.color_palettes import resolve_active_accent_hex

    accent = hex_to_rgba(resolve_active_accent_hex(str(p.get("accent_color", "#f59e0b"))))
    w, h = ctx.width, ctx.height
    is_portrait = h > w
    base_dim = min(w, h)

    if style == "glass_checklist_card":
        cw = int(w * (0.86 if is_portrait else 0.42))
        ch = int(h * (0.38 if is_portrait else 0.46))
        x1 = (w - cw) // 2 if is_portrait else int(event.position.x_norm * w - cw // 2)
        y1 = int(h * (0.14 if is_portrait else 0.16) + (1.0 - enter) * 28)
        x1 = max(18, min(w - cw - 18, x1))
        draw_rounded_card(draw, (x1, y1, x1 + cw, y1 + ch), fill=(15, 18, 28, 232), outline=accent, radius=22, width=2)

        badge_num = str(p.get("badge_number", "01"))
        # Faded watermark number in background
        f_wm = load_font(int(base_dim * 0.22), bold=True)
        draw.text((x1 + cw - int(base_dim * 0.28), y1 + 12), badge_num, font=f_wm, fill=(255, 255, 255, 18))

        title = str(p.get("title", "KEY STEPS"))
        f_t = fit_font(draw, title, cw - 48, int(base_dim * 0.044), bold=True)
        draw.text((x1 + 24, y1 + 20), title, font=f_t, fill=(255, 255, 255, 255))

        items = p.get("items") or ["Step 1", "Step 2", "Step 3"]
        item_style = str(p.get("item_style", "green_check"))
        row_h = max(36, int((ch - 96) / max(1, min(len(items), 5))))
        for idx, raw_item in enumerate(items[:5]):
            if progress < idx * 0.16:
                continue
            ry = y1 + 78 + idx * row_h
            draw_rounded_card(draw, (x1 + 22, ry, x1 + cw - 22, ry + row_h - 10), fill=(30, 41, 59, 200), radius=12)
            txt = str(raw_item)[:36]
            f_i = fit_font(draw, txt, cw - 100, int(base_dim * 0.028), bold=True)
            if item_style == "red_strikethrough_x":
                dot_col = (239, 68, 68, 255)
                txt_col = (252, 165, 165, 230)
            elif item_style == "orange_dot":
                dot_col = (245, 158, 11, 255)
                txt_col = (248, 250, 252, 255)
            else:
                dot_col = (16, 185, 129, 255)
                txt_col = (248, 250, 252, 255)
            draw.ellipse((x1 + 36, ry + (row_h - 24) // 2, x1 + 52, ry + (row_h - 24) // 2 + 16), fill=dot_col)
            draw.text((x1 + 64, ry + 8), txt, font=f_i, fill=txt_col)
            if item_style == "red_strikethrough_x":
                bb = draw.textbbox((x1 + 64, ry + 8), txt, font=f_i)
                mid_y = (bb[1] + bb[3]) // 2
                draw.line((bb[0], mid_y, bb[2], mid_y), fill=(239, 68, 68, 235), width=3)
        return

    if style == "node_flowchart_card":
        cw = int(w * (0.86 if is_portrait else 0.44))
        ch = int(h * (0.36 if is_portrait else 0.44))
        x1 = (w - cw) // 2
        y1 = int(h * 0.14 + (1.0 - enter) * 24)
        draw_rounded_card(draw, (x1, y1, x1 + cw, y1 + ch), fill=(15, 18, 28, 234), outline=accent, radius=22, width=2)

        root_lbl = str(p.get("root_label", "CORE SYSTEM"))
        left_lbl = str(p.get("left_branch", "Option A"))
        right_lbl = str(p.get("right_branch", "Option B"))

        # Root pill
        rw, rh = int(cw * 0.56), int(base_dim * 0.068)
        rx1 = x1 + (cw - rw) // 2
        ry1 = y1 + 24
        draw_rounded_card(draw, (rx1, ry1, rx1 + rw, ry1 + rh), fill=accent, radius=18)
        f_r = fit_font(draw, root_lbl, rw - 20, int(base_dim * 0.032), bold=True)
        bb = draw.textbbox((0, 0), root_lbl, font=f_r)
        draw.text(
            (rx1 + (rw - (bb[2] - bb[0])) // 2, ry1 + (rh - (bb[3] - bb[1])) // 2),
            root_lbl,
            font=f_r,
            fill=(15, 23, 42, 255),
        )

        # Branch connectors
        mid_x = x1 + cw // 2
        branch_y = ry1 + rh + 48
        lx_c = x1 + cw // 4
        rx_c = x1 + (3 * cw) // 4
        draw.line((mid_x, ry1 + rh, mid_x, branch_y - 18), fill=(148, 163, 184, 200), width=3)
        draw.line((lx_c, branch_y - 18, rx_c, branch_y - 18), fill=(148, 163, 184, 200), width=3)
        draw.line((lx_c, branch_y - 18, lx_c, branch_y), fill=(148, 163, 184, 200), width=3)
        draw.line((rx_c, branch_y - 18, rx_c, branch_y), fill=(148, 163, 184, 200), width=3)

        bw, bh = int(cw * 0.42), int(base_dim * 0.064)
        for cx_pos, lbl in ((lx_c, left_lbl), (rx_c, right_lbl)):
            bx1 = cx_pos - bw // 2
            draw_rounded_card(
                draw, (bx1, branch_y, bx1 + bw, branch_y + bh), fill=(30, 41, 59, 230), outline=accent, radius=14
            )
            f_b = fit_font(draw, lbl, bw - 16, int(base_dim * 0.028), bold=True)
            bb = draw.textbbox((0, 0), lbl, font=f_b)
            draw.text(
                (bx1 + (bw - (bb[2] - bb[0])) // 2, branch_y + (bh - (bb[3] - bb[1])) // 2),
                lbl,
                font=f_b,
                fill=(248, 250, 252, 255),
            )
        return

    if style == "kpi_stat_card":
        cw = int(w * (0.82 if is_portrait else 0.36))
        ch = int(base_dim * 0.28)
        x1 = (w - cw) // 2
        y1 = int(h * 0.16 + (1.0 - enter) * 24)
        draw_rounded_card(draw, (x1, y1, x1 + cw, y1 + ch), fill=(15, 18, 28, 232), outline=accent, radius=22, width=3)
        stat = str(p.get("stat_value", "55,000+"))
        sub = str(p.get("subtitle", "Active Users"))
        f_s = fit_font(draw, stat, cw - 40, int(base_dim * 0.095), bold=True)
        bb = draw.textbbox((0, 0), stat, font=f_s)
        draw.text((x1 + (cw - (bb[2] - bb[0])) // 2, y1 + 24), stat, font=f_s, fill=accent)
        f_sub = fit_font(draw, sub, cw - 40, int(base_dim * 0.036), bold=False)
        bb2 = draw.textbbox((0, 0), sub, font=f_sub)
        draw.text(
            (x1 + (cw - (bb2[2] - bb2[0])) // 2, y1 + ch - int(base_dim * 0.095)),
            sub,
            font=f_sub,
            fill=(248, 250, 252, 255),
        )
        # Optional icon badge row
        badge_count = min(6, max(0, int(p.get("icon_count", 5))))
        if badge_count > 0:
            r = max(8, int(base_dim * 0.015))
            span = badge_count * (r * 3)
            bx0 = x1 + (cw - span) // 2
            by = y1 + ch - 26
            for i in range(badge_count):
                draw.ellipse((bx0 + i * r * 3, by - r, bx0 + i * r * 3 + r * 2, by + r), fill=(16, 185, 129, 240))
        return

    if style == "bar_chart_comparison":
        # Full-screen radial sunburst gold/dark backdrop + rising animated comparison bars
        draw.rectangle((0, 0, w, h), fill=(24, 18, 8, 240))
        cx, cy = w // 2, int(h * 0.45)
        for ray in range(0, 360, 24):
            ang1 = math.radians(ray + progress * 15)
            ang2 = math.radians(ray + 12 + progress * 15)
            rad = max(w, h)
            poly = [
                (cx, cy),
                (cx + int(math.cos(ang1) * rad), cy + int(math.sin(ang1) * rad)),
                (cx + int(math.cos(ang2) * rad), cy + int(math.sin(ang2) * rad)),
            ]
            draw.polygon(poly, fill=(accent[0], accent[1], accent[2], 38))

        shelf_y = int(h * 0.68)
        draw.rounded_rectangle(
            (int(w * 0.12), shelf_y, int(w * 0.88), shelf_y + 10), radius=5, fill=(255, 255, 255, 235)
        )
        title = str(p.get("title", "10X GROWTH"))
        f_t = fit_font(draw, title, int(w * 0.84), int(base_dim * 0.072), bold=True)
        bb = draw.textbbox((0, 0), title, font=f_t)
        draw.text(((w - (bb[2] - bb[0])) // 2, int(h * 0.14)), title, font=f_t, fill=(255, 255, 255, 255))

        left_lbl = str(p.get("left_label", "Before"))
        right_lbl = str(p.get("right_label", "10x After"))
        grow = min(1.0, progress * 1.8)
        bw = int(w * 0.20)
        h1 = int(h * 0.12 * grow)
        h2 = int(h * 0.34 * grow)
        lx = int(w * 0.24)
        rx = int(w * 0.56)
        draw_rounded_card(draw, (lx, shelf_y - h1, lx + bw, shelf_y), fill=(148, 163, 184, 230), radius=12)
        draw_rounded_card(
            draw, (rx, shelf_y - h2, rx + bw, shelf_y), fill=accent, outline=(255, 255, 255, 220), radius=12
        )
        f_l = fit_font(draw, left_lbl, bw + 30, int(base_dim * 0.036), bold=True)
        f_r = fit_font(draw, right_lbl, bw + 30, int(base_dim * 0.038), bold=True)
        draw.text((lx, shelf_y + 24), left_lbl, font=f_l, fill=(226, 232, 240, 255))
        draw.text((rx, shelf_y + 24), right_lbl, font=f_r, fill=accent)
        return

    if style == "vertical_icon_stepper":
        # Rich crimson/burgundy full-screen stepper with glowing circular badges connected vertically
        from app.core.color_palettes import resolve_active_accent_hex

        bg_col = hex_to_rgba(resolve_active_accent_hex(str(p.get("bg_color", "#5b0b0b")), role="primary"), 242)
        draw.rectangle((0, 0, w, h), fill=bg_col)
        steps = p.get("steps") or ["Step 1", "Step 2", "Step 3"]
        n = min(4, max(1, len(steps)))
        cx = w // 2
        top_y = int(h * 0.22)
        bot_y = int(h * 0.78)
        step_gap = (bot_y - top_y) // max(1, n - 1) if n > 1 else 0
        if n > 1:
            draw.line((cx, top_y, cx, top_y + int((bot_y - top_y) * min(1.0, progress * 1.4))), fill=accent, width=6)

        rad = int(base_dim * 0.085)
        for i, label in enumerate(steps[:4]):
            if progress < i * 0.22:
                continue
            sy = top_y + i * step_gap
            draw.ellipse((cx - rad, sy - rad, cx + rad, sy + rad), fill=(30, 14, 14, 240), outline=accent, width=6)
            txt = str(label)[:22]
            f = fit_font(draw, txt, int(w * 0.72), int(base_dim * 0.048), bold=True)
            bb = draw.textbbox((0, 0), txt, font=f)
            draw.text((cx - (bb[2] - bb[0]) // 2, sy - (bb[3] - bb[1]) // 2), txt, font=f, fill=(255, 255, 255, 255))
        return

    if style == "kinetic_dual_font_captions":
        t_sec = event.start_sec + progress * (event.end_sec - event.start_sec)
        mode = str(p.get("mode", "expressive_mix"))
        words = ctx.words_at(t_sec, window_sec=0.8 if mode == "bento_gap" else 1.3)
        if not words:
            return
        if mode == "bento_gap":
            active = next((wd for wd in words if wd["active"]), words[0])
            tok = active["text"].upper()
            f = fit_font(draw, tok, int(w * 0.86), int(base_dim * 0.075), bold=True)
            bb = draw.textbbox((0, 0), tok, font=f)
            tx = (w - (bb[2] - bb[0])) // 2
            ty = int(h * 0.54 - (bb[3] - bb[1]) // 2)
            draw.text((tx + 4, ty + 5), tok, font=f, fill=(0, 0, 0, 210))
            draw.text((tx, ty), tok, font=f, fill=accent)
            return

        # expressive_mix: bold white + glowing gold active keyword at Reels-safe lower third
        words = words[:4]
        sample = " ".join(wd["text"] for wd in words)
        f = load_font(int(base_dim * 0.06), bold=True, text=sample)
        line = " ".join(wd["text"] for wd in words)
        bb = draw.textbbox((0, 0), line, font=f)
        if (bb[2] - bb[0]) > int(w * 0.86):
            f = fit_font(draw, line, int(w * 0.86), int(base_dim * 0.056), bold=True)
            bb = draw.textbbox((0, 0), line, font=f)
        tw, th = bb[2] - bb[0], bb[3] - bb[1]
        cx0 = (w - tw) // 2
        cy0 = int(h * (0.72 if is_portrait else 0.84) - th // 2)
        sp_w = int(draw.textlength(" ", font=f))
        cur_x = cx0
        for wd in words:
            tok = wd["text"]
            col = accent if wd["active"] else (255, 255, 255, 255)
            draw.text((cur_x + 4, cy0 + 5), tok, font=f, fill=(0, 0, 0, 225))
            draw.text((cur_x, cy0), tok, font=f, fill=col)
            cur_x += int(draw.textlength(tok, font=f)) + sp_w
        return

    if style == "device_3d_mockup":
        # Warm radial backdrop + angled floating 3D phone mockup + dual-font top-left headline
        bg_c = hex_to_rgba(str(p.get("bg_color", "#926232")), 235)
        draw.rectangle((0, 0, w, h), fill=bg_c)
        headline = str(p.get("headline", "CHECK THIS OUT"))
        sub = str(p.get("subtitle", ""))
        f_h = fit_font(draw, headline, int(w * 0.82), int(base_dim * 0.068), bold=True)
        draw.text((int(w * 0.09), int(h * 0.12)), headline, font=f_h, fill=(255, 255, 255, 255))
        if sub:
            f_s = fit_font(draw, sub, int(w * 0.82), int(base_dim * 0.052), bold=True)
            draw.text((int(w * 0.09), int(h * 0.20)), sub, font=f_s, fill=accent)

        pw, ph = int(w * 0.48), int(h * 0.44)
        px1 = (w - pw) // 2
        py1 = int(h * 0.34 + math.sin(progress * math.pi * 2) * 14)
        draw_rounded_card(
            draw,
            (px1, py1, px1 + pw, py1 + ph),
            fill=(15, 23, 42, 248),
            outline=(226, 232, 240, 230),
            radius=34,
            width=8,
        )
        scr_lbl = str(p.get("screen_label", "LIVE PREVIEW"))
        f_sc = fit_font(draw, scr_lbl, pw - 36, int(base_dim * 0.038), bold=True)
        bb = draw.textbbox((0, 0), scr_lbl, font=f_sc)
        draw.text((px1 + (pw - (bb[2] - bb[0])) // 2, py1 + ph // 2 - 16), scr_lbl, font=f_sc, fill=accent)
        return

    if style == "floating_ui_overlay":
        # Floating iMessage / chat bubble or icon stack
        cw = int(w * (0.76 if is_portrait else 0.34))
        ch = int(base_dim * 0.14)
        x1 = (w - cw) // 2 if is_portrait else int(event.position.x_norm * w - cw // 2)
        y1 = int(h * (0.16 if is_portrait else 0.24) + (1.0 - enter) * 32)
        draw_rounded_card(
            draw, (x1, y1, x1 + cw, y1 + ch), fill=(37, 99, 235, 235), outline=(255, 255, 255, 80), radius=24
        )
        msg = str(p.get("message", "New notification!"))[:44]
        f_m = fit_font(draw, msg, cw - 36, int(base_dim * 0.036), bold=True)
        bb = draw.textbbox((0, 0), msg, font=f_m)
        draw.text((x1 + 20, y1 + (ch - (bb[3] - bb[1])) // 2), msg, font=f_m, fill=(255, 255, 255, 255))
        return
