"""Native Python/OpenCV/Pillow renderers porting the MIT-licensed Vlog Edits Cinematic Skill (`vl_*`).

Attribution:
- Ported from Vlog Edits — Free Skill (MIT License).
- Bundled SIL OFL fonts in `backend/app/assets/vlog_edits/fonts/`:
  BodoniModa.ttf, InterTight.ttf, SpaceMono-Bold.ttf.
- Bundled author-recorded WAV SFX in `backend/app/assets/vlog_edits/sfx/`.

Visual DNA (inspired by Cedric Reiter's "The next station is" vlog hook):
- Warm film LUT: cool violet/navy lifted blacks + warm amber highlights + punchy saturation + subtle vignette.
- Ultra-tall squeezed gold `Bodoni Moda` serif place name (`#f6b808`) blinking on behind subject & wiping left-to-right.
- White glowing person silhouette flash bridging cuts (never a full-white screen).
- Authentic cinema camcorder `REC •` overlay with rule-of-thirds grid, `+` reticles, corner brackets & live timecode.
- Top-left unboxed all-caps `Inter Tight` typewriter opener, 3x3 tile cascades / slide-in PiPs, and motion-blur whips.
"""

from __future__ import annotations

import math
from functools import lru_cache
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from app.core.render_primitives import (
    EffectRenderContext,
    hex_to_rgba,
)
from app.services.visual_analysis import compute_foreground_mask

VL_FONTS_DIR = Path(__file__).resolve().parent.parent / "assets" / "vlog_edits" / "fonts"
VL_GOLD_BGR = (8, 184, 246)  # #f6b808 in BGR
VL_WHITE_BGR = (250, 252, 255)


def _clamp01(x: float) -> float:
    return max(0.0, min(1.0, float(x)))


@lru_cache(maxsize=64)
def _load_vl_font(
    name: str, size: int, axes: tuple[int, ...] | None = None
) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    px = max(10, int(size))
    fp = VL_FONTS_DIR / name
    if fp.is_file():
        try:
            f = ImageFont.truetype(str(fp), px)
            if axes:
                try:
                    f.set_variation_by_axes(list(axes))
                except Exception:  # noqa: BLE001
                    pass
            return f
        except Exception:  # noqa: BLE001
            pass
    try:
        return ImageFont.truetype("C:/Windows/Fonts/segoeuib.ttf", px)
    except Exception:  # noqa: BLE001
        return ImageFont.load_default()


def _glyph_mask(
    text: str,
    font_name: str,
    px: int,
    *,
    axes: tuple[int, ...] | None = None,
    track: float = 0.0,
) -> tuple[np.ndarray, list[float]]:
    f = _load_vl_font(font_name, px, axes)
    wide = int(sum(f.getlength(ch) for ch in text) + abs(track) * px * len(text) + px * 2)
    img = Image.new("L", (max(wide, 10), int(px * 1.65)), 0)
    d = ImageDraw.Draw(img)
    x = px * 0.5
    ends: list[float] = []
    for ch in text:
        d.text((x, px * 0.15), ch, 255, font=f)
        x += f.getlength(ch) + track * px
        ends.append(x)
    bb = img.getbbox() or (0, 0, 1, 1)
    m = np.asarray(img.crop(bb), dtype=np.uint8)
    return m, [max(0.0, e - bb[0]) for e in ends]


def _paint_mask_bgr(
    im: np.ndarray,
    x: int,
    y: int,
    mask: np.ndarray,
    col_bgr: tuple[int, int, int],
    opacity: float = 1.0,
) -> None:
    mh, mw = mask.shape[:2]
    h, w = im.shape[:2]
    x0, y0, x1, y1 = max(0, x), max(0, y), min(w, x + mw), min(h, y + mh)
    if x1 <= x0 or y1 <= y0:
        return
    m = mask[y0 - y : y1 - y, x0 - x : x1 - x]
    a = (m.astype(np.float32) / 255.0 if m.dtype == np.uint8 else m.astype(np.float32)) * opacity
    roi = im[y0:y1, x0:x1].astype(np.float32)
    roi += (np.array(col_bgr, dtype=np.float32)[None, None, :] - roi) * a[:, :, None]
    im[y0:y1, x0:x1] = np.clip(roi, 0, 255).astype(np.uint8)


# ---------------------------------------------------------------------------
# Warm Cinematic Vlog Film LUT (Violet/Navy Lifted Blacks + Amber Highlights)
# ---------------------------------------------------------------------------
@lru_cache(maxsize=8)
def _vlog_lut(warm: float = 0.85) -> np.ndarray:
    x = np.array([0, 24, 58, 115, 175, 223, 255], dtype=np.float32)
    curves = [
        [21, 39, 81, 138, 186, 219, 247],  # B (violet/navy lifted blacks)
        [9, 22, 55, 115, 176, 224, 248],  # G
        [8, 14, 43, 109, 177, 229, 255],  # R (warm amber highlights)
    ]
    idx = np.arange(256, dtype=np.float32)
    chans = [np.interp(idx, x, (1.0 - warm) * x + warm * np.array(c, dtype=np.float32)) for c in curves]
    return np.clip(np.stack(chans, axis=-1), 0, 255).astype(np.uint8).reshape(256, 1, 3)


@lru_cache(maxsize=8)
def _vlog_vignette(width: int, height: int, strength: float = 0.08) -> np.ndarray:
    yy, xx = np.ogrid[-1 : 1 : complex(0, height), -1 : 1 : complex(0, width)]
    v = np.clip(1.0 - strength * ((xx**2 + yy**2) ** 1.35), 0.0, 1.0)
    return np.repeat(v.astype(np.float32)[:, :, None], 3, axis=2)


def apply_vlog_warm_film_grade(frame_bgr: np.ndarray, *, warm: float = 0.85, sat: float = 1.24) -> np.ndarray:
    """Apply Vlog Edits warm cinematic film LUT (cool lifted shadows + warm amber highlights + soft vignette)."""
    h, w = frame_bgr.shape[:2]
    gray = cv2.cvtColor(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
    boosted = cv2.addWeighted(frame_bgr, sat, gray, 1.0 - sat, 0.0)
    graded = cv2.LUT(boosted, _vlog_lut(round(warm, 2)))
    vig = _vlog_vignette(w, h, 0.08)
    return np.clip(graded.astype(np.float32) * vig, 0, 255).astype(np.uint8)


# ---------------------------------------------------------------------------
# 1. Vlog: Tall Gold Serif Place Name Behind Subject (`vl_gold_place_title`)
# ---------------------------------------------------------------------------
def render_vl_gold_place_title(
    frame_bgr: np.ndarray, progress: float, frame_idx: int, event: Any, ctx: EffectRenderContext
) -> np.ndarray:
    """Ultra-tall squeezed theme-adaptive Bodoni Moda serif blinking on cleanly behind the subject & wiping out."""
    from app.core.adaptive_style_engine import compute_face_safe_layout, resolve_adaptive_style

    h, w = frame_bgr.shape[:2]
    p = event.parameters or {}
    raw_place = " ".join(str(p.get("place_name", "SINGAPORE")).strip().upper().split())
    # Keep to 1-2 crisp words (<= 11 chars) so vertical serif letters never collapse horizontally!
    if len(raw_place) > 11:
        words = raw_place.split()
        place = words[0][:11]
    else:
        place = raw_place or "DESTINATION"
    from app.core.color_palettes import get_active_studio_palette

    ad = resolve_adaptive_style(frame_bgr, event, ctx, default_accent_hex="#f6b808")
    gold_rgba = (
        hex_to_rgba(ad.accent_hex, 255)
        if get_active_studio_palette() is not None
        else (
            hex_to_rgba(str(p.get("gold_hex") or "#f6b808"), 255)
            if ad.visual_style_mode == "vlog_cinematic"
            else hex_to_rgba(ad.accent_hex, 255)
        )
    )
    # On bright white walls, deepen pale gold slightly into rich burnished ink/accent for crisp readability
    if ad.is_light_bg and gold_rgba[0] > 210 and gold_rgba[1] > 180:
        gold_rgba = ad.text_on_video_rgba
    gold_bgr = (gold_rgba[2], gold_rgba[1], gold_rgba[0])
    behind = bool(p.get("behind_subject", True))
    exit_mode = str(p.get("exit_mode", "wipe"))

    out = apply_vlog_warm_film_grade(frame_bgr, warm=0.75, sat=1.20)
    dur = max(0.3, float(event.end_sec - event.start_sec))
    local_f = int(round(progress * dur * ctx.fps))
    if local_f in (1, 3, 5):
        return out

    tel = ctx.telemetry_at(float(getattr(event, "start_sec", 0.0)))
    fbox = list(tel.face_box_norm) if (tel and tel.face_box_norm) else None
    layout = compute_face_safe_layout(w, h, fbox)

    m, _ = _glyph_mask(place, "BodoniModa.ttf", 300, axes=(500, 96), track=0.03)
    target_th = max(28, int(h * (0.24 if h > w else 0.44)))
    # Preserve legible aspect ratio (squeeze >= 0.68x): shrink height proportionally rather than crushing glyphs!
    nat_aspect = m.shape[1] / float(max(1, m.shape[0]))
    ideal_w = nat_aspect * target_th * 0.72
    max_tw = int(w * 0.88)
    if ideal_w > max_tw:
        scale_down = max_tw / float(max(1.0, ideal_w))
        th = max(26, int(round(target_th * scale_down)))
        tw = max_tw
    else:
        th = target_th
        tw = max(28, int(round(ideal_w)))
    m_res = cv2.resize(m, (tw, th), interpolation=cv2.INTER_AREA)

    x = (w - tw) // 2
    y = int(max(h * 0.075, layout.head_top_y - th * 0.74))
    alpha = m_res.astype(np.float32) / 255.0

    if behind:
        fg = compute_foreground_mask(frame_bgr, fbox)
        sub = np.zeros((th, tw), dtype=np.float32)
        y0, y1, x0, x1 = max(0, y), min(h, y + th), max(0, x), min(w, x + tw)
        if y1 > y0 and x1 > x0:
            sub[y0 - y : y1 - y, x0 - x : x1 - x] = fg[y0:y1, x0:x1].astype(np.float32) / 255.0
        alpha *= 1.0 - sub

    if progress > 0.74:
        k = (progress - 0.74) / 0.26
        if exit_mode == "wipe":
            xx = np.arange(tw, dtype=np.float32)[None, :]
            alpha *= np.clip((xx - k * 1.15 * tw + 0.10 * tw) / max(1.0, 0.10 * tw), 0.0, 1.0)
        elif exit_mode == "fade":
            alpha *= max(0.0, 1.0 - k)

    _paint_mask_bgr(out, x + 2, y + 4, alpha, (16, 18, 24), opacity=0.45)
    _paint_mask_bgr(out, x, y, alpha, gold_bgr, opacity=1.0)
    return out


# ---------------------------------------------------------------------------
# 2. Vlog: Glowing White Silhouette Flash (`vl_silhouette_flash`)
# ---------------------------------------------------------------------------
def render_vl_silhouette_flash(
    frame_bgr: np.ndarray, progress: float, _frame_idx: int, event: Any, ctx: EffectRenderContext
) -> np.ndarray:
    """Signature 4-frame glowing white person silhouette flash bridging cuts (never a full-white screen)."""
    h, w = frame_bgr.shape[:2]
    p = event.parameters or {}
    stutter = bool(p.get("stutter", False))
    out = apply_vlog_warm_film_grade(frame_bgr, warm=0.70, sat=1.18)

    # Pulse envelope peaks cleanly in the middle of the flash window
    pulse = math.sin(math.pi * _clamp01(progress))
    if stutter and int(progress * 8) % 2 == 1:
        return out
    if pulse <= 0.08:
        return out

    tel = ctx.telemetry_at(float(getattr(event, "start_sec", 0.0)))
    fbox = list(tel.face_box_norm) if (tel and tel.face_box_norm) else None
    mask = compute_foreground_mask(frame_bgr, fbox)
    if mask.max() < 30:
        return out

    # Dual-radius wide soft white outer halo + crisp solid white core
    sm = cv2.resize(mask, (max(16, w // 6), max(16, h // 6)), interpolation=cv2.INTER_AREA)
    light = cv2.addWeighted(cv2.GaussianBlur(sm, (0, 0), 4), 0.85, cv2.GaussianBlur(sm, (0, 0), 12), 0.70, 0)
    light_full = cv2.resize(light, (w, h), interpolation=cv2.INTER_LINEAR)
    dim_f = 1.0 - 0.15 * pulse
    out = np.clip(out.astype(np.float32) * dim_f, 0, 255).astype(np.uint8)
    out = cv2.add(out, cv2.cvtColor(np.clip(light_full * pulse, 0, 255).astype(np.uint8), cv2.COLOR_GRAY2BGR))
    core = cv2.GaussianBlur(mask, (0, 0), 1.5)
    _paint_mask_bgr(out, 0, 0, core, VL_WHITE_BGR, opacity=0.92 * pulse)
    return out


# ---------------------------------------------------------------------------
# 3. Vlog: Camcorder `REC •` Viewfinder Overlay (`vl_camcorder_rec`)
# ---------------------------------------------------------------------------
def render_vl_camcorder_rec(
    canvas: Image.Image, progress: float, frame_idx: int, event: Any, ctx: EffectRenderContext
) -> None:
    """Rule-of-thirds viewfinder grid, `+` reticles, corner marks, flickering REC, pulsing red dot & live timecode."""
    w, h = canvas.size
    p = event.parameters or {}
    sub_text = str(p.get("sub_label", "JUST HIT")).strip().upper()[:18]
    show_tc = bool(p.get("show_timecode", True))
    draw = ImageDraw.Draw(canvas, "RGBA")
    u = min(w, h * 16.0 / 9.0)
    fade = min(1.0, (1.0 - progress) * 8.0) if progress > 0.88 else 1.0
    if fade <= 0.02:
        return

    # Flicker-on for the first few frames, then steady
    if frame_idx % 2 == 0 or progress > 0.08:
        grid_col = (255, 255, 255, int(36 * fade))
        for gx in (w // 3, (2 * w) // 3):
            draw.rectangle((gx, 0, gx + 1, h), fill=grid_col)
        for gy in (h // 3, (2 * h) // 3):
            draw.rectangle((0, gy, w, gy + 1), fill=grid_col)

        # Left & right middle `+` reticles
        ps = max(10, int(0.014 * u))
        pt = max(2, ps // 5)
        plus_col = (255, 255, 255, int(225 * fade))
        for xf in (0.07, 0.93):
            px, py = int(xf * w), h // 2
            draw.rectangle((px - ps // 2, py - pt // 2, px + ps // 2, py + pt // 2), fill=plus_col)
            draw.rectangle((px - pt // 2, py - ps // 2, px + pt // 2, py + ps // 2), fill=plus_col)

        # Thin corner finder marks
        c = max(12, int(0.018 * u))
        ct = max(2, c // 8)
        m0 = max(10, int(0.030 * u))
        c_col = (255, 255, 255, int(195 * fade))
        for cx0, cy0, dx, dy in (
            (m0, m0, 1, 1),
            (w - m0, m0, -1, 1),
            (m0, h - m0, 1, -1),
            (w - m0, h - m0, -1, -1),
        ):
            draw.rectangle(
                (min(cx0, cx0 + dx * c), min(cy0, cy0 + dy * ct), max(cx0, cx0 + dx * c), max(cy0, cy0 + dy * ct)),
                fill=c_col,
            )
            draw.rectangle(
                (min(cx0, cx0 + dx * ct), min(cy0, cy0 + dy * c), max(cx0, cx0 + dx * ct), max(cy0, cy0 + dy * c)),
                fill=c_col,
            )

    # REC + pulsing red dot + SpaceMono live timecode (safe margin >= 10% from top & 10% from left edge)
    rx = int(w * (0.12 if h > w else 0.34))
    ry = max(int(h * 0.11), int(h * (0.13 if h > w else 0.62)))
    f_rec = _load_vl_font("InterTight.ttf", max(14, int(0.034 * u)), (800,))
    f_sub = _load_vl_font("InterTight.ttf", max(10, int(0.015 * u)), (600,))
    f_tc = _load_vl_font("SpaceMono-Bold.ttf", max(9, int(0.016 * u)))

    if sub_text:
        sub_y = max(int(h * 0.07), ry - max(16, int(0.022 * u)))
        draw.text((rx, sub_y), sub_text, font=f_sub, fill=(255, 255, 255, int(220 * fade)))
    draw.text((rx, ry), "REC", font=f_rec, fill=(255, 252, 250, int(245 * fade)))
    bb_r = draw.textbbox((0, 0), "REC", font=f_rec)
    rw, rh = bb_r[2] - bb_r[0], bb_r[3] - bb_r[1]

    dot_r = max(4, int(rh * 0.28))
    pulse = 0.50 + 0.50 * math.cos(progress * 16.0)
    dx = rx + rw + max(8, int(0.010 * u)) + dot_r
    dy = ry + int(rh * 0.58)
    draw.ellipse((dx - dot_r, dy - dot_r, dx + dot_r, dy + dot_r), fill=(225, 32, 40, int(255 * fade * pulse)))

    if show_tc:
        secs = float(getattr(event, "start_sec", 0.0)) + progress * max(0.5, float(event.end_sec - event.start_sec))
        ff = int(round((secs % 1.0) * ctx.fps)) % max(1, int(round(ctx.fps)))
        tc = f"{int(secs // 3600):02d}:{int(secs // 60) % 60:02d}:{int(secs) % 60:02d}:{ff:02d}"
        draw.text((dx + dot_r + 8, dy - int(rh * 0.30)), tc, font=f_tc, fill=(255, 255, 255, int(220 * fade)))


# ---------------------------------------------------------------------------
# 4. Vlog: Top-Left Typed Opener (`vl_typed_opener`)
# ---------------------------------------------------------------------------
def render_vl_typed_opener(
    canvas: Image.Image, progress: float, frame_idx: int, event: Any, ctx: EffectRenderContext
) -> None:
    """Top-left two-line unboxed all-caps Inter Tight title typing on letter-by-letter with blinking cursor."""
    w, h = canvas.size
    p = event.parameters or {}
    top_line = str(p.get("top_line", "ONE DAY")).strip().upper()[:22]
    bottom_line = str(p.get("bottom_line", "TWO WHEELS")).strip().upper()[:22]
    draw = ImageDraw.Draw(canvas, "RGBA")
    u = min(w, h * 16.0 / 9.0)

    x0 = int(w * 0.09)
    y0 = int(h * (0.14 if h > w else 0.22))
    max_text_w = int(w * 0.82)
    f_top = _load_vl_font("InterTight.ttf", max(12, int(0.026 * u)), (800,))
    bot_px = max(18, int(0.052 * u))
    f_bot = _load_vl_font("InterTight.ttf", bot_px, (800,))
    bb_full = draw.textbbox((0, 0), bottom_line or "A", font=f_bot)
    if (bb_full[2] - bb_full[0]) > max_text_w:
        bot_px = max(16, int(bot_px * (max_text_w / float(max(1, bb_full[2] - bb_full[0])))))
        f_bot = _load_vl_font("InterTight.ttf", bot_px, (800,))

    total_chars = max(1, len(top_line) + len(bottom_line))
    typed_n = int(round(total_chars * _clamp01(progress / 0.58)))
    show_top = top_line[: min(len(top_line), typed_n)]
    rem = max(0, typed_n - len(top_line))
    show_bot = bottom_line[: min(len(bottom_line), rem)]
    blink = (frame_idx // 3) % 2 == 0 and typed_n < total_chars

    from app.core.adaptive_style_engine import resolve_adaptive_style

    ad = resolve_adaptive_style(ctx.current_frame_bgr, event, ctx, region_y0=0.10, region_y1=0.35)
    ink = ad.text_on_video_rgba
    sh = ad.shadow_on_video_rgba

    if show_top:
        draw.text((x0 + 2, y0 + 2), show_top, font=f_top, fill=sh)
        draw.text((x0, y0), show_top, font=f_top, fill=ink)
        bb_t = draw.textbbox((0, 0), show_top, font=f_top)
        if blink and rem == 0:
            cw = max(4, (bb_t[3] - bb_t[1]) // 2)
            draw.rectangle(
                (x0 + (bb_t[2] - bb_t[0]) + 4, y0 + 2, x0 + (bb_t[2] - bb_t[0]) + 4 + cw, y0 + (bb_t[3] - bb_t[1]) + 2),
                fill=ink,
            )
        y_bot = y0 + (bb_t[3] - bb_t[1]) + max(4, int(0.008 * u))
    else:
        y_bot = y0

    if show_bot:
        draw.text((x0 + 2, y_bot + 3), show_bot, font=f_bot, fill=sh)
        draw.text((x0, y_bot), show_bot, font=f_bot, fill=ink)
        if blink:
            bb_b = draw.textbbox((0, 0), show_bot, font=f_bot)
            cw = max(6, (bb_b[3] - bb_b[1]) // 2)
            draw.rectangle(
                (
                    x0 + (bb_b[2] - bb_b[0]) + 5,
                    y_bot + 4,
                    x0 + (bb_b[2] - bb_b[0]) + 5 + cw,
                    y_bot + (bb_b[3] - bb_b[1]) + 4,
                ),
                fill=ink,
            )


# ---------------------------------------------------------------------------
# 5. Vlog: 3x3 Tile Cascade & Slide-In PiP Window (`vl_tile_cascade_pip`)
# ---------------------------------------------------------------------------
def render_vl_tile_cascade_pip(
    frame_bgr: np.ndarray, progress: float, frame_idx: int, event: Any, ctx: EffectRenderContext
) -> np.ndarray:
    """3x3 incoming mosaic tile cascade + jumping loose tile OR motion-blurred slide-in PiP corner window."""
    h, w = frame_bgr.shape[:2]
    p = event.parameters or {}
    kind = str(p.get("kind", "slide"))
    corner = str(p.get("corner", "tr"))

    base = apply_vlog_warm_film_grade(frame_bgr, warm=0.75, sat=1.18)
    # Create high-contrast B&W / stylized alternate shot tile (or zoomed detail view of incoming clip)
    zoom_crop = cv2.resize(
        base[int(h * 0.10) : int(h * 0.90), int(w * 0.10) : int(w * 0.90)],
        (w, h),
        interpolation=cv2.INTER_LINEAR,
    )
    alt_shot = cv2.cvtColor(cv2.cvtColor(zoom_crop, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
    out = base.copy()

    if kind == "tiles":
        rng = np.random.default_rng(17)
        order = rng.permutation(9)
        shown = int(np.floor(_clamp01(progress) * 9.5))
        for cell in order[:shown]:
            cx, cy = (cell % 3) * (w // 3), (cell // 3) * (h // 3)
            x2, y2 = min(w, cx + w // 3 + 1), min(h, cy + h // 3 + 1)
            out[cy:y2, cx:x2] = alt_shot[cy:y2, cx:x2]
            cv2.rectangle(out, (cx, cy), (x2 - 1, y2 - 1), (242, 240, 236), 1)
        if progress < 0.78:
            r2 = np.random.default_rng(100 + frame_idx // 2)
            s = float(r2.uniform(0.20, 0.36))
            ww, hh = int(w * s), int(h * s)
            rx, ry = int(r2.uniform(0, max(1, w - ww))), int(r2.uniform(0, max(1, h - hh)))
            out[ry : ry + hh, rx : rx + ww] = alt_shot[ry : ry + hh, rx : rx + ww]
            cv2.rectangle(out, (rx, ry), (rx + ww - 1, ry + hh - 1), (18, 194, 246), 2)
    else:
        size_f = float(p.get("size", 0.34) or 0.34)
        ww = max(32, int(w * size_f))
        hh = max(32, int(ww * (h / float(max(1, w)))))
        margin = max(10, int(0.045 * min(w, h)))
        tx = margin if "l" in corner else w - ww - margin
        ty = margin if "t" in corner else h - hh - margin
        e = 1.0 - ((1.0 - _clamp01(progress * 4.5)) ** 3)
        from_x = -ww if "l" in corner else w
        x = int(from_x + (tx - from_x) * e)
        tile = cv2.resize(zoom_crop, (ww, hh), interpolation=cv2.INTER_AREA)
        if e < 0.96:
            tile = cv2.blur(tile, (max(1, int(36 * (1.0 - e))), 1))
        x0, x1 = max(0, x), min(w, x + ww)
        if x1 > x0 and ty + hh <= h:
            out[ty : ty + hh, x0:x1] = tile[:, x0 - x : x1 - x]
            cv2.rectangle(out, (x0, ty), (x1 - 1, ty + hh - 1), (248, 244, 236), 2)
    return out


# ---------------------------------------------------------------------------
# 6. Vlog: Directional Motion-Blur Whip + Film Grade (`vl_whip_blur_cut`)
# ---------------------------------------------------------------------------
def render_vl_whip_blur_cut(
    frame_bgr: np.ndarray, progress: float, _frame_idx: int, event: Any, ctx: EffectRenderContext
) -> np.ndarray:
    """Fast directional pan/zoom motion-blur whip transition paired with Vlog Edits warm film LUT."""
    h, w = frame_bgr.shape[:2]
    p = event.parameters or {}
    direction = str(p.get("direction", "right"))
    out = apply_vlog_warm_film_grade(frame_bgr, warm=0.88, sat=1.24)

    # Peak smear centered around midpoint of the transition window
    dist_mid = abs(progress - 0.5) * 2.0
    s = math.exp(-3.2 * dist_mid)
    if s < 0.05:
        return out

    if direction == "in":
        acc = np.zeros(out.shape, dtype=np.float32)
        for z in np.linspace(1.0, 1.0 + 0.16 * s, 5):
            mat = cv2.getRotationMatrix2D((w * 0.5, h * 0.5), 0.0, float(z))
            acc += cv2.warpAffine(out, mat, (w, h), borderMode=cv2.BORDER_REFLECT)
        return np.clip(acc / 5.0, 0, 255).astype(np.uint8)

    sign = -1.0 if progress < 0.5 else 1.0
    off = 0.08 * w * s * sign
    mat = np.float32([[1.06, 0, -0.03 * w], [0, 1.06, -0.03 * h]])
    blur_len = max(1, int(0.045 * max(w, h) * s))
    if direction in ("right", "left"):
        mat[0, 2] += off * (1.0 if direction == "right" else -1.0)
        g = cv2.warpAffine(out, mat, (w, h), borderMode=cv2.BORDER_REFLECT)
        return cv2.blur(g, (blur_len, 1))
    mat[1, 2] += off * (-1.0 if direction == "up" else 1.0)
    g = cv2.warpAffine(out, mat, (w, h), borderMode=cv2.BORDER_REFLECT)
    return cv2.blur(g, (1, blur_len))


VLOG_FRAME_RENDERERS: dict[str, Any] = {
    "vl_gold_place_title": render_vl_gold_place_title,
    "vl_silhouette_flash": render_vl_silhouette_flash,
    "vl_tile_cascade_pip": render_vl_tile_cascade_pip,
    "vl_whip_blur_cut": render_vl_whip_blur_cut,
}

VLOG_OVERLAY_RENDERERS: dict[str, Any] = {
    "vl_camcorder_rec": render_vl_camcorder_rec,
    "vl_typed_opener": render_vl_typed_opener,
}


def dispatch_vlog_frame(
    effect_id: str,
    frame_bgr: np.ndarray,
    progress: float,
    frame_idx: int,
    event: Any,
    ctx: EffectRenderContext,
) -> np.ndarray:
    fn = VLOG_FRAME_RENDERERS.get(effect_id)
    if fn is None:
        return frame_bgr
    return fn(frame_bgr, progress, frame_idx, event, ctx)


def dispatch_vlog_overlay(
    effect_id: str,
    canvas: Image.Image,
    progress: float,
    frame_idx: int,
    event: Any,
    ctx: EffectRenderContext,
) -> None:
    fn = VLOG_OVERLAY_RENDERERS.get(effect_id)
    if fn is not None:
        fn(canvas, progress, frame_idx, event, ctx)
