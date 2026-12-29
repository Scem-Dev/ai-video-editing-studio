"""Commercial Agency Pro (`ag_*`) renderers & filmic studio color grade modeled on flagship agency reels.

Visual DNA:
- Filmic studio color grade: soft lifted matte blacks (p5~22), cool-slate shadows, creamy warm golden skin
  highlights, subtle studio vibrance, and automatic background dim during behind-head overlays.
- Sculptural kinetic hero text: crisp white serif context lines hugging giant ALL-CAPS glowing red (#E51A1A)
  impact words over the chest/lap band.
- True behind-the-head compositing: dark Google search bar with live typing, rotated diamond badges, amber-gold
  wall color swap with tilted rolling ₹ counters, curved halo text arcing around the speaker's head.
- Full-screen agency explainers: 5-slice animated golden radial wheel, smartphone POV frame zoom, and crisp
  white branded closing contact card.
"""

from __future__ import annotations

import math
from functools import lru_cache
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from app.core.render_primitives import (
    EffectRenderContext,
    alpha_composite_bgr_over_rgba,
    composite_foreground_over,
    ease_out_back,
    hex_to_rgba,
)
from app.services.visual_analysis import compute_foreground_mask

AGENCY_RED_HEX = "#E51A1A"
AGENCY_AMBER_HEX = "#F59E0B"
_ECLIPSE_FONT = Path(__file__).resolve().parent.parent / "assets" / "eclipse" / "fonts" / "InterTight.woff2"


def _clamp01(x: float) -> float:
    return max(0.0, min(1.0, float(x)))


def _ease_out_cubic(x: float) -> float:
    u = _clamp01(x)
    return 1.0 - ((1.0 - u) ** 3)


def _ease_out_expo(x: float) -> float:
    u = _clamp01(x)
    return 1.0 if u >= 1.0 else 1.0 - math.pow(2.0, -10.0 * u)


@lru_cache(maxsize=128)
def _load_agency_font(role: str, size: int, has_unicode: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    px = max(10, int(size))
    if has_unicode:
        for fp in ("C:/Windows/Fonts/seguibl.ttf", "C:/Windows/Fonts/NirmalaB.ttf", "C:/Windows/Fonts/segoeuib.ttf"):
            try:
                return ImageFont.truetype(fp, px)
            except Exception:  # noqa: BLE001
                continue
    if role == "hero_bold":
        if _ECLIPSE_FONT.is_file():
            try:
                f = ImageFont.truetype(str(_ECLIPSE_FONT), px)
                try:
                    f.set_variation_by_axes([850])
                except Exception:  # noqa: BLE001
                    pass
                return f
            except Exception:  # noqa: BLE001
                pass
        cands = ("C:/Windows/Fonts/impact.ttf", "C:/Windows/Fonts/segoeuib.ttf", "C:/Windows/Fonts/arialbd.ttf")
    elif role == "serif_bold":
        cands = ("C:/Windows/Fonts/georgiab.ttf", "C:/Windows/Fonts/timesbd.ttf", "C:/Windows/Fonts/segoeuib.ttf")
    elif role == "script":
        cands = ("C:/Windows/Fonts/SCRIPTBL.TTF", "C:/Windows/Fonts/georgiai.ttf", "C:/Windows/Fonts/segoeuii.ttf")
    elif role == "clean_reg":
        cands = ("C:/Windows/Fonts/segoeui.ttf", "C:/Windows/Fonts/arial.ttf")
    else:
        cands = ("C:/Windows/Fonts/segoeuib.ttf", "C:/Windows/Fonts/arialbd.ttf")
    for fp in cands:
        try:
            return ImageFont.truetype(fp, px)
        except Exception:  # noqa: BLE001
            continue
    return ImageFont.load_default()


def _fit_agency_font(
    draw: ImageDraw.ImageDraw,
    text: str,
    max_w: float,
    target_px: int,
    role: str = "hero_bold",
    min_px: int = 12,
) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    has_uni = any(ord(c) > 127 for c in text)
    px = max(min_px, int(target_px))
    while px > min_px:
        f = _load_agency_font(role, px, has_unicode=has_uni)
        bb = draw.textbbox((0, 0), text, font=f)
        if (bb[2] - bb[0]) <= max_w:
            return f
        px = max(min_px, int(px * 0.88))
    return _load_agency_font(role, min_px, has_unicode=has_uni)


# ---------------------------------------------------------------------------
# Filmic Commercial Agency Color Grade (Soft Matte Blacks + Cool Shadow / Warm Skin Split)
# ---------------------------------------------------------------------------
@lru_cache(maxsize=4)
def _build_agency_luts() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Precompute fast 256-entry BGR LUTs matching commercial agency warm skin / cool shadow split tone."""
    x = np.linspace(0.0, 1.0, 256, dtype=np.float32)
    # Soft matte lift (0 -> ~10) + crisp filmic S-curve + clean highlight protection (never tints pure white walls!)
    scurve = x * x * (3.0 - 2.0 * x)
    base = 0.036 + 0.935 * (0.34 * scurve + 0.66 * x)
    sh_w = np.clip(1.0 - x * 2.4, 0.0, 1.0)
    # Midtone-skin warmth window (peaks 0.30..0.76, rolls off smoothly to 0 on bright white walls >= 0.88!)
    mid_warm = np.clip((x - 0.22) / 0.25, 0.0, 1.0) * np.clip((0.92 - x) / 0.20, 0.0, 1.0)
    # Cool slate shadows + golden commercial skin midtones (BGR order)
    b = np.clip((base + 0.022 * sh_w - 0.036 * mid_warm) * 255.0, 0, 255).astype(np.uint8)
    g = np.clip((base + 0.002 * sh_w + 0.008 * mid_warm) * 255.0, 0, 255).astype(np.uint8)
    r = np.clip((base - 0.014 * sh_w + 0.034 * mid_warm) * 255.0, 0, 255).astype(np.uint8)
    return b, g, r


@lru_cache(maxsize=4)
def _build_agency_lut_3ch() -> np.ndarray:
    """Precompute single 3-channel (1, 256, 3) uint8 BGR LUT for single-pass C++ `cv2.LUT`."""
    b, g, r = _build_agency_luts()
    return np.stack([b, g, r], axis=1).reshape(1, 256, 3)


_AGENCY_VIBRANCE_LUT: np.ndarray = np.clip(
    np.arange(256, dtype=np.float32) * (1.0 + 0.13 * (1.0 - np.arange(256, dtype=np.float32) / 255.0)),
    0.0,
    255.0,
).astype(np.uint8)


@lru_cache(maxsize=8)
def _agency_studio_vignette_u8(w: int, h: int) -> np.ndarray:
    """Precomputed uint8 commercial studio radial vignette for vectorized `cv2.multiply` (zero float32 alloc)."""
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    nx = (xx / float(max(1, w))) * 2.0 - 1.0
    ny = (yy / float(max(1, h))) * 2.0 - 1.0
    r2 = nx * nx + ny * ny
    vig = np.clip(1.0 - 0.11 * (r2**1.35), 0.78, 1.0)
    vig_u8 = np.clip(vig * 255.0 + 0.5, 0, 255).astype(np.uint8)
    return cv2.merge([vig_u8, vig_u8, vig_u8])


def apply_agency_color_grade(frame_bgr: np.ndarray, strength: float = 0.78) -> np.ndarray:
    """Commercial studio color grade: warm skin midtones, cool shadows, +12% vibrance, micro-clarity & soft vignette."""
    h, w = frame_bgr.shape[:2]
    # 1. Single-pass 3-channel C++ SIMD LUT (replaces 3 sliced LUT calls)
    graded = cv2.LUT(frame_bgr, _build_agency_lut_3ch())

    # 2. Pure uint8 LUT vibrance boost on HSV S-channel (zero float32 allocation, mathematically identical!)
    hsv = cv2.cvtColor(graded, cv2.COLOR_BGR2HSV)
    hsv[:, :, 1] = cv2.LUT(hsv[:, :, 1], _AGENCY_VIBRANCE_LUT)
    graded = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)

    # 3. Subtle studio micro-clarity sharpening + vectorized uint8 edge vignette
    blur = cv2.GaussianBlur(graded, (0, 0), sigmaX=1.2)
    sharp = cv2.addWeighted(graded, 1.14, blur, -0.14, 0)
    polished = cv2.multiply(sharp, _agency_studio_vignette_u8(w, h), scale=1.0 / 255.0)

    k = _clamp01(strength)
    if k >= 0.99:
        return polished
    return cv2.addWeighted(polished, k, frame_bgr, 1.0 - k, 0.0)


def _dim_background_subtle(frame_bgr: np.ndarray, dim_factor: float = 0.80) -> np.ndarray:
    """Subtle studio dim (~15-20%) behind floating graphics so red/white cards pop cleanly."""
    return np.clip(frame_bgr.astype(np.float32) * dim_factor, 0, 255).astype(np.uint8)


def _estimate_agency_head(
    ctx: EffectRenderContext, event: Any, w: int, h: int
) -> tuple[float, float, float, list[float] | None]:
    tel = ctx.telemetry_at(float(getattr(event, "start_sec", 0.0)))
    if tel and tel.face_box_norm:
        fx, fy, fw, fh = tel.face_box_norm
        return (fx + 0.5 * fw) * w, (fy + 0.45 * fh) * h, max(fw * w, fh * h) * 0.60, list(tel.face_box_norm)
    if h > w:
        return w * 0.50, h * 0.36, w * 0.22, None
    return w * 0.50, h * 0.38, h * 0.22, None


def _draw_glowing_text(
    canvas: Image.Image,
    x: float,
    y: float,
    text: str,
    font: ImageFont.FreeTypeFont | ImageFont.ImageFont,
    fill_rgba: tuple[int, int, int, int],
    glow_rgba: tuple[int, int, int, int],
    *,
    glow_radius: int = 8,
    shadow: bool = True,
) -> None:
    """Draw crisp agency hero text with soft colored neon outer bloom + dark drop shadow."""
    if not text:
        return
    pad = max(12, glow_radius * 3)
    tmp_draw = ImageDraw.Draw(canvas, "RGBA")
    bb = tmp_draw.textbbox((0, 0), text, font=font)
    tw = max(4, bb[2] - bb[0])
    th = max(4, bb[3] - bb[1])
    patch = Image.new("RGBA", (tw + pad * 2, th + pad * 2), (0, 0, 0, 0))
    pd = ImageDraw.Draw(patch, "RGBA")
    ox = pad - bb[0]
    oy = pad - bb[1]
    pd.text((ox, oy), text, font=font, fill=glow_rgba)
    glow_img = patch.filter(ImageFilter.GaussianBlur(radius=max(2, glow_radius)))
    px = int(round(x - ox))
    py = int(round(y - oy))
    canvas.alpha_composite(glow_img, (px, py))

    draw = ImageDraw.Draw(canvas, "RGBA")
    if shadow:
        draw.text((x + 3, y + 4), text, font=font, fill=(0, 0, 0, 175))
    draw.text((x, y), text, font=font, fill=fill_rgba)


def _draw_3d_y_emblem(
    draw: ImageDraw.ImageDraw, cx: float, cy: float, r: float, red_rgba: tuple[int, int, int, int]
) -> None:
    """Crisp faceted 3D geometric cube-Y agency emblem (glossy red top/left/right facets)."""
    r_dark = (max(0, red_rgba[0] - 58), max(0, red_rgba[1] - 10), max(0, red_rgba[2] - 10), 255)
    r_mid = (red_rgba[0], red_rgba[1], red_rgba[2], 255)
    r_hi = (min(255, red_rgba[0] + 38), min(255, red_rgba[1] + 45), min(255, red_rgba[2] + 35), 255)
    # 3 symmetric arms forming a bold 3D Y-prism
    arms = [
        # Top-left arm
        [(cx, cy), (cx - r * 0.82, cy - r * 0.48), (cx - r * 0.48, cy - r * 0.84), (cx, cy - r * 0.36)],
        # Top-right arm
        [(cx, cy), (cx, cy - r * 0.36), (cx + r * 0.48, cy - r * 0.84), (cx + r * 0.82, cy - r * 0.48)],
        # Bottom stem left + right facets
        [(cx, cy), (cx - r * 0.30, cy + r * 0.16), (cx - r * 0.30, cy + r * 0.92), (cx, cy + r * 0.78)],
        [(cx, cy), (cx + r * 0.30, cy + r * 0.16), (cx + r * 0.30, cy + r * 0.92), (cx, cy + r * 0.78)],
    ]
    colors = (r_hi, r_mid, r_mid, r_dark)
    for poly, col in zip(arms, colors, strict=True):
        draw.polygon(poly, fill=col, outline=(255, 255, 255, 190))


# ---------------------------------------------------------------------------
# 1. Agency: Glowing Red Hero Kinetic Text (`ag_hero_kinetic_text`)
# ---------------------------------------------------------------------------
def render_ag_hero_kinetic_text(
    canvas: Image.Image, progress: float, _frame_idx: int, event: Any, ctx: EffectRenderContext
) -> None:
    """Sculptural chest-band agency typography: white serif top/bottom context + giant glowing red hero word."""
    w, h = canvas.size
    p = event.parameters or {}
    from app.core.color_palettes import resolve_active_accent_hex

    red = hex_to_rgba(resolve_active_accent_hex(str(p.get("accent_hex") or AGENCY_RED_HEX)), 255)
    top_line = str(p.get("top_line", "HELLO")).strip()
    hero_word = str(p.get("hero_word", "BUSINESS")).strip().upper()
    bottom_line = str(p.get("bottom_line", "OWNERS")).strip()

    enter = ease_out_back(_clamp01(progress * 4.2))
    out_alpha = _clamp01((1.0 - progress) * 7.5) if progress > 0.86 else 1.0
    if out_alpha <= 0.02:
        return

    base_dim = min(w, h)
    draw = ImageDraw.Draw(canvas, "RGBA")
    from app.core.adaptive_style_engine import compute_face_safe_layout, resolve_adaptive_style

    tel = ctx.telemetry_at(float(getattr(event, "start_sec", 0.0)))
    fbox = list(tel.face_box_norm) if (tel and tel.face_box_norm) else None
    layout = compute_face_safe_layout(w, h, fbox)
    ad = resolve_adaptive_style(ctx.current_frame_bgr, event, ctx, region_y0=0.06, region_y1=0.38)
    red = hex_to_rgba(ad.accent_hex, 255)
    # On bright walls, ensure hero accent has punchy contrast (deepen very pale yellow/white)
    if ad.is_light_bg and (0.299 * red[0] + 0.587 * red[1] + 0.114 * red[2]) > 188.0:
        red = (max(0, int(red[0] * 0.72)), max(0, int(red[1] * 0.65)), max(0, int(red[2] * 0.55)), 255)
    cx = w * 0.50

    f_hero = _fit_agency_font(draw, hero_word or "HERO", w * 0.86, int(base_dim * 0.132), role="hero_bold", min_px=20)
    bb_h = draw.textbbox((0, 0), hero_word or "HERO", font=f_hero)
    hw, hh = bb_h[2] - bb_h[0], bb_h[3] - bb_h[1]

    if h > w and fbox is not None:
        # Place sculptural 3-line kinetic typography cleanly in open upper wall space above speaker's hairline!
        safe_cy = max(h * 0.145, min(h * 0.23, layout.head_top_y - hh * 0.95))
        center_y = safe_cy + (1.0 - enter) * (base_dim * 0.035)
    else:
        center_y = h * (0.20 if h > w else 0.58) + (1.0 - enter) * (base_dim * 0.04)

    f_ctx_top = _fit_agency_font(draw, top_line or " ", w * 0.78, int(base_dim * 0.068), role="serif_bold", min_px=13)
    f_ctx_bot = _fit_agency_font(
        draw, bottom_line or " ", w * 0.78, int(base_dim * 0.062), role="serif_bold", min_px=13
    )

    ctx_ink = (
        ad.text_on_video_rgba[0],
        ad.text_on_video_rgba[1],
        ad.text_on_video_rgba[2],
        int(255 * out_alpha),
    )
    ctx_sh = (
        ad.shadow_on_video_rgba[0],
        ad.shadow_on_video_rgba[1],
        ad.shadow_on_video_rgba[2],
        int(ad.shadow_on_video_rgba[3] * out_alpha),
    )

    # Compute exact visual heights so top_line, hero_word, and bottom_line NEVER overlap each other!
    v_gap = max(10, int(hh * 0.16))
    hero_top = center_y - hh * 0.50
    hero_bot = center_y + hh * 0.50

    # Top contrast-safe serif context line cleanly above hero_word
    if top_line:
        bb_t = draw.textbbox((0, 0), top_line, font=f_ctx_top)
        tw_t, th_t = bb_t[2] - bb_t[0], bb_t[3] - bb_t[1]
        tx = cx - tw_t * 0.5 - (hw * 0.08 if bottom_line else 0.0) - bb_t[0]
        ty = hero_top - v_gap - th_t - bb_t[1]
        draw.text((tx + 2, ty + 3), top_line, font=f_ctx_top, fill=ctx_sh)
        draw.text((tx, ty), top_line, font=f_ctx_top, fill=ctx_ink)

    # Giant glowing theme-adaptive hero word
    if hero_word:
        hx = cx - hw * 0.5 - bb_h[0]
        hy = hero_top - bb_h[1]
        _draw_glowing_text(
            canvas,
            hx,
            hy,
            hero_word,
            f_hero,
            (red[0], red[1], red[2], int(255 * out_alpha)),
            (red[0], min(255, red[1] + 25), min(255, red[2] + 20), int(215 * out_alpha)),
            glow_radius=max(5, int(base_dim * 0.018)),
            shadow=True,
        )

    # Bottom contrast-safe serif context line cleanly below hero_word
    if bottom_line:
        bb_b = draw.textbbox((0, 0), bottom_line, font=f_ctx_bot)
        tw_b = bb_b[2] - bb_b[0]
        bx = cx - tw_b * 0.5 + hw * 0.06 - bb_b[0]
        by = hero_bot + v_gap - bb_b[1]
        draw = ImageDraw.Draw(canvas, "RGBA")
        draw.text((bx + 2, by + 3), bottom_line, font=f_ctx_bot, fill=ctx_sh)
        draw.text((bx, by), bottom_line, font=f_ctx_bot, fill=ctx_ink)


# ---------------------------------------------------------------------------
# 2. Agency: Behind-Head Dark Google Search Bar (`ag_behind_head_google`)
# ---------------------------------------------------------------------------
def render_ag_behind_head_google(
    frame_bgr: np.ndarray, progress: float, _frame_idx: int, event: Any, ctx: EffectRenderContext
) -> np.ndarray:
    """Dark rounded Google search card BEHIND the speaker's head with live letter-by-letter typing."""
    h, w = frame_bgr.shape[:2]
    p = event.parameters or {}
    engine_title = str(p.get("title", "Google")).strip() or "Google"
    raw_query = str(p.get("query") or "").strip()
    # Never show unrelated hardcoded "SOCIAL MEDIA TEAM" placeholder — derive live query from beat/transcript!
    if not raw_query or raw_query.upper() in ("SOCIAL MEDIA TEAM", "SOCIAL MEDIA MARKETING"):
        derived = ""
        if ctx.stitched_transcript and getattr(ctx.stitched_transcript, "clips", None):
            t0 = float(getattr(event, "start_sec", 0.0))
            t1 = float(getattr(event, "end_sec", t0 + 2.5))
            segs = [
                str(getattr(s, "english_text", "") or getattr(s, "original_text", "")).strip()
                for cl in ctx.stitched_transcript.clips
                for s in (getattr(cl, "translated_segments", None) or [])
                if float(getattr(s, "end_sec", 0.0)) >= t0 and float(getattr(s, "start_sec", 0.0)) <= t1
            ]
            joined = " ".join(p for p in segs if p).strip()
            if joined:
                derived = " ".join(joined.split()[:5])
        raw_query = derived or (engine_title if engine_title.lower() != "google" else "HOW TO START RIGHT")
    query = raw_query.upper()[:28]

    head_cx, head_cy, head_r, fbox = _estimate_agency_head(ctx, event, w, h)
    base_dim = min(w, h)
    enter = ease_out_back(_clamp01(progress * 4.0))

    # Dim wall subtly behind speaker
    bg = _dim_background_subtle(frame_bgr, 0.86)
    back_canvas = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(back_canvas, "RGBA")

    cw = int(w * (0.90 if h > w else 0.62) * (0.72 + 0.28 * enter))
    ch = int(max(62, h * (0.20 if h > w else 0.32)) * (0.72 + 0.28 * enter))
    x1 = int(round((w - cw) * 0.5))
    y1 = int(round(max(h * 0.06, min(head_cy - head_r * 0.35 - ch * 0.5, h * 0.14))))
    x2, y2 = x1 + cw, y1 + ch
    rad = max(10, int(ch * 0.10))

    # Soft drop shadow + dark charcoal card
    sh = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    ImageDraw.Draw(sh, "RGBA").rounded_rectangle((x1 + 4, y1 + 8, x2 + 4, y2 + 8), radius=rad, fill=(0, 0, 0, 145))
    sh = sh.filter(ImageFilter.GaussianBlur(radius=max(6, int(base_dim * 0.018))))
    back_canvas.alpha_composite(sh)
    draw = ImageDraw.Draw(back_canvas, "RGBA")
    draw.rounded_rectangle(
        (x1, y1, x2, y2),
        radius=rad,
        fill=(44, 44, 48, 245),
        outline=(210, 214, 220, 215),
        width=max(2, int(base_dim * 0.004)),
    )

    # Clean "Google" header
    f_g = _fit_agency_font(draw, engine_title, cw * 0.6, int(ch * 0.26), role="clean_reg", min_px=14)
    bb_g = draw.textbbox((0, 0), engine_title, font=f_g)
    draw.text((w * 0.5 - (bb_g[2] - bb_g[0]) * 0.5, y1 + ch * 0.16), engine_title, font=f_g, fill=(248, 248, 250, 255))

    # Bright white search bar pill
    pad_x = max(12, int(cw * 0.06))
    pill_h = max(24, int(ch * 0.24))
    py1 = y1 + int(ch * 0.56)
    py2 = py1 + pill_h
    draw.rounded_rectangle((x1 + pad_x, py1, x2 - pad_x, py2), radius=pill_h // 2, fill=(252, 252, 254, 255))

    # Progressive letter-by-letter typing (completes cleanly by progress ~0.40 so full query is always readable!)
    type_p = _clamp01((progress - 0.04) / 0.34)
    n_chars = max(1, int(round(len(query) * type_p)))
    shown = f"+  {query[:n_chars]}"
    if progress < 0.78 and int(progress * 14) % 2 == 0:
        shown += "|"
    f_q = _fit_agency_font(
        draw, f"+  {query}   AI Mode", (cw - pad_x * 2) * 0.80, int(pill_h * 0.54), role="clean_reg", min_px=10
    )
    bb_q = draw.textbbox((0, 0), shown, font=f_q)
    draw.text(
        (x1 + pad_x + max(10, int(pill_h * 0.35)), py1 + (pill_h - (bb_q[3] - bb_q[1])) * 0.44),
        shown,
        font=f_q,
        fill=(32, 34, 40, 255),
    )

    # Right-side "AI Mode" badge inside pill
    f_ai = _load_agency_font("clean_reg", max(9, int(pill_h * 0.38)))
    ai_lbl = "AI Mode"
    bb_ai = draw.textbbox((0, 0), ai_lbl, font=f_ai)
    draw.text(
        (
            x2 - pad_x - (bb_ai[2] - bb_ai[0]) - max(10, int(pill_h * 0.38)),
            py1 + (pill_h - (bb_ai[3] - bb_ai[1])) * 0.44,
        ),
        ai_lbl,
        font=f_ai,
        fill=(80, 84, 96, 220),
    )

    room_with_card = alpha_composite_bgr_over_rgba(bg, back_canvas)
    fg_mask = compute_foreground_mask(frame_bgr, fbox)
    return composite_foreground_over(room_with_card, frame_bgr, fg_mask)


# ---------------------------------------------------------------------------
# 3. Agency: Behind-Head Floating Diamond Badges (`ag_behind_head_badges`)
# ---------------------------------------------------------------------------
def _format_diamond_lines(raw: str) -> list[str]:
    """Format a badge label into 1 or 2 crisp whole-word lines (never chopping mid-word!)."""
    cleaned = " ".join(str(raw or "BRAND").strip().upper().replace("-", " ").split())
    if not cleaned:
        return ["BRAND"]
    words = cleaned.split()
    if len(words) == 1:
        return [words[0][:9]]
    if len(cleaned) <= 8:
        return [cleaned]
    # Split cleanly into 2 balanced short lines
    if len(words) == 2:
        return [words[0][:9], words[1][:9]]
    # 3+ words (e.g. "STEP BY STEP" -> "STEP BY" / "STEP")
    line1 = f"{words[0]} {words[1]}"
    if len(line1) <= 9:
        return [line1, words[2][:9]]
    return [words[0][:9], words[1][:9]]


def _draw_diamond_badge(
    canvas: Image.Image,
    cx: float,
    cy: float,
    radius: float,
    fill_rgba: tuple[int, int, int, int],
    label: str,
    icon_kind: str,
) -> None:
    if radius < 8:
        return
    draw = ImageDraw.Draw(canvas, "RGBA")
    pts = [(cx, cy - radius), (cx + radius, cy), (cx, cy + radius), (cx - radius, cy)]
    # Auto-pick high-contrast ink based on diamond fill brightness (dark charcoal on bright gold/yellow!)
    fill_luma = 0.299 * fill_rgba[0] + 0.587 * fill_rgba[1] + 0.114 * fill_rgba[2]
    ink_rgba = (15, 23, 42, 252) if fill_luma > 162.0 else (255, 255, 255, 255)
    trim_rgba = (15, 23, 42, 180) if fill_luma > 162.0 else (255, 255, 255, 225)

    # Drop shadow
    sh_pts = [(px + 3, py + 5) for px, py in pts]
    draw.polygon(sh_pts, fill=(0, 0, 0, 125))
    draw.polygon(pts, fill=fill_rgba, outline=trim_rgba)
    # Inner hairline diamond
    ir = radius * 0.84
    ipts = [(cx, cy - ir), (cx + ir, cy), (cx, cy + ir), (cx - ir, cy)]
    draw.line([*ipts, ipts[0]], fill=trim_rgba, width=max(1, int(radius * 0.045)))

    if icon_kind == "building":
        bw = radius * 0.54
        bh = radius * 0.60
        draw.rectangle(
            (cx - bw * 0.5, cy - bh * 0.45, cx + bw * 0.5, cy + bh * 0.45),
            outline=ink_rgba,
            width=max(1, int(radius * 0.05)),
        )
        for row in range(3):
            for col in range(2):
                wx = cx - bw * 0.28 + col * bw * 0.36
                wy = cy - bh * 0.30 + row * bh * 0.24
                draw.rectangle((wx, wy, wx + bw * 0.18, wy + bh * 0.14), fill=ink_rgba)
    else:
        lines = _format_diamond_lines(label)
        # Strict inner inscribed width so zero characters ever touch or clip the diamond border!
        max_w = radius * (1.06 if len(lines) == 1 else 0.96)
        target_px = max(10, int(radius * (0.33 if len(lines) == 1 else 0.26)))
        longest = max(lines, key=len)
        f = _fit_agency_font(draw, longest, max_w, target_px, role="hero_bold", min_px=9)
        line_heights = []
        line_widths = []
        for ln in lines:
            bb = draw.textbbox((0, 0), ln, font=f)
            line_widths.append(bb[2] - bb[0])
            line_heights.append(bb[3] - bb[1])
        gap = max(2, int(radius * 0.05))
        total_h = sum(line_heights) + gap * (len(lines) - 1)
        cur_y = cy - total_h * 0.52
        for ln, lw, lh in zip(lines, line_widths, line_heights, strict=True):
            bb = draw.textbbox((0, 0), ln, font=f)
            draw.text((cx - lw * 0.5 - bb[0], cur_y - bb[1]), ln, font=f, fill=ink_rgba)
            cur_y += lh + gap


def render_ag_behind_head_badges(
    frame_bgr: np.ndarray, progress: float, _frame_idx: int, event: Any, ctx: EffectRenderContext
) -> np.ndarray:
    """Two rotated glowing theme-adaptive diamond badges popping cleanly behind the speaker's upper headspace."""
    h, w = frame_bgr.shape[:2]
    p = event.parameters or {}
    left_label = str(p.get("left_label", "BRAND")).strip().upper()[:22]
    right_label = str(p.get("right_label", "GROWTH")).strip().upper()[:22]

    head_cx, head_cy, head_r, fbox = _estimate_agency_head(ctx, event, w, h)
    base_dim = min(w, h)

    # Subtle studio dim behind speaker so diamonds pop
    bg = _dim_background_subtle(frame_bgr, 0.82)
    back_canvas = Image.new("RGBA", (w, h), (0, 0, 0, 0))

    p_left = ease_out_back(_clamp01(progress * 3.8))
    from app.core.adaptive_style_engine import compute_face_safe_layout, resolve_adaptive_style

    ad = resolve_adaptive_style(frame_bgr, event, ctx)
    layout = compute_face_safe_layout(w, h, fbox)
    badge_primary = hex_to_rgba(ad.accent_hex, 255)
    badge_secondary = hex_to_rgba(ad.secondary_hex, 255)

    p_right = ease_out_back(_clamp01((progress - 0.24) * 3.8))
    rad = base_dim * (0.145 if h > w else 0.150)
    float_y = math.sin(progress * math.pi * 2.0) * (base_dim * 0.010)
    # Place clearly in open upper wall space above shoulders/ears so badges never crowd the face!
    safe_badge_y = max(rad * 1.22, min(layout.flank_y, layout.head_top_y + rad * 0.05))

    if p_left > 0.02:
        lx = max(rad * 1.18, min(layout.left_flank_x, w * 0.28 if h > w else w * 0.34))
        ly = max(rad * 1.18, safe_badge_y + float_y)
        _draw_diamond_badge(back_canvas, lx, ly, rad * p_left, badge_primary, left_label, "text")

    if p_right > 0.02:
        rx = min(w - rad * 1.18, max(layout.right_flank_x, w * 0.72 if h > w else w * 0.66))
        ry = max(rad * 1.18, safe_badge_y - float_y)
        _draw_diamond_badge(back_canvas, rx, ry, rad * p_right, badge_secondary, right_label, "text")

    room_with_badges = alpha_composite_bgr_over_rgba(bg, back_canvas)
    fg_mask = compute_foreground_mask(frame_bgr, fbox)
    return composite_foreground_over(room_with_badges, frame_bgr, fg_mask)


# ---------------------------------------------------------------------------
# 4. Agency: Amber Wall Swap + Rolling ₹ Price Counters (`ag_bg_swap_price_counters`)
# ---------------------------------------------------------------------------
@lru_cache(maxsize=8)
def _amber_studio_wall_bgr(width: int, height: int, hex_col: str) -> np.ndarray:
    rgba = hex_to_rgba(hex_col, 255)
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    dist = np.sqrt(
        ((xx - width * 0.5) / max(1.0, width * 0.65)) ** 2 + ((yy - height * 0.35) / max(1.0, height * 0.65)) ** 2
    )
    vign = np.clip(1.06 - 0.24 * dist, 0.72, 1.06)
    out = np.empty((height, width, 3), dtype=np.uint8)
    out[:, :, 0] = np.clip(rgba[2] * vign, 0, 255).astype(np.uint8)
    out[:, :, 1] = np.clip(rgba[1] * vign, 0, 255).astype(np.uint8)
    out[:, :, 2] = np.clip(rgba[0] * vign, 0, 255).astype(np.uint8)
    return out


def _draw_tilted_price_pill(
    canvas: Image.Image,
    cx: float,
    cy: float,
    pw: int,
    ph: int,
    text: str,
    angle_deg: float,
    red_rgba: tuple[int, int, int, int],
) -> None:
    if pw < 16 or ph < 12:
        return
    pad = max(18, ph // 2)
    box = Image.new("RGBA", (pw + pad * 2, ph + pad * 2), (0, 0, 0, 0))
    bd = ImageDraw.Draw(box, "RGBA")
    rad = max(8, ph // 4)
    # Dark metallic charcoal pill + shadow
    bd.rounded_rectangle((pad + 3, pad + 5, pad + pw + 3, pad + ph + 5), radius=rad, fill=(0, 0, 0, 145))
    bd.rounded_rectangle(
        (pad, pad, pad + pw, pad + ph),
        radius=rad,
        fill=(64, 64, 68, 245),
        outline=(120, 120, 128, 220),
        width=2,
    )
    f = _fit_agency_font(bd, text, pw * 0.86, int(ph * 0.62), role="hero_bold", min_px=12)
    bb = bd.textbbox((0, 0), text, font=f)
    tx = pad + (pw - (bb[2] - bb[0])) * 0.5
    ty = pad + (ph - (bb[3] - bb[1])) * 0.42
    _draw_glowing_text(
        box,
        tx,
        ty,
        text,
        f,
        red_rgba,
        (red_rgba[0], min(255, red_rgba[1] + 25), min(255, red_rgba[2] + 20), 210),
        glow_radius=max(3, ph // 10),
        shadow=True,
    )
    rot = box.rotate(-angle_deg, resample=Image.Resampling.BICUBIC, expand=True)
    canvas.alpha_composite(rot, (int(round(cx - rot.width * 0.5)), int(round(cy - rot.height * 0.5))))


def render_ag_bg_swap_price_counters(
    frame_bgr: np.ndarray, progress: float, _frame_idx: int, event: Any, ctx: EffectRenderContext
) -> np.ndarray:
    """Theme-customized studio wall swap behind real-color speaker + face-safe tilted rolling ₹ counter pills."""
    from app.core.adaptive_style_engine import compute_face_safe_layout, resolve_adaptive_style

    h, w = frame_bgr.shape[:2]
    p = event.parameters or {}
    from app.core.color_palettes import get_active_studio_palette

    ad = resolve_adaptive_style(frame_bgr, event, ctx, default_accent_hex=AGENCY_RED_HEX)
    wall_hex = (
        ad.wall_swap_hex
        if (get_active_studio_palette() is not None or ad.visual_style_mode != "agency_pro")
        else str(p.get("wall_hex") or AGENCY_AMBER_HEX)
    )
    accent = hex_to_rgba(ad.accent_hex, 255)
    left_target = int(p.get("left_amount", 70000) or 70000)
    right_target = int(p.get("right_amount", 100000) or 100000)
    currency = str(p.get("currency", "₹"))

    _head_cx, _head_cy, _head_r, fbox = _estimate_agency_head(ctx, event, w, h)
    layout = compute_face_safe_layout(w, h, fbox)
    base_dim = min(w, h)

    # Smooth 0.15s transition into theme-harmonized studio wall backdrop
    swap_k = _ease_out_cubic(_clamp01(progress * 6.0))
    wall_bg = _amber_studio_wall_bgr(w, h, wall_hex)
    blended_bg = cv2.addWeighted(wall_bg, swap_k, frame_bgr, 1.0 - swap_k, 0.0)

    back_canvas = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    pw = int(base_dim * (0.40 if h > w else 0.30))
    ph = max(26, int(pw * 0.32))

    # Whip exit slide near the end
    exit_slide = ((progress - 0.85) / 0.15) ** 3 * (w * 0.35) if progress > 0.85 else 0.0

    # Place pills clearly in the open upper backdrop above head/shoulders so they're NEVER clipped behind the speaker!
    pill_y_l = max(ph * 1.15, min(layout.head_top_y - ph * 0.55, h * 0.24)) if h > w else layout.flank_y
    pill_y_r = max(ph * 1.15, min(layout.head_top_y - ph * 0.10, h * 0.29)) if h > w else layout.flank_y

    # Left counter rolls 0 -> left_target during progress 0.08..0.44
    p_l = ease_out_back(_clamp01((progress - 0.06) * 4.0))
    if p_l > 0.02:
        roll_l = _ease_out_cubic(_clamp01((progress - 0.08) / 0.34))
        val_l = int(round(left_target * roll_l))
        lx = max(pw * 0.56, layout.left_flank_x if h <= w else w * 0.27) - exit_slide
        _draw_tilted_price_pill(
            back_canvas, lx, pill_y_l, int(pw * p_l), int(ph * p_l), f"{currency}{val_l:,}", -12.0, accent
        )

    # Right counter rolls 0 -> right_target during progress 0.30..0.72
    p_r = ease_out_back(_clamp01((progress - 0.28) * 4.0))
    if p_r > 0.02:
        roll_r = _ease_out_cubic(_clamp01((progress - 0.30) / 0.34))
        val_r = int(round(right_target * roll_r))
        rx = min(w - pw * 0.56, layout.right_flank_x if h <= w else w * 0.73) + exit_slide
        _draw_tilted_price_pill(
            back_canvas, rx, pill_y_r, int(pw * p_r), int(ph * p_r), f"{currency}{val_r:,}", 12.0, accent
        )

    bg_with_pills = alpha_composite_bgr_over_rgba(blended_bg, back_canvas)
    fg_mask = compute_foreground_mask(frame_bgr, fbox)
    return composite_foreground_over(bg_with_pills, frame_bgr, fg_mask)


# ---------------------------------------------------------------------------
# 5. Agency: 5-Slice Radial Wheel Explainer (`ag_radial_wheel_explainer`)
# ---------------------------------------------------------------------------
@lru_cache(maxsize=8)
def _dark_agency_grid_bgr(width: int, height: int) -> np.ndarray:
    bg = np.full((height, width, 3), (26, 25, 25), dtype=np.uint8)
    step = max(16, int(min(width, height) * 0.055))
    for gx in range(0, width, step):
        bg[:, gx : gx + 1] = (46, 45, 45)
    for gy in range(0, height, step):
        bg[gy : gy + 1, :] = (46, 45, 45)
    return bg


def _draw_wheel_icon(draw: ImageDraw.ImageDraw, cx: float, cy: float, sz: float, idx: int, active: bool) -> None:
    col = (255, 255, 255, 255 if active else 210)
    lw = max(1, int(sz * 0.09))
    r = sz * 0.44
    if idx == 0:  # Idea bulb
        draw.ellipse((cx - r * 0.7, cy - r * 0.85, cx + r * 0.7, cy + r * 0.45), outline=col, width=lw)
        draw.rectangle((cx - r * 0.35, cy + r * 0.45, cx + r * 0.35, cy + r * 0.85), outline=col, width=lw)
    elif idx == 1:  # Script notepad + pen
        draw.rectangle((cx - r * 0.7, cy - r * 0.75, cx + r * 0.55, cy + r * 0.75), outline=col, width=lw)
        draw.line([(cx - r * 0.4, cy - r * 0.3), (cx + r * 0.25, cy - r * 0.3)], fill=col, width=lw)
        draw.line([(cx - r * 0.4, cy + r * 0.1), (cx + r * 0.25, cy + r * 0.1)], fill=col, width=lw)
    elif idx == 2:  # Production studio light
        draw.rectangle((cx - r * 0.75, cy - r * 0.65, cx + r * 0.75, cy + r * 0.15), outline=col, width=lw)
        draw.line([(cx, cy + r * 0.15), (cx, cy + r * 0.85)], fill=col, width=lw)
        draw.line([(cx - r * 0.5, cy + r * 0.85), (cx + r * 0.5, cy + r * 0.85)], fill=col, width=lw)
    elif idx == 3:  # Video editing film + cut
        draw.rectangle((cx - r * 0.78, cy - r * 0.55, cx + r * 0.78, cy + r * 0.55), outline=col, width=lw)
        draw.polygon([(cx - r * 0.2, cy - r * 0.28), (cx - r * 0.2, cy + r * 0.28), (cx + r * 0.35, cy)], fill=col)
    else:  # Social media megaphone
        draw.polygon(
            [(cx - r * 0.7, cy), (cx + r * 0.55, cy - r * 0.65), (cx + r * 0.55, cy + r * 0.65)], outline=col, width=lw
        )
        draw.line([(cx - r * 0.3, cy + r * 0.2), (cx - r * 0.3, cy + r * 0.8)], fill=col, width=lw)


def render_ag_radial_wheel_explainer(
    frame_bgr: np.ndarray, progress: float, _frame_idx: int, event: Any, ctx: EffectRenderContext
) -> np.ndarray:
    """Full-screen dark grid with animated 5-slice golden radial wheel illuminating each spoken point."""
    h, w = frame_bgr.shape[:2]
    p = event.parameters or {}
    amber = hex_to_rgba(str(p.get("wheel_hex") or "#F2A516"), 255)
    from app.core.color_palettes import resolve_active_accent_hex

    red = hex_to_rgba(resolve_active_accent_hex(str(p.get("accent_hex") or AGENCY_RED_HEX)), 255)
    raw_items = str(p.get("items", "Content|Script|Production|Editing|Social Media"))
    labels = [s.strip() for s in raw_items.replace(";", "|").split("|") if s.strip()][:5]
    while len(labels) < 5:
        labels.append(f"Step {len(labels) + 1}")

    out = _dark_agency_grid_bgr(w, h).copy()
    canvas = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(canvas, "RGBA")

    base_dim = min(w, h)
    cx, cy = w * 0.50, h * (0.48 if h > w else 0.46)
    outer_r = base_dim * (0.40 if h > w else 0.37) * ease_out_back(_clamp01(progress * 3.4))
    inner_r = outer_r * 0.42
    n_slices = 5
    sweep_step = 360.0 / n_slices
    active_idx = min(n_slices - 1, int(_clamp01((progress - 0.08) / 0.84) * n_slices))

    # Draw 5 amber pie wedges with clean dark divider gaps
    for i in range(n_slices):
        a0 = -90.0 + i * sweep_step + 2.2
        a1 = -90.0 + (i + 1) * sweep_step - 2.2
        is_lit = i <= active_idx
        fill_c = (
            min(255, amber[0] + 15) if i == active_idx else amber[0],
            min(255, amber[1] + 12) if i == active_idx else amber[1],
            amber[2],
            255 if is_lit else 175,
        )
        draw.pieslice(
            (cx - outer_r, cy - outer_r, cx + outer_r, cy + outer_r),
            start=a0,
            end=a1,
            fill=fill_c,
            outline=(255, 255, 255, 200),
            width=max(1, int(base_dim * 0.003)),
        )

        if is_lit and outer_r > 30:
            mid_ang = math.radians(-90.0 + (i + 0.5) * sweep_step)
            ic_r = (outer_r + inner_r) * 0.52
            _draw_wheel_icon(
                draw,
                cx + math.cos(mid_ang) * ic_r,
                cy + math.sin(mid_ang) * ic_r,
                (outer_r - inner_r) * 0.48,
                i,
                i == active_idx,
            )

    # Inner dark hub cutout + animated white sweep progress ring
    hub_r = inner_r * 0.98
    draw.ellipse((cx - hub_r, cy - hub_r, cx + hub_r, cy + hub_r), fill=(32, 32, 36, 255))
    arc_r = inner_r * 0.86
    arc_end = -90.0 + (active_idx + 1) * sweep_step
    draw.arc(
        (cx - arc_r, cy - arc_r, cx + arc_r, cy + arc_r),
        start=-90.0 + active_idx * sweep_step,
        end=arc_end,
        fill=(255, 255, 255, 255),
        width=max(4, int(base_dim * 0.018)),
    )

    # Center glossy 3D red agency emblem
    emb_r = inner_r * 0.52
    draw.ellipse(
        (cx - emb_r * 1.15, cy - emb_r * 1.15, cx + emb_r * 1.15, cy + emb_r * 1.15), fill=(195, 198, 204, 240)
    )
    _draw_3d_y_emblem(draw, cx, cy, emb_r * 0.88, red)

    # Active spoken service pill cleanly below wheel
    active_txt = labels[active_idx].upper()
    f_lbl = _fit_agency_font(draw, active_txt, w * 0.82, int(base_dim * 0.068), role="hero_bold", min_px=14)
    bb = draw.textbbox((0, 0), active_txt, font=f_lbl)
    tw, th = bb[2] - bb[0], bb[3] - bb[1]
    ly = min(h - th - int(h * 0.14), cy + outer_r + int(base_dim * 0.08))
    draw.rounded_rectangle(
        (cx - tw * 0.5 - 18, ly - 8, cx + tw * 0.5 + 18, ly + th + 12),
        radius=999,
        fill=(20, 20, 24, 235),
        outline=amber,
        width=2,
    )
    draw.text((cx - tw * 0.5, ly), active_txt, font=f_lbl, fill=(255, 255, 255, 255))

    return alpha_composite_bgr_over_rgba(out, canvas)


# ---------------------------------------------------------------------------
# 6. Agency: Curved Halo Text Around Head (`ag_curved_halo_text`)
# ---------------------------------------------------------------------------
def render_ag_curved_halo_text(
    frame_bgr: np.ndarray, progress: float, _frame_idx: int, event: Any, ctx: EffectRenderContext
) -> np.ndarray:
    """Theme-adaptive high-contrast text curved cleanly along a wide circular halo above the speaker's head."""
    from app.core.adaptive_style_engine import compute_face_safe_layout, resolve_adaptive_style

    h, w = frame_bgr.shape[:2]
    p = event.parameters or {}
    ad = resolve_adaptive_style(frame_bgr, event, ctx, default_accent_hex=AGENCY_RED_HEX)
    accent = hex_to_rgba(ad.accent_hex, 255)
    # On bright white walls, use deep theme ink so halo glyphs never wash out
    arc_ink = ad.text_on_video_rgba if (ad.is_light_bg and accent[0] > 185 and accent[1] > 155) else accent
    raw_arc = " ".join(str(p.get("arc_text", "COMPLETE")).strip().upper().split())
    arc_text = raw_arc[:14] if len(raw_arc) <= 14 else raw_arc[:14].rsplit(" ", 1)[0] or raw_arc[:12]
    chest_word = " ".join(str(p.get("chest_word", "")).strip().upper().split())[:14]

    head_cx, head_cy, head_r, fbox = _estimate_agency_head(ctx, event, w, h)
    layout = compute_face_safe_layout(w, h, fbox)
    base_dim = min(w, h)
    enter = _ease_out_expo(_clamp01(progress * 4.8))

    back_canvas = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    # Wide halo radius strictly outside hair silhouette so no glyphs are ever clipped or half-hidden!
    arc_r = max(head_r * 1.48, base_dim * 0.30)
    arc_cy = max(arc_r + base_dim * 0.08, head_cy - head_r * 0.06)
    f_arc = _load_agency_font("hero_bold", max(16, int(base_dim * 0.064)))

    # Place each glyph cleanly across the top crown (-152 deg to -28 deg)
    n_ch = max(1, len(arc_text))
    span_deg = min(126.0, max(54.0, n_ch * 12.2))
    start_deg = -90.0 - span_deg * 0.5
    shown_n = max(1, int(round(n_ch * _clamp01(enter * 1.35))))

    for i in range(shown_n):
        ch = arc_text[i]
        if not ch.strip():
            continue
        ang_deg = start_deg + (i / max(1, n_ch - 1)) * span_deg if n_ch > 1 else -90.0
        ang_rad = math.radians(ang_deg)
        gx = max(base_dim * 0.08, min(w - base_dim * 0.08, head_cx + math.cos(ang_rad) * arc_r))
        gy = max(base_dim * 0.09, arc_cy + math.sin(ang_rad) * arc_r)

        g_sz = max(32, int(base_dim * 0.115))
        glyph = Image.new("RGBA", (g_sz, g_sz), (0, 0, 0, 0))
        gd = ImageDraw.Draw(glyph, "RGBA")
        bb = gd.textbbox((0, 0), ch, font=f_arc)
        tx = (g_sz - (bb[2] - bb[0])) * 0.5 - bb[0]
        ty = (g_sz - (bb[3] - bb[1])) * 0.5 - bb[1]
        _draw_glowing_text(
            glyph,
            tx,
            ty,
            ch,
            f_arc,
            arc_ink,
            (accent[0], accent[1], accent[2], 145),
            glow_radius=3,
            shadow=True,
        )
        rot_glyph = glyph.rotate(-(ang_deg + 90.0), resample=Image.Resampling.BICUBIC, expand=True)
        back_canvas.alpha_composite(
            rot_glyph,
            (int(round(gx - rot_glyph.width * 0.5)), int(round(gy - rot_glyph.height * 0.5))),
        )

    bg_with_arc = alpha_composite_bgr_over_rgba(frame_bgr, back_canvas)
    fg_mask = compute_foreground_mask(frame_bgr, fbox)
    out = composite_foreground_over(bg_with_arc, frame_bgr, fg_mask)

    # Render optional punch word cleanly in open UPPER banner space (NEVER over mouth/chin or subtitles!)
    if chest_word:
        fg_canvas = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        fd = ImageDraw.Draw(fg_canvas, "RGBA")
        f_ch = _fit_agency_font(fd, chest_word, w * 0.78, int(base_dim * 0.086), role="hero_bold", min_px=18)
        bb = fd.textbbox((0, 0), chest_word, font=f_ch)
        tw, th = bb[2] - bb[0], bb[3] - bb[1]
        # Top safe banner strictly above the halo crown
        top_banner_y = max(int(h * 0.055), int(arc_cy - arc_r - th - 26))
        if top_banner_y + th < layout.head_top_y - 10:
            ch_y = top_banner_y
            pad_x, pad_y = 18, 8
            px = int(w * 0.5 - tw * 0.5 - pad_x)
            py = int(ch_y - pad_y)
            fd.rounded_rectangle(
                (px, py, px + tw + pad_x * 2, py + th + pad_y * 2),
                radius=max(10, (th + pad_y * 2) // 2),
                fill=(15, 23, 42, 215),
                outline=(accent[0], accent[1], accent[2], 235),
                width=2,
            )
            accent_luma = 0.299 * accent[0] + 0.587 * accent[1] + 0.114 * accent[2]
            fd.text(
                (px + pad_x - bb[0], py + pad_y - bb[1]),
                chest_word,
                font=f_ch,
                fill=accent if accent_luma > 125 else (255, 255, 255, 255),
            )
            out = alpha_composite_bgr_over_rgba(out, fg_canvas)
    return out


# ---------------------------------------------------------------------------
# 7. Agency: Smartphone POV Frame Zoom (`ag_phone_pov_zoom`)
# ---------------------------------------------------------------------------
def render_ag_phone_pov_zoom(
    frame_bgr: np.ndarray, progress: float, _frame_idx: int, event: Any, ctx: EffectRenderContext
) -> np.ndarray:
    """Smooth zoom-out placing the live A-roll speaker inside a realistic dark-bezel smartphone screen."""
    h, w = frame_bgr.shape[:2]
    p = event.parameters or {}
    hero_word = str(p.get("hero_word", "VIDEO")).strip().upper()
    sub_word = str(p.get("sub_word", "production")).strip()

    # Smooth zoom-out 0..0.28, steady hold, subtle zoom-back 0.84..1.0
    if progress < 0.26:
        zoom_k = _ease_out_cubic(progress / 0.26)
    elif progress > 0.84:
        zoom_k = 1.0 - _ease_out_cubic((progress - 0.84) / 0.16)
    else:
        zoom_k = 1.0

    # Warm blurred studio backdrop behind the phone
    blur_k = max(21, int(min(w, h) * 0.08) | 1)
    bg_blur = cv2.GaussianBlur(frame_bgr, (blur_k, blur_k), 0)
    bg_warm = np.clip(bg_blur.astype(np.float32) * np.array([0.46, 0.50, 0.58], dtype=np.float32), 0, 255).astype(
        np.uint8
    )

    from app.core.adaptive_style_engine import resolve_adaptive_style

    ad = resolve_adaptive_style(frame_bgr, event, ctx, default_accent_hex=AGENCY_RED_HEX)
    accent = hex_to_rgba(ad.accent_hex, 255)

    # Interpolate phone screen size cleanly above lower-third subtitles in portrait (and centered in 16:9!)
    scale = 1.0 - zoom_k * (0.48 if h > w else 0.34)
    sw = max(32, int(round(w * scale)))
    sh = max(48, int(round(h * scale)))
    if h <= w:
        sw = min(sw, int(sh * 0.56))
    sx = (w - sw) // 2
    sy = int((h * (0.40 if h > w else 0.48)) - sh * 0.5) if zoom_k > 0.15 else (h - sh) // 2
    sy = max(int(h * 0.06), min(sy, int(h * 0.70) - sh)) if h > w else max(8, sy)

    # Resize live A-roll cleanly into phone viewport (center-crop cover)
    ar_s = w / float(max(1, h))
    ar_t = sw / float(max(1, sh))
    if ar_s > ar_t:
        cw = max(2, int(round(h * ar_t)))
        cx0 = (w - cw) // 2
        cropped = frame_bgr[:, cx0 : cx0 + cw]
    else:
        ch = max(2, int(round(w / ar_t)))
        cy0 = (h - ch) // 2
        cropped = frame_bgr[cy0 : cy0 + ch, :]
    screen_bgr = cv2.resize(cropped, (sw, sh), interpolation=cv2.INTER_AREA)

    # Outer bezel & drop shadow
    bezel = max(4, int(sw * 0.045 * zoom_k))
    rad = max(8, int(sw * 0.10 * zoom_k))
    frame_overlay = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    fd = ImageDraw.Draw(frame_overlay, "RGBA")
    if zoom_k > 0.05:
        fd.rounded_rectangle(
            (sx - bezel + 6, sy - bezel + 10, sx + sw + bezel + 6, sy + sh + bezel + 10),
            radius=rad + bezel,
            fill=(0, 0, 0, int(165 * zoom_k)),
        )
        fd.rounded_rectangle(
            (sx - bezel, sy - bezel, sx + sw + bezel, sy + sh + bezel),
            radius=rad + bezel,
            fill=(30, 32, 36, 255),
            outline=(140, 145, 155, int(230 * zoom_k)),
            width=max(2, bezel // 3),
        )
    out = alpha_composite_bgr_over_rgba(bg_warm, frame_overlay)

    # Rounded mask composite of live A-roll inside phone screen
    mask_img = Image.new("L", (sw, sh), 0)
    ImageDraw.Draw(mask_img).rounded_rectangle((0, 0, sw - 1, sh - 1), radius=max(2, rad), fill=255)
    mask_u8 = np.asarray(mask_img, dtype=np.uint8)
    out[sy : sy + sh, sx : sx + sw] = composite_foreground_over(out[sy : sy + sh, sx : sx + sw], screen_bgr, mask_u8)

    # Dynamic Island notch + crisp hero typography inside phone
    top_overlay = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    td = ImageDraw.Draw(top_overlay, "RGBA")
    if zoom_k > 0.25:
        nw, nh = max(14, int(sw * 0.24)), max(4, int(sw * 0.045))
        td.rounded_rectangle(
            (sx + (sw - nw) // 2, sy + max(4, nh), sx + (sw + nw) // 2, sy + nh * 2), radius=nh, fill=(14, 14, 16, 240)
        )
    if hero_word:
        f_h = _fit_agency_font(td, hero_word, sw * 0.80, max(14, int(sw * 0.16)), role="hero_bold", min_px=12)
        bb_h = td.textbbox((0, 0), hero_word, font=f_h)
        hw_p, hh_p = bb_h[2] - bb_h[0], bb_h[3] - bb_h[1]
        bx_p = sx + int((sw - hw_p) * 0.5)
        by_p = int(sy + sh * 0.70)
        # Crisp high-contrast frosted dark banner inside phone so text is 100% legible on any shirt/wall
        td.rounded_rectangle(
            (sx + int(sw * 0.06), by_p - 10, sx + int(sw * 0.94), min(sy + sh - 8, by_p + hh_p + int(sw * 0.18))),
            radius=max(8, int(sw * 0.04)),
            fill=(12, 16, 26, 224),
            outline=accent,
            width=2,
        )
        _draw_glowing_text(
            top_overlay,
            bx_p,
            by_p,
            hero_word,
            f_h,
            accent,
            (accent[0], accent[1], accent[2], 195),
            glow_radius=max(3, int(sw * 0.02)),
            shadow=True,
        )
    if sub_word:
        td = ImageDraw.Draw(top_overlay, "RGBA")
        f_s = _fit_agency_font(td, sub_word, sw * 0.78, max(10, int(sw * 0.095)), role="serif_bold", min_px=10)
        bb_s = td.textbbox((0, 0), sub_word, font=f_s)
        tx = sx + (sw - (bb_s[2] - bb_s[0])) * 0.5
        ty = int(sy + sh * 0.70) + max(18, int(sw * 0.15))
        td.text((tx + 1, ty + 2), sub_word, font=f_s, fill=(0, 0, 0, 200))
        td.text((tx, ty), sub_word, font=f_s, fill=(255, 255, 255, 255))

    return alpha_composite_bgr_over_rgba(out, top_overlay)


# ---------------------------------------------------------------------------
# 8. Agency: Branded White Outro Card (`ag_branded_outro_card`)
# ---------------------------------------------------------------------------
def render_ag_branded_outro_card(
    frame_bgr: np.ndarray, progress: float, _frame_idx: int, event: Any, ctx: EffectRenderContext
) -> np.ndarray:
    """Crisp white branded closing card with 3D red emblem, 3 service columns, contact rows & script tagline."""
    h, w = frame_bgr.shape[:2]
    p = event.parameters or {}
    from app.core.color_palettes import resolve_active_accent_hex

    red = hex_to_rgba(resolve_active_accent_hex(str(p.get("accent_hex") or AGENCY_RED_HEX)), 255)
    brand_name = str(p.get("brand_name", "STUDIO FX")).strip().upper() or "STUDIO FX"
    services_raw = str(p.get("services", "VIDEO PRODUCTION|SOCIAL MEDIA|PODCASTING"))
    services = [s.strip().upper() for s in services_raw.replace(";", "|").split("|") if s.strip()][:3]
    phone = str(p.get("phone", "+91 98765 43210")).strip()
    email = str(p.get("email", "hello@yourbrand.com")).strip()
    website = str(p.get("website", "www.yourbrand.com")).strip()
    tagline = str(p.get("tagline", "Let's Create Something Amazing")).strip()

    # Clean white studio card canvas
    out = np.full((h, w, 3), (250, 250, 252), dtype=np.uint8)
    canvas = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(canvas, "RGBA")
    base_dim = min(w, h)
    cx = w * 0.50

    # Sleek crimson diagonal corner slashes (top-left & bottom-right)
    slash = int(base_dim * 0.20)
    draw.polygon([(0, 0), (slash, 0), (0, slash)], fill=red)
    draw.line([(slash + 10, 0), (0, slash + 10)], fill=red, width=max(2, int(base_dim * 0.008)))
    draw.polygon([(w, h), (w - slash, h), (w, h - slash)], fill=red)
    draw.line([(w - slash - 10, h), (w, h - slash - 10)], fill=red, width=max(2, int(base_dim * 0.008)))

    # 1. Glossy 3D red emblem + two-tone brand title
    logo_k = ease_out_back(_clamp01(progress * 4.5))
    emb_r = base_dim * (0.12 if h > w else 0.13) * logo_k
    emb_y = h * (0.24 if h > w else 0.20)
    if emb_r > 6:
        _draw_3d_y_emblem(draw, cx, emb_y, emb_r, red)

    parts = brand_name.split(" ", 1)
    p1 = parts[0]
    p2 = f" {parts[1]}" if len(parts) > 1 else ""
    f_br = _fit_agency_font(draw, brand_name, w * 0.84, int(base_dim * 0.105), role="hero_bold", min_px=16)
    bb_all = draw.textbbox((0, 0), brand_name, font=f_br)
    bb_p1 = draw.textbbox((0, 0), p1, font=f_br)
    bx0 = cx - (bb_all[2] - bb_all[0]) * 0.5
    by0 = emb_y + base_dim * 0.15
    if progress > 0.08:
        draw.text((bx0, by0), p1, font=f_br, fill=(18, 18, 22, 255))
        if p2:
            draw.text((bx0 + (bb_p1[2] - bb_p1[0]), by0), p2, font=f_br, fill=red)

    # 2. Three service columns with crisp vertical dividers
    if progress > 0.22 and services:
        sy = by0 + base_dim * (0.14 if h > w else 0.13)
        col_w = (w * 0.84) / len(services)
        sx_start = w * 0.08
        f_sv = _load_agency_font("hero_bold", max(9, int(base_dim * 0.024)))
        for idx, sv in enumerate(services):
            scx = sx_start + (idx + 0.5) * col_w
            ir = max(6, int(base_dim * 0.022))
            draw.ellipse((scx - ir, sy - ir, scx + ir, sy + ir), fill=red)
            bb_s = draw.textbbox((0, 0), sv, font=f_sv)
            draw.text((scx - (bb_s[2] - bb_s[0]) * 0.5, sy + ir + 8), sv, font=f_sv, fill=(35, 38, 44, 255))
            if idx < len(services) - 1:
                dx_line = sx_start + (idx + 1) * col_w
                draw.line([(dx_line, sy - ir), (dx_line, sy + ir + 22)], fill=(195, 200, 210, 255), width=2)

    # 3. Stacked contact rows (Phone / Email / Website) with crimson circular icon badges
    contact_rows = [
        ("CALL US", phone),
        ("EMAIL US", email),
        ("VISIT OUR WEBSITE", website),
    ]
    contact_rows = [(lbl, val) for lbl, val in contact_rows if val]
    if progress > 0.36 and contact_rows:
        cy_start = h * (0.56 if h > w else 0.56)
        row_gap = max(24, int(base_dim * (0.095 if h > w else 0.085)))
        rx0 = w * (0.22 if h > w else 0.30)
        f_val = _load_agency_font("hero_bold", max(11, int(base_dim * 0.036)))
        f_sub = _load_agency_font("clean_reg", max(8, int(base_dim * 0.020)))
        for idx, (lbl, val) in enumerate(contact_rows):
            if progress < 0.36 + idx * 0.12:
                continue
            ry = cy_start + idx * row_gap
            cr = max(8, int(base_dim * 0.028))
            draw.ellipse((rx0 - cr, ry - cr, rx0 + cr, ry + cr), fill=red)
            draw.ellipse((rx0 - cr * 0.35, ry - cr * 0.35, rx0 + cr * 0.35, ry + cr * 0.35), fill=(255, 255, 255, 255))
            draw.text((rx0 + cr + 12, ry - cr * 0.85), val[:32], font=f_val, fill=(22, 24, 30, 255))
            draw.text((rx0 + cr + 12, ry + cr * 0.25), lbl, font=f_sub, fill=(110, 116, 128, 255))

    # 4. Cursive script tagline at bottom
    if progress > 0.62 and tagline:
        f_tag = _fit_agency_font(draw, tagline, w * 0.84, max(14, int(base_dim * 0.056)), role="script", min_px=12)
        bb_t = draw.textbbox((0, 0), tagline, font=f_tag)
        draw.text((cx - (bb_t[2] - bb_t[0]) * 0.5, h * 0.84), tagline, font=f_tag, fill=(32, 34, 40, 240))

    return alpha_composite_bgr_over_rgba(out, canvas)


AGENCY_FRAME_RENDERERS: dict[str, Any] = {
    "ag_behind_head_google": render_ag_behind_head_google,
    "ag_behind_head_badges": render_ag_behind_head_badges,
    "ag_bg_swap_price_counters": render_ag_bg_swap_price_counters,
    "ag_radial_wheel_explainer": render_ag_radial_wheel_explainer,
    "ag_curved_halo_text": render_ag_curved_halo_text,
    "ag_phone_pov_zoom": render_ag_phone_pov_zoom,
    "ag_branded_outro_card": render_ag_branded_outro_card,
}

AGENCY_OVERLAY_RENDERERS: dict[str, Any] = {
    "ag_hero_kinetic_text": render_ag_hero_kinetic_text,
}


def dispatch_agency_frame(
    effect_id: str,
    frame_bgr: np.ndarray,
    progress: float,
    frame_idx: int,
    event: Any,
    ctx: EffectRenderContext,
) -> np.ndarray:
    fn = AGENCY_FRAME_RENDERERS.get(effect_id)
    if fn is None:
        return frame_bgr
    return fn(frame_bgr, progress, frame_idx, event, ctx)


def dispatch_agency_overlay(
    effect_id: str,
    canvas: Image.Image,
    progress: float,
    frame_idx: int,
    event: Any,
    ctx: EffectRenderContext,
) -> None:
    fn = AGENCY_OVERLAY_RENDERERS.get(effect_id)
    if fn is not None:
        fn(canvas, progress, frame_idx, event, ctx)
