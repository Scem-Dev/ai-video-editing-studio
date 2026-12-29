"""Amethyst Glass 3D Motion Poster renderers (8 `am_*` skills).

Rebuilt cleanly in native OpenCV/NumPy/Pillow using the bundled MIT/CC0/OFL assets under
`backend/app/assets/amethyst/` (11 Blender Cycles 3D violet-glass `.webp` objects, 96 frames of
360-deg glass turntables for `gem` and `zero`, 8 CC0 human silhouettes, `BodoniModa-Italic.ttf`,
and `Inter.ttf`). Works seamlessly in both 9:16 portrait and 16:9 landscape.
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
    hex_to_rgba,
)

AM_ASSETS_DIR = Path(__file__).resolve().parent.parent / "assets" / "amethyst"
AM_ART_DIR = AM_ASSETS_DIR / "art"
AM_PEOPLE_DIR = AM_ART_DIR / "people"
AM_TURN_DIR = AM_ART_DIR / "turn"
AM_FONTS_DIR = AM_ASSETS_DIR / "fonts"

AM_VIOLET_HEX = "#7a1fc8"
AM_RED_HEX = "#c8142f"

VALID_GLASS_OBJECTS = (
    "gem",
    "crystal",
    "card",
    "crown",
    "cursor",
    "link",
    "play",
    "queen",
    "rook_black",
    "timeline",
    "zero",
)


def _clamp01(v: float) -> float:
    return max(0.0, min(1.0, float(v)))


def _ease_out3(v: float) -> float:
    x = _clamp01(v)
    return 1.0 - (1.0 - x) ** 3


def _ease_out5(v: float) -> float:
    x = _clamp01(v)
    return 1.0 - (1.0 - x) ** 5


def _ease_io3(v: float) -> float:
    x = _clamp01(v)
    return 4.0 * x * x * x if x < 0.5 else 1.0 - ((-2.0 * x + 2.0) ** 3) / 2.0


@lru_cache(maxsize=64)
def _load_am_font(role: str, size_px: int, weight: int = 600) -> ImageFont.FreeTypeFont:
    px = max(10, int(size_px))
    fname = "BodoniModa-Italic.ttf" if role == "serif" else "Inter.ttf"
    fp = AM_FONTS_DIR / fname
    if fp.is_file():
        try:
            f = ImageFont.truetype(str(fp), px)
            try:
                axes = f.get_variation_axes()
                if axes:
                    vals = []
                    for ax in axes:
                        nm = str(ax.get("name", b"")).lower()
                        lo = int(ax.get("minimum", 400))
                        hi = int(ax.get("maximum", 900))
                        if "weight" in nm:
                            vals.append(max(lo, min(hi, int(weight))))
                        elif "optical" in nm:
                            vals.append(max(lo, min(hi, 28)))
                        else:
                            vals.append(int(ax.get("default", lo)))
                    f.set_variation_by_axes(vals)
            except Exception:  # noqa: BLE001
                pass
            return f
        except Exception:  # noqa: BLE001
            pass
    return ImageFont.load_default()


def _fit_am_font(
    draw: ImageDraw.ImageDraw,
    text: str,
    max_w: float,
    start_px: int,
    role: str = "sans",
    weight: int = 600,
    min_px: int = 12,
) -> ImageFont.FreeTypeFont:
    px = max(min_px, int(start_px))
    while px > min_px:
        f = _load_am_font(role, px, weight=weight)
        bb = draw.textbbox((0, 0), text, font=f)
        if (bb[2] - bb[0]) <= max_w:
            return f
        px = max(min_px, int(px * 0.88))
    return _load_am_font(role, min_px, weight=weight)


@lru_cache(maxsize=64)
def _load_rgba_asset(path_str: str) -> Image.Image | None:
    p = Path(path_str)
    if not p.is_file():
        return None
    try:
        return Image.open(p).convert("RGBA")
    except Exception:  # noqa: BLE001
        return None


def _get_glass_image(name: str, progress: float, use_turntable: bool = True) -> Image.Image | None:
    key = name.strip().lower()
    if key not in VALID_GLASS_OBJECTS:
        key = "gem"
    if use_turntable and key in ("gem", "zero"):
        idx = int(round(_clamp01(progress) * 47.0)) % 48
        tp = AM_TURN_DIR / key / f"{idx:04d}.webp"
        img = _load_rgba_asset(str(tp))
        if img is not None:
            return img
    return _load_rgba_asset(str(AM_ART_DIR / f"{key}.webp"))


def _am_palette_colors() -> dict[str, Any]:
    """Resolve active ColorHunt Studio Palette for Amethyst skills (eliminates clashing lavender)."""
    from app.core.color_palettes import get_active_studio_palette

    pal = get_active_studio_palette()
    if pal is None:
        return {
            "active": False,
            "bg_top": (239, 227, 248),
            "bg_bot": (214, 178, 242),
            "glow": (176, 108, 244),
            "grid": (165, 148, 184),
            "primary": (122, 31, 200),
            "secondary": (166, 84, 234),
            "accent": (200, 20, 47),
            "ink": (34, 24, 48),
            "ink_muted": (91, 79, 102),
            "is_dark": False,
        }
    sd = hex_to_rgba(pal.surface_dark_hex, 255)[:3]
    sl = hex_to_rgba(pal.surface_light_hex, 255)[:3]
    pr = hex_to_rgba(pal.primary_hex, 255)[:3]
    sc = hex_to_rgba(pal.secondary_hex, 255)[:3]
    ac = hex_to_rgba(pal.accent_hex, 255)[:3]
    # Rich tinted dark editorial surface matching the active video's ColorHunt palette!
    bg_top = tuple(int(sd[i] * 0.82 + pr[i] * 0.18) for i in range(3))
    bg_bot = tuple(int(sd[i] * 0.94 + sc[i] * 0.06) for i in range(3))
    return {
        "active": True,
        "bg_top": bg_top,
        "bg_bot": bg_bot,
        "glow": ac,
        "grid": tuple(int(sl[i] * 0.55 + sd[i] * 0.45) for i in range(3)),
        "primary": pr,
        "secondary": sc,
        "accent": ac,
        "ink": (248, 250, 252),
        "ink_muted": (215, 224, 236),
        "is_dark": True,
    }


def _amethyst_lilac_bgr(w: int, h: int, grid_top_ratio: float = 0.20, grid_bot_ratio: float = 0.54) -> np.ndarray:
    """Palette-adaptive Amethyst editorial gradient page + soft glow + architectural dashed grid."""
    pc = _am_palette_colors()
    c_top = pc["bg_top"]
    c_bot = pc["bg_bot"]
    c_glow = pc["glow"]
    c_grid = pc["grid"]

    y = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None]
    x = np.linspace(0.0, 1.0, w, dtype=np.float32)[None, :]

    r = c_top[0] * (1.0 - y) + c_bot[0] * y
    g = c_top[1] * (1.0 - y) + c_bot[1] * y
    b = c_top[2] * (1.0 - y) + c_bot[2] * y

    # Top-left subtle luminous haze
    d1 = ((x - 0.26) / 0.55) ** 2 + ((y - 0.10) / 0.34) ** 2
    haze = np.clip(1.0 - d1, 0.0, 1.0) ** 1.6 * (0.18 if pc["is_dark"] else 0.52)
    haze_c = pc["secondary"] if pc["is_dark"] else (255, 255, 255)
    r = r * (1.0 - haze) + haze_c[0] * haze
    g = g * (1.0 - haze) + haze_c[1] * haze
    b = b * (1.0 - haze) + haze_c[2] * haze

    # Bottom-right soft accent depth glow
    d2 = ((x - 0.80) / 0.55) ** 2 + ((y - 0.94) / 0.32) ** 2
    bloom = np.clip(1.0 - d2, 0.0, 1.0) ** 1.5 * 0.28
    r = r * (1.0 - bloom) + c_glow[0] * bloom
    g = g * (1.0 - bloom) + c_glow[1] * bloom
    b = b * (1.0 - bloom) + c_glow[2] * bloom

    bgr = np.stack([b, g, r], axis=-1).clip(0, 255).astype(np.uint8)

    # Faint dashed architectural grid band around the upper title zone
    if grid_bot_ratio > grid_top_ratio:
        gt = int(h * grid_top_ratio)
        gb = int(h * grid_bot_ratio)
        step = max(24, int(round(min(w, h) * 0.102)))
        grid_layer = np.zeros((h, w, 4), dtype=np.uint8)
        gc = c_grid
        for gy in range(gt, gb, step):
            fade_y = math.sin(math.pi * _clamp01((gy - gt) / max(1, gb - gt)))
            alpha = int((62 if pc["is_dark"] else 115) * fade_y)
            for gx in range(0, w, 12):
                fade_x = math.sin(math.pi * _clamp01(gx / max(1, w)))
                a = int(alpha * (0.25 + 0.75 * fade_x))
                grid_layer[gy : min(h, gy + 1), gx : min(w, gx + 6)] = (gc[2], gc[1], gc[0], a)
        for gx in range(step // 2, w, step):
            fade_x = math.sin(math.pi * _clamp01(gx / max(1, w)))
            for gy in range(gt, gb, 12):
                fade_y = math.sin(math.pi * _clamp01((gy - gt) / max(1, gb - gt)))
                a = int((58 if pc["is_dark"] else 110) * fade_y * (0.25 + 0.75 * fade_x))
                grid_layer[gy : min(h, gy + 6), gx : min(w, gx + 1)] = (gc[2], gc[1], gc[0], a)
        for gy in range(gt, gb, step):
            fade_y = math.sin(math.pi * _clamp01((gy - gt) / max(1, gb - gt)))
            for gx in range(step // 2, w, step):
                fade_x = math.sin(math.pi * _clamp01(gx / max(1, w)))
                a = int((95 if pc["is_dark"] else 160) * fade_y * fade_x)
                cv2.circle(grid_layer, (gx, gy), 2, (gc[2], gc[1], gc[0], a), -1)

        ga = (grid_layer[:, :, 3:4].astype(np.float32)) / 255.0
        bgr = np.clip(
            bgr.astype(np.float32) * (1.0 - ga) + grid_layer[:, :, :3].astype(np.float32) * ga, 0, 255
        ).astype(np.uint8)
    return bgr


def _apply_white_bloom(bgr: np.ndarray, progress: float, enable: bool = True, max_strength: float = 0.22) -> np.ndarray:
    """Amethyst signature gentle lavender-white edge shimmer (capped so it never washes out text or faces)."""
    if not enable:
        return bgr
    strength = 0.0
    if progress < 0.08:
        strength = (1.0 - progress / 0.08) ** 1.8 * min(0.24, float(max_strength))
    elif progress > 0.93:
        strength = ((progress - 0.93) / 0.07) ** 1.6 * min(0.20, float(max_strength))
    if strength <= 0.01:
        return bgr
    pc = _am_palette_colors()
    if pc["is_dark"]:
        # Gentle dark-palette sheen instead of jarring white flash!
        tint = np.full_like(bgr, (pc["bg_top"][2], pc["bg_top"][1], pc["bg_top"][0]), dtype=np.uint8)
        return cv2.addWeighted(bgr, 1.0 - strength * 0.5, tint, strength * 0.5, 0)
    white = np.full_like(bgr, (251, 244, 254), dtype=np.uint8)
    return cv2.addWeighted(bgr, 1.0 - strength, white, strength, 0)


def _draw_radial_glow(
    canvas: Image.Image,
    cx: float,
    cy: float,
    radius: float,
    rgb: tuple[int, int, int] = (176, 108, 244),
    max_alpha: int = 110,
) -> None:
    r = max(24, int(radius))
    size = r * 2
    y = np.linspace(-1.0, 1.0, size, dtype=np.float32)[:, None]
    x = np.linspace(-1.0, 1.0, size, dtype=np.float32)[None, :]
    dist = np.sqrt(x * x + y * y)
    a = np.clip(1.0 - dist, 0.0, 1.0) ** 2.2 * max_alpha
    arr = np.zeros((size, size, 4), dtype=np.uint8)
    arr[:, :, 0] = rgb[0]
    arr[:, :, 1] = rgb[1]
    arr[:, :, 2] = rgb[2]
    arr[:, :, 3] = a.astype(np.uint8)
    glow = Image.fromarray(arr, mode="RGBA")
    canvas.alpha_composite(glow, (int(cx - r), int(cy - r)))


def _draw_blurred_petal(
    canvas: Image.Image,
    cx: float,
    cy: float,
    radius: float,
    angle_deg: float,
    arms: int = 4,
    blur_px: float = 12.0,
) -> None:
    """Out-of-focus rotating violet corner petal ('in front of the lens')."""
    r = max(28, int(radius))
    pad = int(blur_px * 2.5) + 10
    side = (r + pad) * 2
    mid = side // 2
    layer = Image.new("RGBA", (side, side), (0, 0, 0, 0))
    d = ImageDraw.Draw(layer, "RGBA")
    arm_w = max(8, int(r * 0.25))
    from app.core.color_palettes import resolve_active_rgba

    arm_col_a = resolve_active_rgba((128, 32, 206, 205), role="accent", alpha=205)
    arm_col_b = resolve_active_rgba((154, 72, 230, 190), role="secondary", alpha=190)
    center_col = resolve_active_rgba((112, 22, 192, 215), role="primary", alpha=215)
    for i in range(arms):
        ang = math.radians(angle_deg + i * (360.0 / arms))
        x2 = mid + math.cos(ang) * r
        y2 = mid + math.sin(ang) * r
        col = arm_col_a if i % 2 == 0 else arm_col_b
        d.line([(mid, mid), (x2, y2)], fill=col, width=arm_w)
        cap_r = arm_w * 0.5
        d.ellipse((x2 - cap_r, y2 - cap_r, x2 + cap_r, y2 + cap_r), fill=col)
    d.ellipse((mid - arm_w * 0.6, mid - arm_w * 0.6, mid + arm_w * 0.6, mid + arm_w * 0.6), fill=center_col)
    if blur_px > 0.5:
        layer = layer.filter(ImageFilter.GaussianBlur(radius=blur_px))
    canvas.alpha_composite(layer, (int(cx - mid), int(cy - mid)))


def _draw_star_glint(canvas: Image.Image, cx: float, cy: float, radius: float, intensity: float) -> None:
    """Crisp 4-point white-lavender specular glint on 3D violet glass."""
    if intensity <= 0.04:
        return
    r = max(10, int(radius * (0.45 + 0.55 * intensity)))
    side = r * 2 + 16
    mid = side // 2
    gl = Image.new("RGBA", (side, side), (0, 0, 0, 0))
    d = ImageDraw.Draw(gl, "RGBA")
    a = int(255 * _clamp01(intensity))
    # Horizontal & vertical diamond spikes
    for rx, ry in ((r, max(2, int(r * 0.14))), (max(2, int(r * 0.14)), r)):
        pts = [(mid - rx, mid), (mid, mid - ry), (mid + rx, mid), (mid, mid + ry)]
        d.polygon(pts, fill=(255, 255, 255, a))
    # Diagonal smaller spikes
    dr = int(r * 0.42)
    d.line([(mid - dr, mid - dr), (mid + dr, mid + dr)], fill=(242, 220, 255, int(a * 0.65)), width=max(1, r // 16))
    d.line([(mid - dr, mid + dr), (mid + dr, mid - dr)], fill=(242, 220, 255, int(a * 0.65)), width=max(1, r // 16))
    # Soft center bloom
    cr = max(3, int(r * 0.22))
    d.ellipse((mid - cr, mid - cr, mid + cr, mid + cr), fill=(255, 255, 255, a))
    canvas.alpha_composite(gl, (int(cx - mid), int(cy - mid)))


def _paste_glass_object(
    canvas: Image.Image,
    obj_img: Image.Image,
    cx: float,
    cy: float,
    target_w: int,
    angle_deg: float = 0.0,
    blur_px: float = 0.0,
    opacity: float = 1.0,
    shadow_alpha: int = 48,
) -> None:
    if obj_img is None or target_w < 8 or opacity <= 0.01:
        return
    ow, oh = obj_img.size
    th = max(8, int(round(target_w * (oh / float(max(1, ow))))))
    im = obj_img.resize((target_w, th), Image.Resampling.LANCZOS)
    if abs(angle_deg) > 0.3:
        im = im.rotate(angle_deg, resample=Image.Resampling.BICUBIC, expand=True)
    if blur_px > 0.5:
        im = im.filter(ImageFilter.GaussianBlur(radius=blur_px))
    if opacity < 0.99:
        arr = np.array(im)
        arr[:, :, 3] = np.clip(arr[:, :, 3].astype(np.float32) * opacity, 0, 255).astype(np.uint8)
        im = Image.fromarray(arr, mode="RGBA")

    px = int(round(cx - im.width * 0.5))
    py = int(round(cy - im.height * 0.5))
    if shadow_alpha > 0 and blur_px < 4.0:
        # Soft lavender-violet ground shadow
        sh_a = im.split()[3].point(lambda v: int(v * (shadow_alpha / 255.0)))
        sh = Image.new("RGBA", im.size, (76, 18, 128, 0))
        sh.putalpha(sh_a)
        sh = sh.filter(ImageFilter.GaussianBlur(radius=max(4, int(target_w * 0.04))))
        canvas.alpha_composite(sh, (px, py + max(6, int(target_w * 0.05))))
    canvas.alpha_composite(im, (px, py))


def _draw_am_display_word(
    canvas: Image.Image,
    cx: float,
    y_top: float,
    text: str,
    max_w: float,
    start_px: int,
    fill_mode: str = "grad",
    wipe_progress: float = 1.0,
    squeeze_x: float = 0.84,
    custom_gradient_hex: tuple[str, str] | None = None,
) -> int:
    """Condensed Bodoni Moda Italic display word in vertical violet/theme gradient wiping left-to-right."""
    word = text.strip().upper()
    if not word:
        return 0
    tmp = ImageDraw.Draw(canvas, "RGBA")
    f = _fit_am_font(tmp, word, max_w / max(0.65, squeeze_x), start_px, role="serif", weight=700, min_px=20)
    bb = tmp.textbbox((0, 0), word, font=f)
    tw, th = max(8, bb[2] - bb[0] + 18), max(8, bb[3] - bb[1] + 18)

    mask = Image.new("L", (tw, th), 0)
    ImageDraw.Draw(mask).text((8 - bb[0], 8 - bb[1]), word, font=f, fill=255)
    sq_w = max(8, int(round(tw * squeeze_x)))
    mask = mask.resize((sq_w, th), Image.Resampling.LANCZOS)

    # Vertical gradient fill (locked to active ColorHunt Studio Palette when set!)
    from app.core.color_palettes import get_active_studio_palette

    _apal = get_active_studio_palette()
    y_arr = np.linspace(0.0, 1.0, th, dtype=np.float32)[:, None]
    fill_arr = np.zeros((th, sq_w, 4), dtype=np.uint8)
    if _apal is not None:
        if fill_mode == "white":
            r1, g1, b1, _ = hex_to_rgba(_apal.surface_light_hex, 255)
            rs, gs, bs, _ = hex_to_rgba(_apal.surface_dark_hex, 255)
            c0, c1 = (255, 255, 255), (r1, g1, b1)
            sh_col = (rs, gs, bs)
            sh_a = 128
        elif fill_mode == "red":
            r0, g0, b0, _ = hex_to_rgba(_apal.highlight_hex, 255)
            r1, g1, b1, _ = hex_to_rgba(_apal.accent_hex, 255)
            c0, c1 = (r0, g0, b0), (r1, g1, b1)
            sh_col = (r1, g1, b1)
            sh_a = 80
        else:
            r0, g0, b0, _ = hex_to_rgba(_apal.accent_hex, 255)
            r1, g1, b1, _ = hex_to_rgba(_apal.primary_hex, 255)
            c0, c1 = (r0, g0, b0), (r1, g1, b1)
            sh_col = (r1, g1, b1)
            sh_a = 82
    elif custom_gradient_hex is not None:
        r0, g0, b0, _ = hex_to_rgba(custom_gradient_hex[0], 255)
        r1, g1, b1, _ = hex_to_rgba(custom_gradient_hex[1], 255)
        c0, c1 = (r0, g0, b0), (r1, g1, b1)
        sh_col = (r1, g1, b1)
        sh_a = 84
    elif fill_mode == "red":
        c0, c1 = (226, 40, 63), (156, 10, 34)
        sh_col = (140, 10, 40)
        sh_a = 72
    elif fill_mode == "white":
        c0, c1 = (255, 255, 255), (242, 232, 252)
        sh_col = (40, 0, 80)
        sh_a = 128
    else:
        c0, c1 = (166, 84, 234), (102, 18, 182)
        sh_col = (95, 25, 150)
        sh_a = 78

    for ch in range(3):
        fill_arr[:, :, ch] = np.clip(c0[ch] * (1.0 - y_arr) + c1[ch] * y_arr, 0, 255).astype(np.uint8)
    m_arr = np.array(mask, dtype=np.float32)

    # Left-to-right soft blur wipe across characters
    wp = _clamp01(wipe_progress)
    if wp < 0.99:
        x_norm = np.linspace(0.0, 1.0, sq_w, dtype=np.float32)[None, :]
        edge_soft = np.clip((wp * 1.18 - x_norm) / 0.20, 0.0, 1.0)
        m_arr = m_arr * edge_soft

    fill_arr[:, :, 3] = np.clip(m_arr, 0, 255).astype(np.uint8)
    word_im = Image.fromarray(fill_arr, mode="RGBA")
    if wp < 0.85:
        word_im = word_im.filter(ImageFilter.GaussianBlur(radius=max(0.0, (0.85 - wp) * 6.0)))

    px = max(6, min(canvas.width - sq_w - 6, int(round(cx - sq_w * 0.5))))
    py = max(4, min(canvas.height - th - 4, int(round(y_top))))
    # Soft drop shadow
    sh = Image.new("RGBA", (sq_w, th), (*sh_col, 0))
    sh.putalpha(word_im.split()[3].point(lambda v: int(v * (sh_a / 255.0))))
    sh = sh.filter(ImageFilter.GaussianBlur(radius=5))
    canvas.alpha_composite(sh, (px, min(canvas.height - th, py + 5)))
    canvas.alpha_composite(word_im, (px, py))
    return th


def _draw_am_kicker(
    canvas: Image.Image,
    cx: float,
    y_top: float,
    text: str,
    max_w: float,
    start_px: int,
    on_violet: bool = False,
    caps: bool = False,
    opacity: float = 1.0,
) -> int:
    s = text.strip().upper() if caps else text.strip()
    if not s or opacity <= 0.02:
        return 0
    draw = ImageDraw.Draw(canvas, "RGBA")
    f = _fit_am_font(draw, s, max_w, start_px, role="sans", weight=600 if caps else 500, min_px=12)
    bb = draw.textbbox((0, 0), s, font=f)
    tw, th = bb[2] - bb[0], bb[3] - bb[1]
    px = int(round(cx - tw * 0.5 - bb[0]))
    py = int(round(y_top - bb[1]))
    a = int(255 * _clamp01(opacity))
    if on_violet:
        draw.text((px, py + 3), s, font=f, fill=(40, 0, 80, int(a * 0.45)))
        draw.text((px, py), s, font=f, fill=(255, 255, 255, a))
    else:
        draw.text((px, py + 2), s, font=f, fill=(255, 255, 255, int(a * 0.35)))
        draw.text((px, py), s, font=f, fill=(28, 22, 42, a))
    return th


# ---------------------------------------------------------------------------
# 1. Amethyst: 3D Glass Turntable Poster (`am_glass_turntable_poster`)
# ---------------------------------------------------------------------------
def render_am_glass_turntable_poster(
    frame_bgr: np.ndarray, progress: float, _frame_idx: int, event: Any, ctx: EffectRenderContext
) -> np.ndarray:
    """Lavender dashed-grid poster + blur-wipe Bodoni violet word + rising/spinning 3D Cycles glass object."""
    h, w = frame_bgr.shape[:2]
    p = event.parameters or {}
    kicker = str(p.get("kicker", "makes every edit look")).strip()
    display_word = str(p.get("display_word", "PREMIUM")).strip()
    glass_obj = str(p.get("glass_object", "gem")).strip().lower()
    negation = bool(p.get("red_emphasis", False))

    out = _amethyst_lilac_bgr(w, h, 0.19, 0.52).copy()
    canvas = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    base_dim = min(w, h)
    cx = w * 0.5

    # Soft radial lilac-violet glow under hero object
    obj_cy = h * (0.66 if h >= w else 0.65)
    _draw_radial_glow(canvas, cx, obj_cy, base_dim * 0.56, rgb=(178, 102, 248), max_alpha=125)

    # Kicker + giant condensed Bodoni Italic display word
    ky = h * (0.21 if h >= w else 0.13)
    kh = _draw_am_kicker(
        canvas, cx, ky, kicker, w * 0.84, int(base_dim * 0.052), opacity=_ease_out3(_clamp01(progress / 0.25))
    )
    _draw_am_display_word(
        canvas,
        cx,
        ky + kh + max(8, int(base_dim * 0.02)),
        display_word,
        w * 0.88,
        int(base_dim * 0.21),
        fill_mode="red" if negation else "grad",
        wipe_progress=_clamp01((progress - 0.06) / 0.45),
    )

    # Rising 3D glass object (turntable for gem/zero, gentle drift+tilt for others)
    rise = _ease_out5(_clamp01(progress / 0.36))
    float_dy = math.sin(progress * math.pi * 2.2) * base_dim * 0.014
    oy = obj_cy + (1.0 - rise) * h * 0.36 + float_dy
    obj_img = _get_glass_image(glass_obj, progress, use_turntable=True)
    if obj_img is not None:
        tw = int(base_dim * (0.76 if h >= w else 0.50))
        ang = -6.0 + progress * 12.0 if glass_obj not in ("gem", "zero") else -4.0 + progress * 6.0
        _paste_glass_object(canvas, obj_img, cx, oy, tw, angle_deg=ang, blur_px=(1.0 - rise) * 8.0)

    # Secondary blurred foreground glass accent in bottom-left corner
    sec_img = _get_glass_image("crystal" if glass_obj != "crystal" else "gem", progress * 0.5, use_turntable=False)
    if sec_img is not None:
        _paste_glass_object(
            canvas,
            sec_img,
            w * 0.12,
            h * 0.88,
            int(base_dim * 0.36),
            angle_deg=-10.0 + progress * 8.0,
            blur_px=5.5,
            opacity=0.88,
            shadow_alpha=0,
        )

    # 4-point specular star glints pulsing off the glass facets
    g1 = math.sin(math.pi * _clamp01((progress - 0.30) / 0.35))
    g2 = math.sin(math.pi * _clamp01((progress - 0.52) / 0.38))
    _draw_star_glint(canvas, cx - base_dim * 0.16, obj_cy - base_dim * 0.08, base_dim * 0.075, g1)
    _draw_star_glint(canvas, cx + base_dim * 0.19, obj_cy + base_dim * 0.05, base_dim * 0.095, g2)

    # Rotating blurred violet corner petal
    _draw_blurred_petal(canvas, w * 0.98, h * 0.13, base_dim * 0.24, 15.0 + progress * 22.0, arms=4, blur_px=11.0)

    comp = alpha_composite_bgr_over_rgba(out, canvas)
    return _apply_white_bloom(comp, progress)


# ---------------------------------------------------------------------------
# 2. Amethyst: Royal Violet Stage Reveal (`am_violet_stage`)
# ---------------------------------------------------------------------------
def render_am_violet_stage(
    frame_bgr: np.ndarray, progress: float, _frame_idx: int, event: Any, ctx: EffectRenderContext
) -> np.ndarray:
    """Deep palette-matched stage banner sliding down and unfolding into a 3D perspective stage."""
    h, w = frame_bgr.shape[:2]
    p = event.parameters or {}
    pc = _am_palette_colors()
    lines_raw = str(p.get("ribbon_lines") or "").strip()
    ribbon_lines = [s.strip() for s in lines_raw.split("|") if s.strip()][:3]
    stage_word = str(p.get("stage_word") or p.get("headline") or p.get("title") or "").strip()

    out = _amethyst_lilac_bgr(w, h, 0.0, 0.0).copy()
    canvas = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(canvas, "RGBA")
    base_dim = min(w, h)
    cx = w * 0.5

    slide = _ease_out5(_clamp01(progress / 0.38))
    bw = int(w * (0.40 if h >= w else 0.32))
    bx1, bx2 = int(cx - bw * 0.5), int(cx + bw * 0.5)
    ribbon_bot = int(h * 0.45 * slide)
    plat_bot = int(h * (0.45 + 0.18 * slide))

    p_c = pc["primary"]
    s_c = pc["secondary"]
    a_c = pc["accent"]
    draw.rectangle((bx1 + 10, 0, bx2 + 12, ribbon_bot), fill=(0, 0, 0, 80))
    draw.rectangle((bx1, 0, bx2, ribbon_bot), fill=(p_c[0], p_c[1], p_c[2], 255))

    if slide > 0.12:
        trap = [(bx1, ribbon_bot), (bx2, ribbon_bot), (w, plat_bot), (0, plat_bot)]
        draw.polygon(trap, fill=(a_c[0], a_c[1], a_c[2], 240))
        draw.rectangle((0, plat_bot, w, h), fill=(s_c[0], s_c[1], s_c[2], 255))
        draw.line([(bx1, ribbon_bot), (bx2, ribbon_bot)], fill=(255, 255, 255, 170), width=2)
        draw.line([(0, plat_bot), (w, plat_bot)], fill=(255, 255, 255, 140), width=2)

    # Stacked uppercase white Inter lines centered inside the vertical ribbon
    if ribbon_lines and slide > 0.25:
        ty = int(h * 0.16)
        line_gap = max(8, int(base_dim * 0.022))
        for idx, line in enumerate(ribbon_lines):
            lp = _ease_out3(_clamp01((progress - 0.10 - idx * 0.09) / 0.22))
            lh = _draw_am_kicker(
                canvas,
                cx,
                ty,
                line,
                bw * 0.88,
                int(base_dim * 0.058),
                on_violet=True,
                caps=True,
                opacity=lp,
            )
            ty += lh + line_gap

    # Giant crisp shadowed white Bodoni Italic display word safely fitted inside stage width (zero edge clip!)
    word_y = int(plat_bot - base_dim * 0.21)
    _draw_am_display_word(
        canvas,
        cx,
        word_y,
        stage_word,
        w * 0.78,
        int(base_dim * 0.19),
        fill_mode="white",
        wipe_progress=_clamp01((progress - 0.16) / 0.34),
        squeeze_x=0.84,
    )

    # Bright star glint at upper-right corner of the white display word
    g_p = math.sin(math.pi * _clamp01((progress - 0.56) / 0.36))
    _draw_star_glint(canvas, cx + w * 0.22, word_y + base_dim * 0.04, base_dim * 0.085, g_p)

    comp = alpha_composite_bgr_over_rgba(out, canvas)
    return _apply_white_bloom(comp, progress)


# ---------------------------------------------------------------------------
# 3. Amethyst: Exploded 3D Glass Stack (`am_exploded_glass_stack`)
# ---------------------------------------------------------------------------
def _make_isometric_pane(
    pane_w: int,
    pane_h: int,
    content_fn: Any,
    tilt_deg: float = 34.0,
    squash_y: float = 0.56,
) -> Image.Image:
    """Render a frosted glass poster card and project it into isometric 3D exploded perspective."""
    card = Image.new("RGBA", (pane_w, pane_h), (0, 0, 0, 0))
    d = ImageDraw.Draw(card, "RGBA")
    rad = max(14, int(pane_w * 0.08))
    d.rounded_rectangle(
        (2, 2, pane_w - 3, pane_h - 3),
        radius=rad,
        fill=(242, 232, 252, 165),
        outline=(180, 148, 218, 225),
        width=max(2, int(pane_w * 0.012)),
    )
    content_fn(card, d, pane_w, pane_h)
    rot = card.rotate(tilt_deg, resample=Image.Resampling.BICUBIC, expand=True)
    iso_h = max(16, int(round(rot.height * squash_y)))
    return rot.resize((rot.width, iso_h), Image.Resampling.LANCZOS)


def render_am_exploded_glass_stack(
    frame_bgr: np.ndarray, progress: float, _frame_idx: int, event: Any, ctx: EffectRenderContext
) -> np.ndarray:
    """3D exploded poster stack pulling apart into 3 palette-harmonized glass panes."""
    h, w = frame_bgr.shape[:2]
    p = event.parameters or {}
    pc = _am_palette_colors()
    display_word = str(p.get("display_word") or p.get("headline") or "").strip()
    subtitle = str(p.get("subtitle") or "").strip()
    # Never print hardcoded filler labels ("BRAND", "PREMIUM", "GRID + LIGHT") if absent!
    _raw_lbls = [
        str(p.get("label_bottom") or "").strip().upper(),
        str(p.get("label_mid") or "").strip().upper(),
        str(p.get("label_top") or "").strip().upper(),
    ]
    labels = [lb if lb not in ("BRAND", "PREMIUM", "GRID + LIGHT", "GLASS 3D", "THE WORD") else "" for lb in _raw_lbls]
    raw_pw = str(p.get("pane_word") or display_word or "").strip().upper()[:10]
    pane_word = "" if raw_pw in ("BRAND", "PREMIUM", "STUDIO", "EXACTLY") else raw_pw

    out = _amethyst_lilac_bgr(w, h, 0.14, 0.42).copy()
    canvas = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    base_dim = min(w, h)
    cx = w * 0.5

    _draw_radial_glow(canvas, cx, h * 0.65, base_dim * 0.56, rgb=pc["glow"], max_alpha=105)

    # Top display word + subtitle
    top_y = h * (0.14 if h >= w else 0.08)
    wh = _draw_am_display_word(
        canvas,
        cx,
        top_y,
        display_word,
        w * 0.88,
        int(base_dim * 0.19),
        fill_mode="grad",
        wipe_progress=_clamp01((progress - 0.04) / 0.36),
    )
    if subtitle:
        _draw_am_kicker(
            canvas,
            cx,
            top_y + wh + 6,
            subtitle,
            w * 0.82,
            int(base_dim * 0.048),
            on_violet=pc["is_dark"],
            opacity=_ease_out3(_clamp01((progress - 0.10) / 0.26)),
        )

    # 3 exploded panes pulling apart smoothly
    spread = _ease_out5(_clamp01((progress - 0.12) / 0.42))
    pw = int(base_dim * (0.42 if h >= w else 0.34))
    ph = int(pw * 1.18)
    stack_cy = h * (0.66 if h >= w else 0.66)
    gap = base_dim * (0.20 if h >= w else 0.16) * (0.18 + 0.82 * spread)
    morph = p.get("_morph") if isinstance(p.get("_morph"), dict) else {}
    m_vec_id = str(morph.get("vector_id") or "")

    def _draw_grid_pane(im: Image.Image, d: ImageDraw.ImageDraw, cw: int, ch: int) -> None:
        step = max(16, cw // 6)
        gc = pc["grid"]
        for gx in range(step, cw, step):
            d.line([(gx, 8), (gx, ch - 8)], fill=(gc[0], gc[1], gc[2], 130), width=1)
        for gy in range(step, ch, step):
            d.line([(8, gy), (cw - 8, gy)], fill=(gc[0], gc[1], gc[2], 130), width=1)

    def _draw_gem_pane(im: Image.Image, _d: ImageDraw.ImageDraw, cw: int, ch: int) -> None:
        if m_vec_id:
            from app.core.skill_morph_engine import paste_animated_vault_vector

            pr_h = f"#{pc['primary'][0]:02x}{pc['primary'][1]:02x}{pc['primary'][2]:02x}"
            sc_h = f"#{pc['secondary'][0]:02x}{pc['secondary'][1]:02x}{pc['secondary'][2]:02x}"
            ac_h = f"#{pc['accent'][0]:02x}{pc['accent'][1]:02x}{pc['accent'][2]:02x}"
            if paste_animated_vault_vector(
                im,
                m_vec_id,
                cw * 0.5,
                ch * 0.5,
                int(cw * 0.78),
                progress,
                _frame_idx,
                motion=str(morph.get("vector_motion") or "float_bob"),
                finish="sticker_diecut",
                primary_hex=ac_h,
                secondary_hex=sc_h,
                accent_hex=pr_h,
            ):
                return
        g_img = _get_glass_image("gem", progress, use_turntable=True)
        if g_img is not None:
            _paste_glass_object(im, g_img, cw * 0.5, ch * 0.5, int(cw * 0.72), angle_deg=0.0, shadow_alpha=24)

    def _draw_word_pane(im: Image.Image, _d: ImageDraw.ImageDraw, cw: int, ch: int) -> None:
        if pane_word:
            _draw_am_display_word(im, cw * 0.5, ch * 0.34, pane_word, cw * 0.86, int(cw * 0.28), fill_mode="grad")

    pane_specs = [
        (_draw_grid_pane, stack_cy + gap, "left", labels[0]),
        (_draw_gem_pane, stack_cy, "right", labels[1]),
        (_draw_word_pane, stack_cy - gap, "left", labels[2]),
    ]

    draw = ImageDraw.Draw(canvas, "RGBA")
    f_lbl = _load_am_font("sans", max(10, int(base_dim * 0.028)), weight=700)
    lbl_col = pc["ink_muted"]
    for idx, (fn, py, side, lbl) in enumerate(pane_specs):
        pane = _make_isometric_pane(pw, ph, fn)
        sh = Image.new("RGBA", pane.size, (10, 14, 24, 0))
        sh.putalpha(pane.split()[3].point(lambda v: int(v * 0.22)))
        sh = sh.filter(ImageFilter.GaussianBlur(radius=6))
        px = int(round(cx - pane.width * 0.5))
        pyi = int(round(py - pane.height * 0.5))
        canvas.alpha_composite(sh, (px, pyi + 8))
        canvas.alpha_composite(pane, (px, pyi))

        lp = _ease_out3(_clamp01((progress - 0.25 - idx * 0.10) / 0.22))
        if lp > 0.05 and lbl:
            draw = ImageDraw.Draw(canvas, "RGBA")
            if side == "left":
                x_to = cx - pane.width * 0.28
                x_from = max(14, w * 0.07)
                bb = draw.textbbox((0, 0), lbl, font=f_lbl)
                draw.text(
                    (x_from, py - (bb[3] - bb[1]) - 6),
                    lbl,
                    font=f_lbl,
                    fill=(lbl_col[0], lbl_col[1], lbl_col[2], int(235 * lp)),
                )
                lx0, lx1 = x_from + (bb[2] - bb[0]) + 6, x_to
            else:
                x_to = cx + pane.width * 0.28
                bb = draw.textbbox((0, 0), lbl, font=f_lbl)
                x_from = min(w - 14 - (bb[2] - bb[0]), w * 0.93 - (bb[2] - bb[0]))
                draw.text(
                    (x_from, py - (bb[3] - bb[1]) - 6),
                    lbl,
                    font=f_lbl,
                    fill=(lbl_col[0], lbl_col[1], lbl_col[2], int(235 * lp)),
                )
                lx0, lx1 = x_to, x_from - 6
            steps = 12
            ac_rgb = pc["accent"]
            for s_i in range(int(steps * lp)):
                u = s_i / float(steps)
                dx = lx0 + (lx1 - lx0) * u
                draw.ellipse(
                    (dx - 1.5, py - 1.5, dx + 1.5, py + 1.5),
                    fill=(ac_rgb[0], ac_rgb[1], ac_rgb[2], int(210 * lp)),
                )

    comp = alpha_composite_bgr_over_rgba(out, canvas)
    return _apply_white_bloom(comp, progress)


# ---------------------------------------------------------------------------
# 4. Amethyst: Palette-Harmonized Hero Silhouette Row (`am_hero_silhouette_row`)
# ---------------------------------------------------------------------------
def _tint_silhouette_violet(img: Image.Image) -> Image.Image:
    """Recolor a black CC0 silhouette into a luminous vertical active-palette gradient."""
    pc = _am_palette_colors()
    c_top = pc["accent"] if pc["active"] else (166, 84, 234)
    c_bot = pc["primary"] if pc["active"] else (107, 21, 188)
    w, h = img.size
    a = np.array(img.split()[3], dtype=np.uint8)
    y = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None]
    out = np.zeros((h, w, 4), dtype=np.uint8)
    out[:, :, 0] = np.clip(c_top[0] * (1.0 - y) + c_bot[0] * y, 0, 255).astype(np.uint8)
    out[:, :, 1] = np.clip(c_top[1] * (1.0 - y) + c_bot[1] * y, 0, 255).astype(np.uint8)
    out[:, :, 2] = np.clip(c_top[2] * (1.0 - y) + c_bot[2] * y, 0, 255).astype(np.uint8)
    out[:, :, 3] = a
    return Image.fromarray(out, mode="RGBA")


def render_am_hero_silhouette_row(
    frame_bgr: np.ndarray, progress: float, _frame_idx: int, event: Any, ctx: EffectRenderContext
) -> np.ndarray:
    """Row of 5 CC0 human bust silhouettes rising from bottom with the center hero illuminated in active palette."""
    h, w = frame_bgr.shape[:2]
    p = event.parameters or {}
    pc = _am_palette_colors()
    kicker = str(p.get("kicker") or "").strip()
    display_word = str(p.get("display_word") or p.get("headline") or "").strip()

    out = _amethyst_lilac_bgr(w, h, 0.16, 0.48).copy()
    canvas = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    base_dim = min(w, h)
    cx = w * 0.5

    _draw_radial_glow(canvas, cx, h * 0.72, base_dim * 0.58, rgb=pc["glow"], max_alpha=125)

    ky = h * (0.18 if h >= w else 0.10)
    kh = _draw_am_kicker(
        canvas,
        cx,
        ky,
        kicker,
        w * 0.86,
        int(base_dim * 0.050),
        on_violet=pc["is_dark"],
        opacity=_ease_out3(_clamp01(progress / 0.24)),
    )
    _draw_am_display_word(
        canvas,
        cx,
        ky + kh + 8,
        display_word,
        w * 0.88,
        int(base_dim * 0.22),
        fill_mode="grad",
        wipe_progress=_clamp01((progress - 0.08) / 0.40),
    )

    # 5 rising bust silhouettes: side ones black, middle hero violet & slightly taller/in-front
    bust_files = ["bust2.webp", "bust1.webp", "bust4.webp", "bust3.webp", "bust5.webp"]
    draw_order = [0, 4, 1, 3, 2]  # center hero (index 2) drawn last so it stands cleanly in front!
    gap = w * (0.23 if h >= w else 0.16)
    base_h = int(h * (0.48 if h >= w else 0.52))

    for idx in draw_order:
        im = _load_rgba_asset(str(AM_PEOPLE_DIR / bust_files[idx]))
        if im is None:
            continue
        is_hero = idx == 2
        if is_hero:
            im = _tint_silhouette_violet(im)
        scale_h = int(base_h * (1.06 if is_hero else 0.88))
        scale_w = max(16, int(round(scale_h * (im.width / float(max(1, im.height))))))
        im_r = im.resize((scale_w, scale_h), Image.Resampling.LANCZOS)

        stagger = abs(idx - 2) * 0.07
        rise = _ease_out5(_clamp01((progress - stagger) / 0.36))
        sx = int(round(cx + (idx - 2) * gap - scale_w * 0.5))
        sy = int(round(h - scale_h * 0.96 + (1.0 - rise) * h * 0.42))
        canvas.alpha_composite(im_r, (sx, sy))

    _draw_blurred_petal(canvas, w * 0.98, h * 0.09, base_dim * 0.22, 48.0 + progress * 20.0, arms=4, blur_px=11.0)
    comp = alpha_composite_bgr_over_rgba(out, canvas)
    return _apply_white_bloom(comp, progress)


# ---------------------------------------------------------------------------
# 5. Amethyst: Perspective Walking Crowd Path (`am_walking_crowd_path`)
# ---------------------------------------------------------------------------
def render_am_walking_crowd_path(
    frame_bgr: np.ndarray, progress: float, _frame_idx: int, event: Any, ctx: EffectRenderContext
) -> np.ndarray:
    """Winding S-curve stream of tiny walking CC0 silhouettes receding into the distant lavender horizon."""
    h, w = frame_bgr.shape[:2]
    p = event.parameters or {}
    kicker = str(p.get("kicker", "all the way to")).strip()
    display_word = str(p.get("display_word", "THE END")).strip()

    out = _amethyst_lilac_bgr(w, h, 0.14, 0.42).copy()
    canvas = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    base_dim = min(w, h)
    cx = w * 0.5

    ky = h * (0.15 if h >= w else 0.09)
    kh = _draw_am_kicker(
        canvas, cx, ky, kicker, w * 0.84, int(base_dim * 0.048), opacity=_ease_out3(_clamp01(progress / 0.24))
    )
    _draw_am_display_word(
        canvas,
        cx,
        ky + kh + 6,
        display_word,
        w * 0.88,
        int(base_dim * 0.20),
        fill_mode="grad",
        wipe_progress=_clamp01((progress - 0.08) / 0.40),
    )

    walkers = [_load_rgba_asset(str(AM_PEOPLE_DIR / f"walk{k}.webp")) for k in (1, 2, 3)]
    walkers = [im for im in walkers if im is not None]
    if walkers:
        # Draw far-to-near (depth u = 1.0 far horizon -> 0.0 near foreground) along winding S-curve
        rng = np.random.default_rng(42)
        n_walkers = 95
        u_vals = np.linspace(0.98, 0.02, n_walkers)
        lat_jit = rng.uniform(-1.0, 1.0, n_walkers)
        kind_idx = rng.integers(0, len(walkers), n_walkers)
        reveal = _ease_out3(_clamp01(progress / 0.52))

        for i, u_base in enumerate(u_vals):
            if (1.0 - u_base) > reveal + 0.15:
                continue
            u = (u_base + progress * 0.06) % 1.0
            # S-curve winding from bottom-center up toward top-right horizon
            py = h * (0.98 - u * 0.80)
            curve_x = cx + w * (-0.10 + 0.34 * (u**1.35) + 0.12 * math.sin(u * math.pi * 2.2))
            spread = w * (0.16 * (1.0 - u * 0.82))
            px = curve_x + lat_jit[i] * spread

            wh = max(7, int(base_dim * (0.20 * ((1.0 - u) ** 1.35) + 0.022)))
            src_im = walkers[int(kind_idx[i])]
            ww = max(4, int(round(wh * (src_im.width / float(max(1, src_im.height))))))
            im_r = src_im.resize((ww, wh), Image.Resampling.BILINEAR)

            # Atmospheric lavender haze fades distant walkers gently
            alpha_scale = 0.22 + 0.68 * (1.0 - u)
            arr = np.array(im_r)
            # Soft slate-violet grey silhouette tint
            arr[:, :, 0] = int(96 + 85 * u)
            arr[:, :, 1] = int(84 + 78 * u)
            arr[:, :, 2] = int(112 + 88 * u)
            arr[:, :, 3] = np.clip(arr[:, :, 3].astype(np.float32) * alpha_scale, 0, 255).astype(np.uint8)
            canvas.alpha_composite(Image.fromarray(arr, mode="RGBA"), (int(px - ww * 0.5), int(py - wh)))

    _draw_blurred_petal(canvas, w * 0.98, h * 0.94, base_dim * 0.24, 35.0 + progress * 20.0, arms=4, blur_px=12.0)
    comp = alpha_composite_bgr_over_rgba(out, canvas)
    return _apply_white_bloom(comp, progress)


# ---------------------------------------------------------------------------
# 6. Amethyst: Real-Color Speaker with Behind-Head Lavender & 3D Glass (`am_behind_head_glass`)
# ---------------------------------------------------------------------------
def render_am_behind_head_glass(
    frame_bgr: np.ndarray, progress: float, _frame_idx: int, event: Any, ctx: EffectRenderContext
) -> np.ndarray:
    """Real-color foreground speaker cut-out over lavender dashed grid + floating 3D glass object behind head."""
    from app.core.adaptive_style_engine import compute_face_safe_layout, resolve_adaptive_style
    from app.services.visual_analysis import compute_foreground_mask

    h, w = frame_bgr.shape[:2]
    p = event.parameters or {}
    kicker = str(p.get("kicker", "built right")).strip()
    display_word = str(p.get("display_word", "BEHIND")).strip()
    glass_obj = str(p.get("glass_object", "crystal")).strip().lower()

    fbox = None
    if ctx.visual_analysis and ctx.visual_analysis.frames:
        t_cur = float(getattr(event, "start_sec", 0.0)) + progress * max(0.2, float(event.end_sec - event.start_sec))
        tel = min(ctx.visual_analysis.frames, key=lambda fr: abs(fr.timestamp_sec - t_cur))
        fbox = tel.face_box_norm

    ad = resolve_adaptive_style(frame_bgr, event, ctx)
    layout = compute_face_safe_layout(w, h, fbox)
    fg_mask = compute_foreground_mask(frame_bgr, face_box_norm=fbox)
    bg = _amethyst_lilac_bgr(w, h, 0.14, 0.56).copy()
    # In AI All-Combined / non-Amethyst modes, subtly harmonize the pastel backdrop with the video's theme!
    if ad.visual_style_mode != "amethyst_glass":
        tr, tg, tb, _ = hex_to_rgba(ad.backdrop_light_hex, 255)
        theme_tint = np.full_like(bg, (tb, tg, tr), dtype=np.uint8)
        bg = cv2.addWeighted(bg, 0.35, theme_tint, 0.65, 0)

    back_canvas = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    base_dim = min(w, h)
    cx = w * 0.5

    ar, ag, ab, _ = hex_to_rgba(ad.accent_hex, 255)
    glow_rgb = (178, 102, 248) if ad.visual_style_mode == "amethyst_glass" else (ar, ag, ab)
    _draw_radial_glow(back_canvas, cx, h * 0.48, base_dim * 0.62, rgb=glow_rgb, max_alpha=105)

    # Display title cleanly above the speaker's hairline (appears swiftly so early frames are crisp, never blank!)
    ky = max(h * 0.06, min(h * 0.11, layout.head_top_y - base_dim * 0.25))
    k_op = _ease_out3(_clamp01(0.35 + progress * 3.5))
    kh = _draw_am_kicker(back_canvas, cx, ky, kicker, w * 0.84, int(base_dim * 0.048), opacity=k_op)
    _draw_am_display_word(
        back_canvas,
        cx,
        ky + kh + 6,
        display_word,
        w * 0.90,
        int(base_dim * 0.20),
        fill_mode="grad",
        wipe_progress=_clamp01(0.28 + progress * 2.8),
        custom_gradient_hex=(
            None if ad.visual_style_mode == "amethyst_glass" else (ad.accent_hex, ad.backdrop_dark_hex)
        ),
    )

    # 3D glass accent floating cleanly in open right headspace above shoulder (or right third in 16:9!)
    rise = _ease_out5(_clamp01(progress / 0.30))
    obj_img = _get_glass_image(glass_obj, progress, use_turntable=True)
    if obj_img is not None:
        gx = layout.right_flank_x
        gy = layout.flank_y + (1.0 - rise) * h * 0.20 + math.sin(progress * 5.0) * 8.0
        _paste_glass_object(back_canvas, obj_img, gx, gy, int(base_dim * 0.32), angle_deg=10.0, blur_px=0.5)

    # Apply subtle entrance shimmer ONLY to the background behind the speaker (NEVER washing out the speaker's face!)
    bg_comp = _apply_white_bloom(alpha_composite_bgr_over_rgba(bg, back_canvas), progress, max_strength=0.14)

    # Composite real-color speaker strictly untouched on top of the lavender glass world!
    a3 = (fg_mask.astype(np.float32) / 255.0)[:, :, None]
    out = np.clip(frame_bgr.astype(np.float32) * a3 + bg_comp.astype(np.float32) * (1.0 - a3), 0, 255).astype(np.uint8)

    # Subtle foreground blurred violet corner petal in front of the speaker
    front_canvas = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    _draw_blurred_petal(front_canvas, w * 0.98, h * 0.92, base_dim * 0.22, 18.0 + progress * 20.0, arms=4, blur_px=12.0)
    return alpha_composite_bgr_over_rgba(out, front_canvas)


# ---------------------------------------------------------------------------
# 7. Amethyst: Anti-Gravity Float Collage / Red Strike (`am_antigravity_float_strike`)
# ---------------------------------------------------------------------------
def render_am_antigravity_float_strike(
    frame_bgr: np.ndarray, progress: float, _frame_idx: int, event: Any, ctx: EffectRenderContext
) -> np.ndarray:
    """Zero-gravity upward floating 3D glass collage OR bold crimson diagonal slash across a glass card/link."""
    h, w = frame_bgr.shape[:2]
    p = event.parameters or {}
    mode = str(p.get("mode", "float")).strip().lower()
    kicker = str(p.get("kicker", "effortless" if mode == "float" else "")).strip()
    display_word = str(p.get("display_word", "ANTIGRAVITY" if mode == "float" else "NO LIMITS")).strip()
    glass_obj = str(p.get("glass_object", "card")).strip().lower()

    out = _amethyst_lilac_bgr(w, h, 0.18, 0.52).copy()
    canvas = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    base_dim = min(w, h)
    cx = w * 0.5

    _draw_radial_glow(canvas, cx, h * 0.66, base_dim * 0.58, rgb=(175, 100, 246), max_alpha=115)

    ky = h * (0.20 if h >= w else 0.12)
    kh = 0
    if kicker:
        kh = _draw_am_kicker(
            canvas, cx, ky, kicker, w * 0.84, int(base_dim * 0.050), opacity=_ease_out3(_clamp01(progress / 0.24))
        )
    _draw_am_display_word(
        canvas,
        cx,
        ky + kh + (8 if kicker else 0),
        display_word,
        w * 0.90,
        int(base_dim * 0.185),
        fill_mode="red" if mode == "strike" else "grad",
        wipe_progress=_clamp01((progress - 0.05) / 0.38),
    )

    if mode == "strike":
        rise = _ease_out5(_clamp01(progress / 0.30))
        obj_img = _get_glass_image(glass_obj, progress, use_turntable=False)
        oy = h * 0.66 + (1.0 - rise) * h * 0.28
        if obj_img is not None:
            _paste_glass_object(canvas, obj_img, cx, oy, int(base_dim * 0.68), angle_deg=-10.0)
        # Bold animated crimson slash striking through the object
        sp = _ease_out3(_clamp01((progress - 0.32) / 0.28))
        if sp > 0.02:
            draw = ImageDraw.Draw(canvas, "RGBA")
            rad = base_dim * 0.34
            ang = math.radians(-18.0)
            x1, y1 = cx - math.cos(ang) * rad, oy - math.sin(ang) * rad
            x2 = x1 + (math.cos(ang) * rad * 2.0) * sp
            y2 = y1 + (math.sin(ang) * rad * 2.0) * sp
            sw = max(8, int(base_dim * 0.032))
            draw.line([(x1, y1 + 4), (x2, y2 + 4)], fill=(120, 10, 30, 80), width=sw + 4)
            draw.line([(x1, y1), (x2, y2)], fill=hex_to_rgba(AM_RED_HEX, 245), width=sw)
    else:
        # Zero-gravity floating 3D violet-glass ensemble drifting gently upward at varying depths
        specs = [
            ("gem", 0.27, 0.72, 0.35, -14.0, 0.09, 0.0),
            ("card", 0.74, 0.64, 0.38, 16.0, 0.11, 0.0),
            ("play", 0.52, 0.80, 0.33, 8.0, 0.13, 0.0),
            ("zero", 0.78, 0.86, 0.30, -8.0, 0.10, 0.5),
            ("crystal", 0.16, 0.90, 0.34, 12.0, 0.14, 4.5),
            ("crown", 0.84, 0.92, 0.32, -10.0, 0.15, 3.8),
        ]
        for obj_name, rx, ry, sw_f, rot0, drift_y, blur_v in specs:
            im = _get_glass_image(obj_name, progress, use_turntable=False)
            if im is not None:
                _paste_glass_object(
                    canvas,
                    im,
                    w * rx,
                    h * (ry - drift_y * progress),
                    int(base_dim * sw_f),
                    angle_deg=rot0 + progress * (10.0 if rot0 < 0 else -10.0),
                    blur_px=blur_v,
                    shadow_alpha=0 if blur_v > 2.0 else 36,
                )

    comp = alpha_composite_bgr_over_rgba(out, canvas)
    return _apply_white_bloom(comp, progress)


# ---------------------------------------------------------------------------
# 8. Amethyst: Glass Cursor Click & Ripple (`am_cursor_click_ripple`)
# ---------------------------------------------------------------------------
def render_am_cursor_click_ripple(
    frame_bgr: np.ndarray, progress: float, _frame_idx: int, event: Any, ctx: EffectRenderContext
) -> np.ndarray:
    """Thin orbit arcs + 3D glass cursor gliding in and clicking with concentric violet ripple rings."""
    h, w = frame_bgr.shape[:2]
    p = event.parameters or {}
    kicker = str(p.get("kicker", "ready to")).strip()
    display_word = str(p.get("display_word", "SHOW YOU")).strip()

    out = _amethyst_lilac_bgr(w, h, 0.20, 0.52).copy()
    canvas = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(canvas, "RGBA")
    base_dim = min(w, h)
    cx = w * 0.5

    # Thin architectural orbit arcs (one solid, one dashed) sweeping across the page
    arc_r = int(base_dim * 0.78)
    arc_cx, arc_cy = int(-w * 0.10), int(h * 0.68)
    arc_p = _ease_out3(_clamp01(progress / 0.45))
    if arc_p > 0.02:
        end_deg = int(-75 + 68 * arc_p)
        draw.arc(
            (arc_cx - arc_r, arc_cy - arc_r, arc_cx + arc_r, arc_cy + arc_r),
            start=-75,
            end=end_deg,
            fill=(152, 122, 188, 140),
            width=2,
        )
        r2 = int(arc_r * 1.07)
        for deg in range(-75, end_deg, 6):
            draw.arc(
                (arc_cx - r2, arc_cy - r2, arc_cx + r2, arc_cy + r2),
                start=deg,
                end=min(end_deg, deg + 3),
                fill=(152, 122, 188, 120),
                width=2,
            )

    _draw_radial_glow(canvas, cx, h * 0.64, base_dim * 0.52, rgb=(176, 104, 246), max_alpha=115)

    ky = h * (0.21 if h >= w else 0.13)
    kh = _draw_am_kicker(
        canvas, cx, ky, kicker, w * 0.84, int(base_dim * 0.050), opacity=_ease_out3(_clamp01(progress / 0.22))
    )
    _draw_am_display_word(
        canvas,
        cx,
        ky + kh + 8,
        display_word,
        w * 0.88,
        int(base_dim * 0.20),
        fill_mode="grad",
        wipe_progress=_clamp01((progress - 0.05) / 0.36),
    )

    # Expanding concentric violet ripples triggered at click moment (progress >= 0.45)
    click_t = _clamp01((progress - 0.45) / 0.45)
    target_x, target_y = cx - base_dim * 0.04, h * 0.52
    if click_t > 0.01:
        draw = ImageDraw.Draw(canvas, "RGBA")
        for ring_i in range(3):
            rp = _clamp01(click_t * 1.35 - ring_i * 0.22)
            if rp > 0.01:
                rr = int(base_dim * (0.04 + 0.24 * _ease_out3(rp)))
                ra = int(200 * (1.0 - rp) ** 1.3)
                draw.ellipse(
                    (target_x - rr, target_y - rr, target_x + rr, target_y + rr),
                    outline=(138, 46, 218, ra),
                    width=max(2, int(base_dim * 0.008 * (1.0 - rp * 0.5))),
                )

    # 3D violet-glass cursor gliding smoothly in and depressing slightly on click
    glide = _ease_out5(_clamp01(progress / 0.44))
    click_dip = math.sin(math.pi * _clamp01((progress - 0.44) / 0.18))
    cur_scale = 1.0 - 0.11 * click_dip
    cur_x = target_x + base_dim * 0.09 + (1.0 - glide) * w * 0.28
    cur_y = target_y + base_dim * 0.16 + (1.0 - glide) * h * 0.30
    cur_img = _get_glass_image("cursor", progress, use_turntable=False)
    if cur_img is not None:
        _paste_glass_object(
            canvas,
            cur_img,
            cur_x,
            cur_y,
            int(base_dim * 0.44 * cur_scale),
            angle_deg=-14.0 + (1.0 - glide) * 22.0,
            blur_px=(1.0 - glide) * 6.0,
        )

    _draw_star_glint(canvas, target_x, target_y, base_dim * 0.075, click_dip)
    _draw_blurred_petal(canvas, w * 0.98, h * 0.92, base_dim * 0.22, 16.0 + progress * 20.0, arms=4, blur_px=11.0)
    comp = alpha_composite_bgr_over_rgba(out, canvas)
    return _apply_white_bloom(comp, progress)


# ---------------------------------------------------------------------------
# Unified Dispatcher
# ---------------------------------------------------------------------------
AMETHYST_FRAME_RENDERERS: dict[str, Any] = {
    "am_glass_turntable_poster": render_am_glass_turntable_poster,
    "am_violet_stage": render_am_violet_stage,
    "am_exploded_glass_stack": render_am_exploded_glass_stack,
    "am_hero_silhouette_row": render_am_hero_silhouette_row,
    "am_walking_crowd_path": render_am_walking_crowd_path,
    "am_behind_head_glass": render_am_behind_head_glass,
    "am_antigravity_float_strike": render_am_antigravity_float_strike,
    "am_cursor_click_ripple": render_am_cursor_click_ripple,
}


def dispatch_amethyst_frame(
    skill_id: str,
    frame_bgr: np.ndarray,
    progress: float,
    frame_idx: int,
    event: Any,
    ctx: EffectRenderContext,
) -> np.ndarray:
    fn = AMETHYST_FRAME_RENDERERS.get(skill_id)
    if fn is None:
        return frame_bgr
    return fn(frame_bgr, progress, frame_idx, event, ctx)
