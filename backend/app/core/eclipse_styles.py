"""Native Python/OpenCV/Pillow renderers porting the MIT-licensed Eclipse Moving Posters Skill.

Attribution:
- Ported from the open-source Eclipse Skill (MIT License).
- Bundled monochrome cutout artworks in `backend/app/assets/eclipse/art/` are CC0 / Public Domain (see `CREDITS.txt`).
- Bundled `InterTight.woff2` is licensed under SIL Open Font License (`OFL.txt`).
- Bundled `face_detection_yunet_2023mar.onnx` is MIT-licensed.

Visual DNA:
- Strict 3-color editorial palette: Pure Black (#000000), Warm Light Vignette (#f6f4f5 -> #766d6d), and one
  Crimson Red (#d30d0f) — the ONLY other color on screen is the real-color speaker.
- Tight lowercase two-tier typography (`Inter Tight`, negative tracking, big line climbing into small line).
- Behind-the-head foreground compositing (red disc, dotted rings, flickering tungsten idea bulb, red solar eclipse).
- Continuous motion on every frame with whip-throw directional entries/exits and pinned editorial margin micro-type.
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
    hex_to_rgba,
)
from app.services.visual_analysis import compute_foreground_mask

ECLIPSE_ASSETS_DIR = Path(__file__).resolve().parent.parent / "assets" / "eclipse"
ECLIPSE_ART_DIR = ECLIPSE_ASSETS_DIR / "art"
ECLIPSE_FONT_PATH = ECLIPSE_ASSETS_DIR / "fonts" / "InterTight.woff2"

ECLIPSE_RED_HEX = "#d30d0f"
ECLIPSE_ART_CHOICES = (
    "reel",
    "bulb",
    "helmet",
    "watch_face",
    "hourglass",
    "chair",
    "bust",
    "saturn",
    "tv",
    "gramo",
    "magnet",
    "typew",
    "bino",
    "cine",
    "chimp",
    "diver",
    "stone",
    "eye0",
    "eye1",
    "panel",
    "hand",
    "buzz",
    "sr71",
)


def _clamp01(x: float) -> float:
    return max(0.0, min(1.0, float(x)))


def _ease_out_expo(x: float) -> float:
    u = _clamp01(x)
    return 1.0 if u >= 1.0 else 1.0 - math.pow(2.0, -10.0 * u)


def _ease_in5(x: float) -> float:
    u = _clamp01(x)
    return u**5


def _ease_io3(x: float) -> float:
    u = _clamp01(x)
    return 4.0 * u * u * u if u < 0.5 else 1.0 - ((-2.0 * u + 2.0) ** 3) / 2.0


@lru_cache(maxsize=96)
def _load_inter_tight(size: int, weight: int = 700) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    px = max(10, int(size))
    w_clamped = max(100, min(900, int(weight)))
    if ECLIPSE_FONT_PATH.is_file():
        try:
            f = ImageFont.truetype(str(ECLIPSE_FONT_PATH), px)
            try:
                f.set_variation_by_axes([w_clamped])
            except Exception:  # noqa: BLE001
                pass
            return f
        except Exception:  # noqa: BLE001
            pass
    for fallback in (
        "C:/Windows/Fonts/segoeuib.ttf" if w_clamped >= 600 else "C:/Windows/Fonts/segoeui.ttf",
        "C:/Windows/Fonts/arialbd.ttf" if w_clamped >= 600 else "C:/Windows/Fonts/arial.ttf",
    ):
        try:
            return ImageFont.truetype(fallback, px)
        except Exception:  # noqa: BLE001
            continue
    return ImageFont.load_default()


@lru_cache(maxsize=12)
def _light_ground_bgr(width: int, height: int) -> np.ndarray:
    """Eclipse warm-grey editorial radial vignette (#ffffff centre -> #dcd8d9 -> #766d6d corners)."""
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    rx = (xx - width * 0.50) / max(1.0, width * 0.78)
    ry = (yy - height * 0.46) / max(1.0, height * 0.56)
    dist = np.clip(np.sqrt(rx * rx + ry * ry), 0.0, 1.0)
    # Piecewise color stops matching eclipse.css `.light .ground` (in BGR)
    stops = np.array([0.0, 0.22, 0.46, 0.70, 0.90, 1.0], dtype=np.float32)
    b_vals = np.array([255, 245, 217, 173, 131, 109], dtype=np.float32)
    g_vals = np.array([255, 244, 216, 173, 131, 109], dtype=np.float32)
    r_vals = np.array([255, 246, 220, 179, 138, 118], dtype=np.float32)
    b = np.interp(dist, stops, b_vals)
    g = np.interp(dist, stops, g_vals)
    r = np.interp(dist, stops, r_vals)
    return np.stack([b, g, r], axis=-1).astype(np.uint8)


@lru_cache(maxsize=32)
def _load_art_rgba(art_name: str) -> Image.Image | None:
    clean = str(art_name or "reel").strip().lower().replace(".webp", "")
    path = ECLIPSE_ART_DIR / f"{clean}.webp"
    if not path.is_file():
        path = ECLIPSE_ART_DIR / "reel.webp"
    if not path.is_file():
        return None
    try:
        return Image.open(path).convert("RGBA")
    except Exception:  # noqa: BLE001
        return None


def _resolve_art_for_text(art_name: str, text_blob: str) -> str:
    clean = str(art_name or "auto").strip().lower().replace(".webp", "")
    if clean and clean != "auto" and (ECLIPSE_ART_DIR / f"{clean}.webp").is_file():
        return clean
    blob = (text_blob or "").lower()
    mapping = [
        (("idea", "think", "brain", "smart", "light", "bright", "insight"), "bulb"),
        (("time", "minute", "hour", "fast", "slow", "clock", "wait", "deadline"), "hourglass"),
        (("watch", "second", "schedule", "early", "late"), "watch_face"),
        (("deep", "under", "ocean", "dive", "focus", "immersion"), "helmet"),
        (("loud", "voice", "sound", "music", "audio", "speak", "talk"), "gramo"),
        (("attract", "magnet", "pull", "viral", "attention", "hook", "lead"), "magnet"),
        (("write", "script", "caption", "text", "story", "copy", "word"), "typew"),
        (("watch", "look", "see", "vision", "eye", "glare", "glass", "lens"), "bino"),
        (("screen", "tv", "video", "youtube", "channel", "news", "media"), "tv"),
        (("film", "edit", "cut", "camera", "shoot", "take", "reel", "movie"), "reel"),
        (("space", "scale", "huge", "grow", "3x", "10x", "future", "world", "orbit"), "saturn"),
        (("speed", "jet", "fast", "launch", "car", "auto", "engine"), "sr71"),
        (("nobody", "empty", "wait", "seat", "quit", "stop"), "chair"),
        (("human", "mind", "owner", "leader", "king", "trust", "statue"), "bust"),
        (("control", "system", "switch", "panel", "button", "autopilot"), "panel"),
    ]
    for kws, art_id in mapping:
        if any(kw in blob for kw in kws):
            return art_id
    return "reel"


def _camera_throw_offset(
    progress: float,
    w: int,
    h: int,
    direction: str = "right",
    duration_sec: float = 2.5,
) -> tuple[float, float, float]:
    """Return `(dx, dy, zoom)` implementing Eclipse's outExpo arrival + gentle push + in5 throw exit."""
    d_map = {"right": (1.0, 0.0), "left": (-1.0, 0.0), "up": (0.0, -1.0), "down": (0.0, 1.0)}
    vx, vy = d_map.get(direction, (1.0, 0.0))
    t = progress * max(0.4, duration_sec)
    in_dur = min(0.55, duration_sec * 0.28)
    out_dur = min(0.26, duration_sec * 0.16)

    dx = 0.0
    dy = 0.0
    if t < in_dur:
        k = 1.0 - _ease_out_expo(t / max(0.05, in_dur))
        amt = w * 0.48 if vx != 0 else h * 0.36
        dx -= vx * amt * k
        dy -= vy * amt * k

    left = max(0.0, duration_sec - t)
    if left < out_dur and duration_sec >= 0.9:
        k = _ease_in5(1.0 - left / max(0.05, out_dur))
        amt = w * 0.30 if vx != 0 else h * 0.30
        dx += vx * amt * k
        dy += vy * amt * k

    zoom = 1.0 + 0.03 * progress
    return dx, dy, zoom


def _draw_tight_text(
    draw: ImageDraw.ImageDraw,
    x: float,
    y: float,
    text: str,
    font: ImageFont.FreeTypeFont | ImageFont.ImageFont,
    fill: tuple[int, int, int, int],
    *,
    tracking_ratio: float = -0.045,
    shadow: bool = False,
) -> tuple[float, float]:
    """Render tight-tracked lowercase Inter Tight text matching Eclipse's `-0.06em` aesthetic."""
    if not text:
        return 0.0, 0.0
    font_size = getattr(font, "size", 48)
    kern_px = font_size * tracking_ratio
    cur_x = float(x)
    max_h = 0.0
    for ch in text:
        bb = draw.textbbox((0, 0), ch, font=font)
        cw = max(1, bb[2] - bb[0])
        ch_h = max(1, bb[3] - bb[1])
        max_h = max(max_h, float(ch_h))
        if shadow:
            draw.text((cur_x + 2, y + 4), ch, font=font, fill=(0, 0, 0, 125))
            draw.text((cur_x, y + 2), ch, font=font, fill=(0, 0, 0, 90))
        draw.text((cur_x, y), ch, font=font, fill=fill)
        adv = draw.textlength(ch, font=font) if hasattr(draw, "textlength") else float(cw)
        cur_x += adv + (0.0 if ch == " " else kern_px)
    return cur_x - float(x), max_h


def _measure_tight_text(
    draw: ImageDraw.ImageDraw,
    text: str,
    font: ImageFont.FreeTypeFont | ImageFont.ImageFont,
    tracking_ratio: float = -0.045,
) -> float:
    font_size = getattr(font, "size", 48)
    kern_px = font_size * tracking_ratio
    total = 0.0
    for ch in text:
        adv = draw.textlength(ch, font=font) if hasattr(draw, "textlength") else float(font_size * 0.52)
        total += adv + (0.0 if ch == " " else kern_px)
    return max(1.0, total)


def _fit_inter_tight(
    draw: ImageDraw.ImageDraw,
    text: str,
    max_w: float,
    target_px: int,
    weight: int = 700,
    min_px: int = 16,
) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    px = max(min_px, int(target_px))
    while px > min_px:
        f = _load_inter_tight(px, weight=weight)
        if _measure_tight_text(draw, text, f) <= max_w:
            return f
        px = max(min_px, int(px * 0.88))
    return _load_inter_tight(min_px, weight=weight)


def _draw_two_tier_eclipse_type(
    draw: ImageDraw.ImageDraw,
    cx: float,
    top_y: float,
    small_line: str,
    big_line: str,
    max_w: float,
    base_dim: int,
    *,
    color: tuple[int, int, int, int],
    progress: float,
    shadow: bool = False,
) -> None:
    """Eclipse signature overlapping 2-line lowercase typography (big line climbs into small line)."""
    small_clean = small_line.strip().lower()
    big_clean = big_line.strip().lower()
    if not small_clean and not big_clean:
        return

    sm_target = int(base_dim * 0.072)
    bg_target = int(base_dim * 0.132)
    f_sm = _fit_inter_tight(draw, small_clean or " ", max_w * 0.90, sm_target, weight=400, min_px=14)
    f_bg = _fit_inter_tight(draw, big_clean or " ", max_w * 0.96, bg_target, weight=700, min_px=20)

    # Word-rise staggered entrance (small lands first, big lands ~0.18 later)
    a_sm = _clamp01(progress / 0.24)
    a_bg = _clamp01((progress - 0.14) / 0.24)
    e_sm = 1.0 - ((1.0 - a_sm) ** 3)
    e_bg = 1.0 - ((1.0 - a_bg) ** 3)

    sm_w = _measure_tight_text(draw, small_clean, f_sm) if small_clean else 0.0
    bg_w = _measure_tight_text(draw, big_clean, f_bg) if big_clean else 0.0
    block_w = max(sm_w + int(getattr(f_sm, "size", 32) * 0.45), bg_w)
    left_x = cx - block_w * 0.5

    if small_clean and a_sm > 0.01:
        sm_col = (color[0], color[1], color[2], int(color[3] * a_sm))
        sm_x = left_x + getattr(f_sm, "size", 32) * 0.42
        sm_y = top_y + (1.0 - e_sm) * getattr(f_sm, "size", 32) * 0.26
        _draw_tight_text(draw, sm_x, sm_y, small_clean, f_sm, sm_col, shadow=shadow)

    if big_clean and a_bg > 0.01:
        bg_col = (color[0], color[1], color[2], int(color[3] * a_bg))
        overlap_y = top_y + (getattr(f_sm, "size", 32) * 0.66 if small_clean else 0.0)
        bg_y = overlap_y + (1.0 - e_bg) * getattr(f_bg, "size", 48) * 0.26
        _draw_tight_text(draw, left_x, bg_y, big_clean, f_bg, bg_col, shadow=shadow)


def _draw_dotted_ring(
    draw: ImageDraw.ImageDraw,
    cx: float,
    cy: float,
    radius: float,
    color: tuple[int, int, int, int],
    *,
    num_dots: int = 56,
    dot_r: float = 2.6,
    angle_deg: float = 0.0,
) -> None:
    rad0 = math.radians(angle_deg)
    for i in range(num_dots):
        ang = rad0 + (2.0 * math.pi * i) / max(1, num_dots)
        px = cx + math.cos(ang) * radius
        py = cy + math.sin(ang) * radius
        draw.ellipse((px - dot_r, py - dot_r, px + dot_r, py + dot_r), fill=color)


def _draw_corner_brackets(
    draw: ImageDraw.ImageDraw,
    w: int,
    h: int,
    color: tuple[int, int, int, int],
) -> None:
    """Eclipse dark-poster editorial hairline corner brackets (top-right + bottom-left)."""
    pad_x = max(12, int(w * 0.052))
    pad_y = max(12, int(h * 0.050))
    arm_x = max(24, int(w * 0.22))
    arm_y = max(28, int(h * 0.18))
    lw = max(1, int(min(w, h) * 0.0022))
    # Top-right bracket
    draw.rectangle((w - pad_x - arm_x, pad_y, w - pad_x, pad_y + lw), fill=color)
    draw.rectangle((w - pad_x - lw, pad_y, w - pad_x, pad_y + arm_y), fill=color)
    # Bottom-left bracket
    draw.rectangle((pad_x, h - pad_y - arm_y, pad_x + lw, h - pad_y), fill=color)
    draw.rectangle((pad_x, h - pad_y - lw, pad_x + arm_x, h - pad_y), fill=color)


def _draw_editorial_margins(
    draw: ImageDraw.ImageDraw,
    w: int,
    h: int,
    label: str,
    index_num: str,
    ink: tuple[int, int, int, int],
    progress: float,
) -> None:
    """Pinned Swiss-poster margin micro-type + rotating mini roundel badge."""
    pad_x = max(12, int(w * 0.068))
    pad_y = max(12, int(h * 0.056))
    f_micro = _load_inter_tight(max(9, int(min(w, h) * 0.018)), weight=700)
    lbl = (label or "ECLIPSE · 01").upper()[:28]
    draw.text((pad_x, pad_y), lbl, font=f_micro, fill=(ink[0], ink[1], ink[2], 210))

    # Top-right rotating editorial roundel
    rr = max(12, int(min(w, h) * 0.036))
    rcx = w - pad_x - rr
    rcy = pad_y + rr
    _draw_dotted_ring(
        draw,
        rcx,
        rcy,
        rr,
        (ink[0], ink[1], ink[2], 185),
        num_dots=18,
        dot_r=max(1.0, rr * 0.055),
        angle_deg=progress * 90.0,
    )
    f_num = _load_inter_tight(max(10, int(rr * 0.72)), weight=800)
    num_txt = str(index_num or "1")[:3]
    bb = draw.textbbox((0, 0), num_txt, font=f_num)
    draw.text(
        (rcx - (bb[2] - bb[0]) * 0.5, rcy - (bb[3] - bb[1]) * 0.58),
        num_txt,
        font=f_num,
        fill=(ink[0], ink[1], ink[2], 225),
    )


def _paste_art_cutout(
    canvas: Image.Image,
    art_name: str,
    cx: float,
    cy: float,
    target_w: int,
    *,
    angle_deg: float = 0.0,
    brightness: float = 1.0,
    drop_shadow: bool = True,
) -> None:
    im = _load_art_rgba(art_name)
    if im is None or target_w < 8:
        return
    ratio = target_w / float(max(1, im.width))
    tw = max(8, int(round(im.width * ratio)))
    th = max(8, int(round(im.height * ratio)))
    resized = im.resize((tw, th), Image.Resampling.LANCZOS)
    if abs(brightness - 1.0) > 0.02:
        arr = np.asarray(resized, dtype=np.float32)
        arr[:, :, :3] = np.clip(arr[:, :, :3] * brightness, 0, 255)
        resized = Image.fromarray(arr.astype(np.uint8), "RGBA")
    if abs(angle_deg) > 0.1:
        resized = resized.rotate(-angle_deg, resample=Image.Resampling.BICUBIC, expand=True)

    px = int(round(cx - resized.width * 0.5))
    py = int(round(cy - resized.height * 0.5))

    if drop_shadow:
        alpha = resized.getchannel("A")
        sh = Image.new("RGBA", resized.size, (0, 0, 0, 0))
        sh.paste((0, 0, 0, 115), (0, 0), alpha)
        sh = sh.filter(ImageFilter.GaussianBlur(radius=max(3, int(target_w * 0.024))))
        ox = -max(3, int(target_w * 0.022))
        oy = max(3, int(target_w * 0.020))
        canvas.alpha_composite(sh, (px + ox, py + oy))

    canvas.alpha_composite(resized, (px, py))


def _estimate_head_anchor(ctx: EffectRenderContext, event: Any, w: int, h: int) -> tuple[float, float, float]:
    """Return `(head_cx, head_cy, head_radius)` from YuNet telemetry or smart portrait/landscape fallback."""
    t_mid = float(getattr(event, "start_sec", 0.0))
    tel = ctx.telemetry_at(t_mid)
    if tel and tel.face_box_norm:
        fx, fy, fw, fh = tel.face_box_norm
        cx = (fx + 0.5 * fw) * w
        cy = (fy + 0.45 * fh) * h
        hr = max(min(w, h) * 0.14, max(fw * w, fh * h) * 0.65)
        return cx, cy, hr
    if h > w:
        return w * 0.50, h * 0.34, w * 0.24
    return w * 0.50, h * 0.38, h * 0.24


def _foreground_mask_for_eclipse(frame_bgr: np.ndarray, _ctx: EffectRenderContext, _event: Any) -> np.ndarray:
    """Extract clean soft speaker matte (`0..255`) so Eclipse graphics sit cleanly BEHIND the speaker's head."""
    mask = compute_foreground_mask(frame_bgr)
    k = max(3, int(min(frame_bgr.shape[:2]) * 0.012) | 1)
    return cv2.GaussianBlur(mask, (k, k), 0)


# ---------------------------------------------------------------------------
# 1. Eclipse: Light Moving Poster (`ec_poster_light`)
# ---------------------------------------------------------------------------
def render_ec_poster_light(
    frame_bgr: np.ndarray, progress: float, _frame_idx: int, event: Any, ctx: EffectRenderContext
) -> np.ndarray:
    h, w = frame_bgr.shape[:2]
    p = event.parameters or {}
    dur = max(0.5, float(event.end_sec - event.start_sec))
    from app.core.color_palettes import resolve_active_accent_hex

    red = hex_to_rgba(resolve_active_accent_hex(str(p.get("accent_hex") or ECLIPSE_RED_HEX)), 255)
    small_line = str(p.get("small_line", "one simple"))
    big_line = str(p.get("big_line", "shift"))
    margin_label = str(p.get("margin_label", "ECLIPSE · POSTER"))
    index_num = str(p.get("index_num", "1"))
    art_id = _resolve_art_for_text(str(p.get("art", "auto")), f"{small_line} {big_line} {margin_label}")
    throw_dir = str(p.get("throw_dir", "right"))

    out = _light_ground_bgr(w, h).copy()
    canvas = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(canvas, "RGBA")

    dx, dy, zoom = _camera_throw_offset(progress, w, h, direction=throw_dir, duration_sec=dur)
    base_dim = min(w, h)
    cx = w * 0.50
    obj_cy = h * (0.58 if h > w else 0.56)

    # Pinned margin type (d = 0)
    _draw_editorial_margins(draw, w, h, margin_label, index_num, (15, 14, 14, 255), progress)

    # Red disc + rotating dotted orbit ring (parallax d = 0.78)
    disc_r = base_dim * (0.31 if h > w else 0.30) * zoom
    disc_cx = cx - base_dim * 0.04 + dx * 0.78
    disc_cy = obj_cy - base_dim * 0.07 + dy * 0.78
    draw.ellipse((disc_cx - disc_r, disc_cy - disc_r, disc_cx + disc_r, disc_cy + disc_r), fill=red)
    _draw_dotted_ring(
        draw,
        cx + dx * 0.68,
        obj_cy + dy * 0.68,
        disc_r * 1.24,
        red,
        num_dots=56,
        dot_r=max(1.4, base_dim * 0.0032),
        angle_deg=progress * 28.0,
    )

    # Monochrome surreal cutout artwork (parallax d = 1.0, subtle spin/float)
    art_w = int(base_dim * (0.64 if h > w else 0.56) * zoom)
    spin_deg = progress * 22.0 if art_id in ("reel", "watch_face", "saturn") else math.sin(progress * math.pi) * 3.5
    _paste_art_cutout(
        canvas,
        art_id,
        cx + dx,
        obj_cy + base_dim * 0.03 + dy,
        art_w,
        angle_deg=spin_deg,
        drop_shadow=True,
    )

    # Overlapping two-tier lowercase typography (parallax d = 0.94)
    type_y = h * (0.19 if h > w else 0.14) + dy * 0.94
    _draw_two_tier_eclipse_type(
        draw,
        cx + dx * 0.94,
        type_y,
        small_line,
        big_line,
        w * 0.86,
        base_dim,
        color=(10, 9, 9, 255),
        progress=progress,
        shadow=False,
    )
    return alpha_composite_bgr_over_rgba(out, canvas)


# ---------------------------------------------------------------------------
# 2. Eclipse: Dark Moving Poster (`ec_poster_dark`)
# ---------------------------------------------------------------------------
def render_ec_poster_dark(
    frame_bgr: np.ndarray, progress: float, _frame_idx: int, event: Any, ctx: EffectRenderContext
) -> np.ndarray:
    h, w = frame_bgr.shape[:2]
    p = event.parameters or {}
    dur = max(0.5, float(event.end_sec - event.start_sec))
    from app.core.color_palettes import resolve_active_accent_hex

    red = hex_to_rgba(resolve_active_accent_hex(str(p.get("accent_hex") or ECLIPSE_RED_HEX)), 255)
    small_line = str(p.get("small_line", "go"))
    big_line = str(p.get("big_line", "deeper"))
    bg_word = str(p.get("bg_word") or big_line or "deeper").lower()
    margin_label = str(p.get("margin_label", "02 · ARCHIVE"))
    art_id = _resolve_art_for_text(str(p.get("art", "auto")), f"{small_line} {big_line} {bg_word}")
    throw_dir = str(p.get("throw_dir", "left"))

    out = np.zeros((h, w, 3), dtype=np.uint8)
    canvas = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(canvas, "RGBA")

    dx, dy, zoom = _camera_throw_offset(progress, w, h, direction=throw_dir, duration_sec=dur)
    base_dim = min(w, h)
    cx = w * 0.50

    # Hairline editorial corner brackets + micro label
    _draw_corner_brackets(draw, w, h, (242, 242, 242, 185))
    f_micro = _load_inter_tight(max(9, int(base_dim * 0.018)), weight=700)
    draw.text(
        (max(14, int(w * 0.068)), max(14, int(h * 0.056))),
        margin_label.upper()[:28],
        font=f_micro,
        fill=(240, 240, 240, 200),
    )

    # Giant scrolling dark-grey background marquee word behind the subject (d = 0.55)
    f_marq = _load_inter_tight(max(36, int(base_dim * 0.36)), weight=800)
    marq_str = f"{bg_word}  {bg_word}  {bg_word}"
    marq_x = -w * 0.15 - progress * w * 0.38 + dx * 0.55
    marq_y = h * 0.50 + dy * 0.55
    _draw_tight_text(draw, marq_x, marq_y, marq_str, f_marq, (84, 84, 84, 195), tracking_ratio=-0.05)

    # Single crisp red geometric accent dot (Eclipse dark-poster rule: 1 small red accent)
    dot_r = max(8, int(base_dim * 0.036))
    dot_x = w * 0.78 + dx * 0.82
    dot_y = h * (0.34 if h > w else 0.30) + dy * 0.82
    draw.ellipse((dot_x - dot_r, dot_y - dot_r, dot_x + dot_r, dot_y + dot_r), fill=red)

    # Cutout subject sitting cleanly in lower-center foreground
    art_w = int(base_dim * (0.68 if h > w else 0.56) * zoom)
    _paste_art_cutout(
        canvas,
        art_id,
        cx + dx,
        h * (0.66 if h > w else 0.62) + dy,
        art_w,
        brightness=0.92,
        drop_shadow=False,
    )

    # Crisp white overlapping two-tier lowercase type
    _draw_two_tier_eclipse_type(
        draw,
        cx + dx * 0.95,
        h * (0.18 if h > w else 0.14) + dy * 0.95,
        small_line,
        big_line,
        w * 0.86,
        base_dim,
        color=(255, 255, 255, 255),
        progress=progress,
        shadow=True,
    )
    return alpha_composite_bgr_over_rgba(out, canvas)


# ---------------------------------------------------------------------------
# 3. Eclipse: Behind-Head Red Disc (`ec_behind_head_disc`)
# ---------------------------------------------------------------------------
def render_ec_behind_head_disc(
    frame_bgr: np.ndarray, progress: float, _frame_idx: int, event: Any, ctx: EffectRenderContext
) -> np.ndarray:
    """Real-color speaker preserved in foreground with adaptive disc & rotating dotted ring BEHIND head."""
    from app.core.adaptive_style_engine import compute_face_safe_layout, resolve_adaptive_style

    h, w = frame_bgr.shape[:2]
    p = event.parameters or {}
    ad = resolve_adaptive_style(frame_bgr, event, ctx, default_accent_hex=ECLIPSE_RED_HEX)
    disc_hex = (
        str(p.get("accent_hex") or ECLIPSE_RED_HEX) if ad.visual_style_mode == "eclipse_editorial" else ad.accent_hex
    )
    red = hex_to_rgba(disc_hex, 255)
    small_line = str(p.get("small_line", "things go"))
    big_line = str(p.get("big_line", "behind"))
    margin_label = str(p.get("margin_label", "THE ROOM · REAL COLOUR"))

    head_cx, head_cy, head_r = _estimate_head_anchor(ctx, event, w, h)
    tel = ctx.telemetry_at(float(getattr(event, "start_sec", 0.0)))
    fbox = list(tel.face_box_norm) if (tel and tel.face_box_norm) else None
    layout = compute_face_safe_layout(w, h, fbox)
    base_dim = min(w, h)
    enter = _ease_out_expo(_clamp01(progress * 3.0))

    # Layer 1: Behind-the-head canvas (drawn over original room background)
    back_canvas = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    bdraw = ImageDraw.Draw(back_canvas, "RGBA")
    disc_r = max(head_r * 1.48, base_dim * 0.30) * (0.55 + 0.45 * enter)
    bdraw.ellipse((head_cx - disc_r, head_cy - disc_r, head_cx + disc_r, head_cy + disc_r), fill=red)
    _draw_dotted_ring(
        bdraw,
        head_cx,
        head_cy,
        disc_r * 1.18,
        red,
        num_dots=64,
        dot_r=max(1.4, base_dim * 0.0032),
        angle_deg=progress * 36.0,
    )

    # Composite behind-head graphics onto room, then lay the real-color foreground speaker back ON TOP!
    room_with_disc = alpha_composite_bgr_over_rgba(frame_bgr, back_canvas)
    fg_mask = _foreground_mask_for_eclipse(frame_bgr, ctx, event)
    out = composite_foreground_over(room_with_disc, frame_bgr, fg_mask)

    # Layer 3: Place editorial text cleanly in open UPPER wall space (NEVER colliding with chin or bottom subtitles!)
    fg_canvas = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    fdraw = ImageDraw.Draw(fg_canvas, "RGBA")
    f_micro = _load_inter_tight(max(9, int(base_dim * 0.018)), weight=700)
    micro_fill = ad.text_on_video_rgba if ad.is_light_bg else (250, 250, 250, 215)
    fdraw.text(
        (max(12, int(w * 0.065)), max(12, int(h * 0.048))),
        margin_label.upper()[:30],
        font=f_micro,
        fill=micro_fill,
    )
    if small_line.strip() or big_line.strip():
        cap_y = max(h * 0.085, min(h * 0.14, layout.head_top_y - base_dim * 0.24))
        text_fill = ad.text_on_video_rgba if ad.is_light_bg else (255, 255, 255, 255)
        # Ensure crisp fast entrance so early frames (progress ~0.04) never show faint ghost grey text on white walls!
        _draw_two_tier_eclipse_type(
            fdraw,
            w * 0.50,
            cap_y,
            small_line,
            big_line,
            w * 0.84,
            base_dim,
            color=text_fill,
            progress=max(0.28, progress),
            shadow=not ad.is_light_bg,
        )
    return alpha_composite_bgr_over_rgba(out, fg_canvas)


# ---------------------------------------------------------------------------
# 4. Eclipse: Idea Bulb Behind Head (`ec_idea_bulb`)
# ---------------------------------------------------------------------------
def render_ec_idea_bulb(
    frame_bgr: np.ndarray, progress: float, _frame_idx: int, event: Any, ctx: EffectRenderContext
) -> np.ndarray:
    """Dark Eclipse poster with real-color speaker & vintage light bulb flickering ON above/behind head."""
    h, w = frame_bgr.shape[:2]
    p = event.parameters or {}
    small_line = str(p.get("small_line") or "").strip()
    big_line = str(p.get("big_line") or p.get("headline") or "").strip()
    raw_ml = str(p.get("margin_label") or "").strip()
    margin_label = "" if raw_ml.upper() in ("IDEA NO. 041", "ECLIPSE · POSTER") else raw_ml

    head_cx, head_cy, head_r = _estimate_head_anchor(ctx, event, w, h)
    base_dim = min(w, h)

    # Flicker curve matching Eclipse's `MAKE.filament`
    a = progress - 0.22
    if a <= 0:
        glow = 0.0
    elif a < 0.06:
        glow = 0.85
    elif a < 0.11:
        glow = 0.16
    elif a < 0.16:
        glow = 0.78
    elif a < 0.21:
        glow = 0.24
    else:
        glow = 0.92 + 0.08 * math.sin(a * 24.0)

    # Dark dramatic backdrop behind real-color speaker
    bg = (frame_bgr.astype(np.float32) * 0.14).astype(np.uint8)
    back_canvas = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    bdraw = ImageDraw.Draw(back_canvas, "RGBA")

    bulb_cx = head_cx
    bulb_cy = max(int(h * 0.13), int(head_cy - head_r * 1.15))
    bulb_w = int(base_dim * 0.34)

    # Radial tungsten bloom when bulb switches on
    if glow > 0.02:
        bloom_r = int(base_dim * 0.44)
        bloom = Image.new("RGBA", (bloom_r * 2, bloom_r * 2), (0, 0, 0, 0))
        bd = ImageDraw.Draw(bloom, "RGBA")
        for step in range(8, 0, -1):
            frac = step / 8.0
            rad = int(bloom_r * frac)
            alpha = int(min(220, glow * (1.0 - frac * 0.82) * 180))
            col = (255, int(245 - frac * 65), int(235 - frac * 110), alpha)
            bd.ellipse((bloom_r - rad, bloom_r - rad, bloom_r + rad, bloom_r + rad), fill=col)
        bloom = bloom.filter(ImageFilter.GaussianBlur(radius=max(6, bloom_r // 8)))
        back_canvas.alpha_composite(bloom, (int(bulb_cx - bloom_r), int(bulb_cy - bloom_r)))

    morph = p.get("_morph") if isinstance(p.get("_morph"), dict) else {}
    m_vec_id = str(morph.get("vector_id") or "")
    if m_vec_id and m_vec_id != "idea_bulb":
        from app.core.color_palettes import resolve_active_accent_hex
        from app.core.skill_morph_engine import paste_animated_vault_vector

        acc_h = resolve_active_accent_hex(str(p.get("accent_hex") or "#F59E0B"))
        paste_animated_vault_vector(
            back_canvas,
            m_vec_id,
            bulb_cx,
            bulb_cy,
            bulb_w,
            progress,
            _frame_idx,
            motion=str(morph.get("vector_motion") or "float_bob"),
            finish=str(morph.get("surface_finish") or "sticker_diecut"),
            primary_hex=acc_h,
            secondary_hex="#38BDF8",
            accent_hex="#F43F5E",
        )
    else:
        _paste_art_cutout(
            back_canvas,
            "bulb",
            bulb_cx,
            bulb_cy,
            bulb_w,
            brightness=0.38 + 0.92 * glow,
            drop_shadow=False,
        )
    _draw_corner_brackets(bdraw, w, h, (240, 240, 240, 170))

    room_with_bulb = alpha_composite_bgr_over_rgba(bg, back_canvas)
    fg_mask = _foreground_mask_for_eclipse(frame_bgr, ctx, event)
    out = composite_foreground_over(room_with_bulb, frame_bgr, fg_mask)

    fg_canvas = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    fdraw = ImageDraw.Draw(fg_canvas, "RGBA")
    f_micro = _load_inter_tight(max(9, int(base_dim * 0.018)), weight=700)
    fdraw.text(
        (max(12, int(w * 0.065)), max(12, int(h * 0.055))),
        margin_label.upper()[:28],
        font=f_micro,
        fill=(235, 235, 235, 210),
    )
    if small_line.strip() or big_line.strip():
        _draw_two_tier_eclipse_type(
            fdraw,
            w * 0.50,
            h * (0.66 if h > w else 0.62),
            small_line,
            big_line,
            w * 0.84,
            base_dim,
            color=(255, 255, 255, 255),
            progress=progress,
            shadow=True,
        )
    return alpha_composite_bgr_over_rgba(out, fg_canvas)


# ---------------------------------------------------------------------------
# 5. Eclipse: Red Eclipse Finale (`ec_red_eclipse`)
# ---------------------------------------------------------------------------
def render_ec_red_eclipse(
    frame_bgr: np.ndarray, progress: float, _frame_idx: int, event: Any, ctx: EffectRenderContext
) -> np.ndarray:
    """Signature Eclipse finale: light ground fades to black as black moon closes over red disc with solar corona."""
    h, w = frame_bgr.shape[:2]
    p = event.parameters or {}
    from app.core.color_palettes import resolve_active_accent_hex

    red = hex_to_rgba(resolve_active_accent_hex(str(p.get("accent_hex") or ECLIPSE_RED_HEX)), 255)
    small_line = str(p.get("small_line", "the"))
    big_line = str(p.get("big_line", "eclipse"))

    head_cx, head_cy, head_r = _estimate_head_anchor(ctx, event, w, h)
    base_dim = min(w, h)
    disc_r = max(head_r * 1.50, base_dim * 0.34)

    # Phase 1: light ground fades smoothly to pitch black as the eclipse reaches totality
    dark_k = _ease_io3(_clamp01((progress - 0.18) / 0.44))
    light_bg = _light_ground_bgr(w, h).astype(np.float32)
    bg = np.clip(light_bg * (1.0 - dark_k), 0, 255).astype(np.uint8)

    back_canvas = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    bdraw = ImageDraw.Draw(back_canvas, "RGBA")

    # Solar corona glow ignites as totality locks in
    totality = _clamp01((progress - 0.42) / 0.28)
    if totality > 0.02:
        pulse = 0.92 + 0.08 * math.sin(progress * 18.0)
        glow_pad = int(disc_r * 0.85)
        gsz = int((disc_r + glow_pad) * 2)
        corona = Image.new("RGBA", (gsz, gsz), (0, 0, 0, 0))
        cd = ImageDraw.Draw(corona, "RGBA")
        cc = gsz // 2
        for mult, col_rgb, a_max in (
            (1.42, (red[0], red[1], red[2]), 95),
            (1.18, (red[0], max(20, red[1] + 20), max(20, red[2] + 15)), 175),
            (1.05, (255, 175, 155), 230),
            (1.01, (255, 255, 255), 250),
        ):
            rr = int(disc_r * mult)
            cd.ellipse(
                (cc - rr, cc - rr, cc + rr, cc + rr),
                fill=(col_rgb[0], col_rgb[1], col_rgb[2], int(a_max * totality * pulse)),
            )
        corona = corona.filter(ImageFilter.GaussianBlur(radius=max(8, int(disc_r * 0.14))))
        back_canvas.alpha_composite(corona, (int(head_cx - cc), int(head_cy - cc)))

    # Base crimson disc
    bdraw.ellipse((head_cx - disc_r, head_cy - disc_r, head_cx + disc_r, head_cy + disc_r), fill=red)

    # Sliding dark moon disc closing over the crimson disc
    moon_k = _ease_io3(_clamp01(progress / 0.56))
    moon_cx = head_cx + (1.0 - moon_k) * disc_r * 2.1
    moon_cy = head_cy - (1.0 - moon_k) * disc_r * 0.75
    mr = disc_r * 1.005
    bdraw.ellipse((moon_cx - mr, moon_cy - mr, moon_cx + mr, moon_cy + mr), fill=(6, 4, 4, 255))

    # Crisp thin white-hot corona rim when closed
    if totality > 0.2:
        rim_w = max(2, int(base_dim * 0.004))
        bdraw.ellipse(
            (head_cx - disc_r, head_cy - disc_r, head_cx + disc_r, head_cy + disc_r),
            outline=(255, 235, 225, int(230 * totality)),
            width=rim_w,
        )

    bg_with_eclipse = alpha_composite_bgr_over_rgba(bg, back_canvas)
    fg_mask = _foreground_mask_for_eclipse(frame_bgr, ctx, event)

    # Subtle crimson rim glow on speaker cutout silhouette
    if totality > 0.15:
        edge = cv2.dilate(fg_mask, np.ones((7, 7), np.uint8)) - fg_mask
        edge_blur = cv2.GaussianBlur(edge, (13, 13), 0).astype(np.float32) / 255.0
        rim_bgr = np.zeros_like(bg_with_eclipse, dtype=np.float32)
        rim_bgr[:, :, 0] = red[2]
        rim_bgr[:, :, 1] = red[1]
        rim_bgr[:, :, 2] = red[0]
        bg_with_eclipse = np.clip(
            bg_with_eclipse.astype(np.float32) + rim_bgr * edge_blur[:, :, None] * (0.95 * totality), 0, 255
        ).astype(np.uint8)

    out = composite_foreground_over(bg_with_eclipse, frame_bgr, fg_mask)

    # Bottom black gradient anchor + finale typography
    fg_canvas = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    fdraw = ImageDraw.Draw(fg_canvas, "RGBA")
    grad_h = int(h * 0.24)
    for row in range(grad_h):
        a = int(235 * (row / max(1, grad_h)))
        fdraw.line([(0, h - grad_h + row), (w, h - grad_h + row)], fill=(5, 5, 5, a))

    if small_line.strip() or big_line.strip():
        _draw_two_tier_eclipse_type(
            fdraw,
            w * 0.50,
            h * (0.68 if h > w else 0.64),
            small_line,
            big_line,
            w * 0.84,
            base_dim,
            color=(255, 255, 255, 255),
            progress=progress,
            shadow=True,
        )
    return alpha_composite_bgr_over_rgba(out, fg_canvas)


# ---------------------------------------------------------------------------
# 6. Eclipse: Draining Red Pie Timer (`ec_pie_timer`)
# ---------------------------------------------------------------------------
def render_ec_pie_timer(
    frame_bgr: np.ndarray, progress: float, _frame_idx: int, event: Any, ctx: EffectRenderContext
) -> np.ndarray:
    """Light Eclipse poster with a live draining crimson pie timer + dotted ring + watch/bulb/hourglass cutout."""
    h, w = frame_bgr.shape[:2]
    p = event.parameters or {}
    from app.core.color_palettes import resolve_active_accent_hex

    red = hex_to_rgba(resolve_active_accent_hex(str(p.get("accent_hex") or ECLIPSE_RED_HEX)), 255)
    small_line = str(p.get("small_line", "takes"))
    big_line = str(p.get("big_line", "two minutes"))
    timer_label = str(p.get("timer_label", "02:00"))
    art_id = _resolve_art_for_text(str(p.get("art", "bulb")), f"{small_line} {big_line}")

    out = _light_ground_bgr(w, h).copy()
    canvas = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(canvas, "RGBA")
    base_dim = min(w, h)
    cx = w * 0.50
    cy = h * (0.60 if h > w else 0.58)
    pie_r = base_dim * (0.31 if h > w else 0.29)

    # Top editorial timer bar
    f_micro = _load_inter_tight(max(10, int(base_dim * 0.022)), weight=700)
    pad_x = max(14, int(w * 0.068))
    pad_y = max(12, int(h * 0.055))
    draw.text((pad_x, pad_y), "timer", font=f_micro, fill=(14, 14, 14, 225))
    bb_t = draw.textbbox((0, 0), timer_label, font=f_micro)
    draw.text((w - pad_x - (bb_t[2] - bb_t[0]), pad_y), timer_label, font=f_micro, fill=(14, 14, 14, 225))

    # Draining crimson pie wedge (from 85% down to 12% as progress advances)
    share = max(0.08, 0.85 * (1.0 - progress * 0.85))
    end_deg = -90.0 + share * 360.0
    draw.pieslice((cx - pie_r, cy - pie_r, cx + pie_r, cy + pie_r), start=-90.0, end=end_deg, fill=red)
    _draw_dotted_ring(
        draw,
        cx,
        cy,
        pie_r * 1.15,
        red,
        num_dots=64,
        dot_r=max(1.4, base_dim * 0.0032),
        angle_deg=progress * 32.0,
    )

    _paste_art_cutout(canvas, art_id, cx, cy, int(base_dim * (0.44 if h > w else 0.38)), drop_shadow=True)

    _draw_two_tier_eclipse_type(
        draw,
        cx,
        h * (0.18 if h > w else 0.13),
        small_line,
        big_line,
        w * 0.86,
        base_dim,
        color=(10, 9, 9, 255),
        progress=progress,
        shadow=False,
    )
    return alpha_composite_bgr_over_rgba(out, canvas)


# ---------------------------------------------------------------------------
# 7. Eclipse: Giant Kinetic Marquee (`ec_marquee_scroll`)
# ---------------------------------------------------------------------------
def render_ec_marquee_scroll(
    canvas: Image.Image, progress: float, _frame_idx: int, event: Any, ctx: EffectRenderContext
) -> None:
    """Oversized blurred foreground scrolling editorial marquee banner + crimson accent pill (transparent overlay)."""
    w, h = canvas.size
    p = event.parameters or {}
    draw = ImageDraw.Draw(canvas, "RGBA")
    base_dim = min(w, h)
    from app.core.color_palettes import resolve_active_accent_hex

    red = hex_to_rgba(resolve_active_accent_hex(str(p.get("accent_hex") or ECLIPSE_RED_HEX)), 245)
    word = str(p.get("word", "ECLIPSE")).upper()
    tag = str(p.get("tag", "FOCUS · MOMENT")).upper()

    # Blurred foreground giant scrolling word near bottom edge (signature move #2 in style.md)
    marq_layer = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    md = ImageDraw.Draw(marq_layer, "RGBA")
    f_big = _load_inter_tight(max(36, int(base_dim * 0.25)), weight=800)
    rep = f"{word}   {word}   {word}   {word}"
    mx = w * 0.08 - progress * w * 0.85
    my = h * (0.81 if h > w else 0.74)
    _draw_tight_text(md, mx, my, rep, f_big, (255, 255, 255, 195), tracking_ratio=-0.05)
    marq_layer = marq_layer.filter(ImageFilter.GaussianBlur(radius=max(2, int(base_dim * 0.006))))
    canvas.alpha_composite(marq_layer)

    # Crisp editorial crimson tag pill top-left
    pad_x = max(14, int(w * 0.06))
    pad_y = max(14, int(h * 0.065))
    f_tag = _load_inter_tight(max(10, int(base_dim * 0.022)), weight=700)
    bb = draw.textbbox((0, 0), tag, font=f_tag)
    tw, th = bb[2] - bb[0], bb[3] - bb[1]
    draw.rounded_rectangle(
        (pad_x, pad_y, pad_x + tw + 24, pad_y + th + 12),
        radius=999,
        fill=red,
    )
    draw.text((pad_x + 12, pad_y + 5), tag, font=f_tag, fill=(255, 255, 255, 255))


# ---------------------------------------------------------------------------
# 8. Eclipse: 3D Flat-Shaded Polyhedron Poster (`ec_3d_polyhedron`)
# ---------------------------------------------------------------------------
def _draw_flat_shaded_solid(
    draw: ImageDraw.ImageDraw,
    cx: float,
    cy: float,
    radius: float,
    shape: str,
    angle_a: float,
) -> None:
    """True 3D flat-shaded icosahedron / cube / octahedron ported from Eclipse's `eclipse.js` `MAKE.solid`."""
    phi = (1.0 + math.sqrt(5.0)) / 2.0
    if shape == "cube":
        verts = [(x * 0.62, y * 0.62, z * 0.62) for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]
        faces = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
    elif shape == "octa":
        verts = [(1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)]
        faces = [(0, 2, 4), (2, 1, 4), (1, 3, 4), (3, 0, 4), (2, 0, 5), (1, 2, 5), (3, 1, 5), (0, 3, 5)]
    else:
        raw_v = [
            (-1, phi, 0),
            (1, phi, 0),
            (-1, -phi, 0),
            (1, -phi, 0),
            (0, -1, phi),
            (0, 1, phi),
            (0, -1, -phi),
            (0, 1, -phi),
            (phi, 0, -1),
            (phi, 0, 1),
            (-phi, 0, -1),
            (-phi, 0, 1),
        ]
        verts = [(x / 1.902, y / 1.902, z / 1.902) for x, y, z in raw_v]
        faces = [
            (0, 11, 5),
            (0, 5, 1),
            (0, 1, 7),
            (0, 7, 10),
            (0, 10, 11),
            (1, 5, 9),
            (5, 11, 4),
            (11, 10, 2),
            (10, 7, 6),
            (7, 1, 8),
            (3, 9, 4),
            (3, 4, 2),
            (3, 2, 6),
            (3, 6, 8),
            (3, 8, 9),
            (4, 9, 5),
            (2, 4, 11),
            (6, 2, 10),
            (8, 6, 7),
            (9, 8, 1),
        ]

    angle_b = angle_a * 0.7 + 0.5
    ca, sa = math.cos(angle_a), math.sin(angle_a)
    cb, sb = math.cos(angle_b), math.sin(angle_b)
    proj = []
    for x, y, z in verts:
        x1 = x * ca + z * sa
        z1 = -x * sa + z * ca
        y1 = y * cb - z1 * sb
        z2 = y * sb + z1 * cb
        proj.append((x1, y1, z2))

    visible = []
    for f in faces:
        a_pt, b_pt, c_pt = proj[f[0]], proj[f[1]], proj[f[2]]
        u = (b_pt[0] - a_pt[0], b_pt[1] - a_pt[1], b_pt[2] - a_pt[2])
        v = (c_pt[0] - a_pt[0], c_pt[1] - a_pt[1], c_pt[2] - a_pt[2])
        nx = u[1] * v[2] - u[2] * v[1]
        ny = u[2] * v[0] - u[0] * v[2]
        nz = u[0] * v[1] - u[1] * v[0]
        ln = math.sqrt(nx * nx + ny * ny + nz * nz) + 1e-9
        fcx = sum(proj[i][0] for i in f) / len(f)
        fcy = sum(proj[i][1] for i in f) / len(f)
        fcz = sum(proj[i][2] for i in f) / len(f)
        if nx * fcx + ny * fcy + nz * fcz < 0:
            nx, ny, nz = -nx, -ny, -nz
        nx, ny, nz = nx / ln, ny / ln, nz / ln
        if nz > 0:
            visible.append((fcz, f, nx, ny, nz))

    visible.sort(key=lambda item: item[0])
    for _, f, nx, ny, nz in visible:
        li = _clamp01(nx * -0.50 + ny * -0.62 + nz * 0.60)
        shade = int(round(18 + 224 * (li**1.15)))
        pts = [(cx + proj[i][0] * radius, cy + proj[i][1] * radius) for i in f]
        draw.polygon(pts, fill=(shade, shade, shade, 255), outline=(shade, shade, shade, 255))


def _ec_dark_palette_bgr(w: int, h: int) -> np.ndarray:
    """Rich active-palette dark gradient for Eclipse dark posters (eliminates harsh dead #000000 black clash!)."""
    from app.core.color_palettes import get_active_studio_palette

    pal = get_active_studio_palette()
    if pal is None:
        return np.full((h, w, 3), (18, 16, 14), dtype=np.uint8)
    sd = hex_to_rgba(pal.surface_dark_hex, 255)[:3]
    pr = hex_to_rgba(pal.primary_hex, 255)[:3]
    yy = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None]
    r = sd[0] * (0.78 + 0.22 * yy) + pr[0] * (0.22 * (1.0 - yy))
    g = sd[1] * (0.78 + 0.22 * yy) + pr[1] * (0.22 * (1.0 - yy))
    b = sd[2] * (0.78 + 0.22 * yy) + pr[2] * (0.22 * (1.0 - yy))
    return np.stack([np.clip(b, 0, 255), np.clip(g, 0, 255), np.clip(r, 0, 255)], axis=-1).astype(np.uint8)


def render_ec_3d_polyhedron(
    frame_bgr: np.ndarray, progress: float, _frame_idx: int, event: Any, ctx: EffectRenderContext
) -> np.ndarray:
    """Palette-matched Eclipse 3D showcase featuring rotating 3D-extruded vector sculpture + orbiting solids."""
    h, w = frame_bgr.shape[:2]
    p = event.parameters or {}
    from app.core.color_palettes import get_active_studio_palette, resolve_active_accent_hex

    active_pal = get_active_studio_palette()
    acc_h = resolve_active_accent_hex(str(p.get("accent_hex") or ECLIPSE_RED_HEX))
    prim_h = active_pal.primary_hex if active_pal else acc_h
    sec_h = active_pal.secondary_hex if active_pal else "#38BDF8"
    red = hex_to_rgba(acc_h, 255)
    small_line = str(p.get("small_line") or "").strip()
    big_line = str(p.get("big_line") or p.get("headline") or "").strip()
    # Deduplicate when small_line and big_line repeat the same words (prevents "they are calling / they are calling"!)
    if small_line and big_line and (
        small_line.lower().startswith(big_line.lower()[:12]) or big_line.lower().startswith(small_line.lower()[:12])
    ):
        small_line = ""
    raw_ml = str(p.get("margin_label") or "").strip()
    margin_label = "" if raw_ml.upper() in ("03 OF 04", "ECLIPSE · POSTER", "02 · ARCHIVE", "DIDNT") else raw_ml

    out = _ec_dark_palette_bgr(w, h)
    canvas = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(canvas, "RGBA")
    base_dim = min(w, h)

    _draw_corner_brackets(draw, w, h, (240, 240, 240, 185))
    if margin_label:
        f_micro = _load_inter_tight(max(9, int(base_dim * 0.018)), weight=700)
        draw.text(
            (max(14, int(w * 0.068)), max(14, int(h * 0.056))),
            margin_label.upper()[:24],
            font=f_micro,
            fill=(235, 235, 235, 200),
        )

    # Three floating 3D objects — hero-sized rotating 3D-extruded Vault Vector in active palette!
    a = progress * 2.8
    morph = p.get("_morph") if isinstance(p.get("_morph"), dict) else {}
    m_vec_id = str(morph.get("vector_id") or "")
    if m_vec_id:
        from app.core.skill_morph_engine import paste_animated_vault_vector

        paste_animated_vault_vector(
            canvas,
            m_vec_id,
            w * 0.50,
            h * 0.56,
            max(165, int(base_dim * 0.44)),
            progress,
            _frame_idx,
            motion="tilt_3d",
            finish="matte_vector",
            primary_hex=acc_h,
            secondary_hex=sec_h,
            accent_hex=prim_h,
            extrude_3d=True,
        )
    else:
        _draw_flat_shaded_solid(draw, w * 0.50, h * 0.58, base_dim * 0.24, "ico", a)
    _draw_flat_shaded_solid(draw, w * 0.80, h * 0.44, base_dim * 0.10, "octa", -a * 1.3 + 0.8)
    _draw_flat_shaded_solid(draw, w * 0.22, h * 0.76, base_dim * 0.11, "cube", a * 0.9 + 1.2)

    dot_r = max(7, int(base_dim * 0.034))
    draw.ellipse((w * 0.82 - dot_r, h * 0.78 - dot_r, w * 0.82 + dot_r, h * 0.78 + dot_r), fill=red)

    _draw_two_tier_eclipse_type(
        draw,
        w * 0.50,
        h * (0.17 if h > w else 0.12),
        small_line,
        big_line,
        w * 0.86,
        base_dim,
        color=(255, 255, 255, 255),
        progress=progress,
        shadow=True,
    )
    return alpha_composite_bgr_over_rgba(out, canvas)


# ---------------------------------------------------------------------------
# 9. Eclipse: Vintage CRT TV + Moving Scanned Eye (`ec_tv_eye_screen`)
# ---------------------------------------------------------------------------
def render_ec_tv_eye_screen(
    frame_bgr: np.ndarray, progress: float, _frame_idx: int, event: Any, ctx: EffectRenderContext
) -> np.ndarray:
    """Light Eclipse poster with vintage CRT TV, moving/blinking eye + red iris & scanlines inside the tube."""
    h, w = frame_bgr.shape[:2]
    p = event.parameters or {}
    from app.core.color_palettes import resolve_active_accent_hex

    red = hex_to_rgba(resolve_active_accent_hex(str(p.get("accent_hex") or ECLIPSE_RED_HEX)), 255)
    small_line = str(p.get("small_line", "there's something"))
    big_line = str(p.get("big_line", "new"))
    margin_label = str(p.get("margin_label", "CHANNEL · 04"))

    out = _light_ground_bgr(w, h).copy()
    canvas = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(canvas, "RGBA")
    base_dim = min(w, h)
    cx = w * 0.50
    tv_cy = h * (0.64 if h > w else 0.62)

    _draw_editorial_margins(draw, w, h, margin_label, "4", (15, 14, 14, 255), progress)

    # Red architectural square behind TV + jumping white corner square (signature move #5)
    rw = int(base_dim * 0.50)
    rx1, ry1 = int(cx - rw * 0.42), int(tv_cy - rw * 0.72)
    draw.rectangle((rx1, ry1, rx1 + rw, ry1 + int(rw * 0.68)), fill=red)
    corners = [
        (rx1, ry1),
        (rx1 + rw - 16, ry1),
        (rx1 + rw - 16, ry1 + int(rw * 0.68) - 16),
        (rx1, ry1 + int(rw * 0.68) - 16),
    ]
    sq_idx = int(progress * 6.0) % 4
    sqx, sqy = corners[sq_idx]
    sq_s = max(14, int(base_dim * 0.048))
    draw.rectangle((sqx, sqy, sqx + sq_s, sqy + sq_s), fill=(255, 255, 255, 245))

    # Moving scanned eye + red iris behind the CRT screen hole
    tv_w = int(base_dim * (0.76 if h > w else 0.62))
    eye_w = int(tv_w * 0.46)
    look_x = math.sin(progress * 7.5) * (eye_w * 0.09)
    look_y = math.cos(progress * 5.2) * (eye_w * 0.05)
    eye_cx = cx - tv_w * 0.05 + look_x
    eye_cy = tv_cy - tv_w * 0.03 + look_y
    tube_r = int(tv_w * 0.28)
    draw.ellipse((cx - tube_r, tv_cy - tube_r * 0.85, cx + tube_r, tv_cy + tube_r * 0.85), fill=(18, 18, 20, 255))
    _paste_art_cutout(canvas, "eye0", eye_cx, eye_cy, eye_w, drop_shadow=False)

    # Crimson iris glow + CRT scanlines inside screen
    draw = ImageDraw.Draw(canvas, "RGBA")
    ir = max(8, int(eye_w * 0.14))
    draw.ellipse((eye_cx - ir, eye_cy - ir, eye_cx + ir, eye_cy + ir), fill=(red[0], red[1], red[2], 145))
    for sy in range(int(tv_cy - tube_r * 0.78), int(tv_cy + tube_r * 0.78), 5):
        draw.line([(cx - tube_r, sy), (cx + tube_r, sy)], fill=(0, 0, 0, 75), width=2)

    # Vintage TV frame cutout sitting over the scanned eye
    _paste_art_cutout(canvas, "tv", cx, tv_cy, tv_w, drop_shadow=True)

    _draw_two_tier_eclipse_type(
        draw,
        cx,
        h * (0.16 if h > w else 0.11),
        small_line,
        big_line,
        w * 0.86,
        base_dim,
        color=(10, 9, 9, 255),
        progress=progress,
        shadow=False,
    )
    return alpha_composite_bgr_over_rgba(out, canvas)


# ---------------------------------------------------------------------------
# 10. Eclipse: Pocket Watch with Spinning Hands (`ec_watch_hands`)
# ---------------------------------------------------------------------------
def render_ec_watch_hands(
    frame_bgr: np.ndarray, progress: float, _frame_idx: int, event: Any, ctx: EffectRenderContext
) -> np.ndarray:
    """Light Eclipse poster featuring vintage pocket watch face with live spinning hour & minute hands."""
    h, w = frame_bgr.shape[:2]
    p = event.parameters or {}
    from app.core.color_palettes import resolve_active_accent_hex

    red = hex_to_rgba(resolve_active_accent_hex(str(p.get("accent_hex") or ECLIPSE_RED_HEX)), 255)
    small_line = str(p.get("small_line", "a lot of"))
    big_line = str(p.get("big_line", "hours"))
    margin_label = str(p.get("margin_label", "STILL RENDERING"))

    out = _light_ground_bgr(w, h).copy()
    canvas = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(canvas, "RGBA")
    base_dim = min(w, h)
    cx = w * 0.50
    cy = h * (0.60 if h > w else 0.58)

    _draw_editorial_margins(draw, w, h, margin_label, "02", (15, 14, 14, 255), progress)

    disc_r = base_dim * 0.30
    draw.ellipse((cx - disc_r, cy - disc_r, cx + disc_r, cy + disc_r), fill=red)
    _draw_dotted_ring(
        draw,
        cx,
        cy,
        disc_r * 1.18,
        red,
        num_dots=60,
        dot_r=max(1.4, base_dim * 0.0032),
        angle_deg=-progress * 36.0,
    )

    watch_w = int(base_dim * (0.58 if h > w else 0.50))
    _paste_art_cutout(canvas, "watch_face", cx, cy, watch_w, drop_shadow=True)

    # Spinning minute & hour watch hands
    draw = ImageDraw.Draw(canvas, "RGBA")
    hr_r = watch_w * 0.24
    mn_r = watch_w * 0.36
    min_ang = math.radians(-90.0 + progress * 540.0)
    hr_ang = math.radians(-90.0 + 45.0 + progress * 45.0)
    draw.line(
        [(cx, cy), (cx + math.cos(hr_ang) * hr_r, cy + math.sin(hr_ang) * hr_r)],
        fill=(12, 12, 12, 255),
        width=max(3, int(watch_w * 0.024)),
    )
    draw.line(
        [(cx, cy), (cx + math.cos(min_ang) * mn_r, cy + math.sin(min_ang) * mn_r)],
        fill=(12, 12, 12, 255),
        width=max(2, int(watch_w * 0.016)),
    )
    sec_ang = math.radians(-90.0 + progress * 1080.0)
    draw.line(
        [(cx, cy), (cx + math.cos(sec_ang) * mn_r * 0.92, cy + math.sin(sec_ang) * mn_r * 0.92)],
        fill=red,
        width=max(1, int(watch_w * 0.009)),
    )
    pin = max(4, int(watch_w * 0.03))
    draw.ellipse((cx - pin, cy - pin, cx + pin, cy + pin), fill=(12, 12, 12, 255))

    _draw_two_tier_eclipse_type(
        draw,
        cx,
        h * (0.17 if h > w else 0.12),
        small_line,
        big_line,
        w * 0.86,
        base_dim,
        color=(10, 9, 9, 255),
        progress=progress,
        shadow=False,
    )
    return alpha_composite_bgr_over_rgba(out, canvas)


# ---------------------------------------------------------------------------
# 11. Eclipse: Sliced Horizontal Slabs Reveal (`ec_slabs_reveal`)
# ---------------------------------------------------------------------------
def render_ec_slabs_reveal(
    frame_bgr: np.ndarray, progress: float, _frame_idx: int, event: Any, ctx: EffectRenderContext
) -> np.ndarray:
    """Monochrome cutout sliced into 8 horizontal slabs slamming together alternating left & right."""
    h, w = frame_bgr.shape[:2]
    p = event.parameters or {}
    from app.core.color_palettes import resolve_active_accent_hex

    red = hex_to_rgba(resolve_active_accent_hex(str(p.get("accent_hex") or ECLIPSE_RED_HEX)), 255)
    small_line = str(p.get("small_line", "built from"))
    big_line = str(p.get("big_line", "pieces"))
    art_id = _resolve_art_for_text(str(p.get("art", "bust")), f"{small_line} {big_line}")

    out = np.zeros((h, w, 3), dtype=np.uint8)
    canvas = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(canvas, "RGBA")
    base_dim = min(w, h)
    cx, cy = w * 0.50, h * (0.60 if h > w else 0.58)

    _draw_corner_brackets(draw, w, h, (240, 240, 240, 185))
    disc_r = base_dim * 0.28
    draw.ellipse((cx - disc_r, cy - disc_r, cx + disc_r, cy + disc_r), fill=red)

    im = _load_art_rgba(art_id)
    if im is not None:
        tw = max(24, int(base_dim * (0.60 if h > w else 0.50)))
        th = max(24, int(round(im.height * tw / max(1, im.width))))
        res = im.resize((tw, th), Image.Resampling.LANCZOS)
        n_slabs = 8
        slab_h = max(2, th // n_slabs)
        x0_base = int(cx - tw * 0.5)
        y0_base = int(cy - th * 0.5)
        for i in range(n_slabs):
            order = n_slabs - 1 - i
            sp = _clamp01((progress - order * 0.055) / 0.34)
            e = 1.0 - ((1.0 - sp) ** 5)
            side = 1 if order % 2 == 0 else -1
            dx = int(side * w * 0.72 * (1.0 - e))
            dy = int(-30 * (1.0 - e))
            sy0 = i * slab_h
            sy1 = th if i == n_slabs - 1 else (i + 1) * slab_h
            strip = res.crop((0, sy0, tw, sy1))
            if sp > 0.01:
                canvas.alpha_composite(strip, (x0_base + dx, y0_base + sy0 + dy))

    draw = ImageDraw.Draw(canvas, "RGBA")
    _draw_two_tier_eclipse_type(
        draw,
        cx,
        h * (0.16 if h > w else 0.11),
        small_line,
        big_line,
        w * 0.86,
        base_dim,
        color=(255, 255, 255, 255),
        progress=progress,
        shadow=True,
    )
    return alpha_composite_bgr_over_rgba(out, canvas)


# ---------------------------------------------------------------------------
# 12. Eclipse: Spinning Cutout Wheel Fan (`ec_wheel_fan`)
# ---------------------------------------------------------------------------
def render_ec_wheel_fan(
    frame_bgr: np.ndarray, progress: float, _frame_idx: int, event: Any, ctx: EffectRenderContext
) -> np.ndarray:
    """Multiple copies of a monochrome cutout fanning radially out around a rotating crimson hub."""
    h, w = frame_bgr.shape[:2]
    p = event.parameters or {}
    from app.core.color_palettes import resolve_active_accent_hex

    red = hex_to_rgba(resolve_active_accent_hex(str(p.get("accent_hex") or ECLIPSE_RED_HEX)), 255)
    small_line = str(p.get("small_line", "every"))
    big_line = str(p.get("big_line", "angle"))
    art_id = _resolve_art_for_text(str(p.get("art", "hand")), f"{small_line} {big_line}")

    out = _light_ground_bgr(w, h).copy()
    canvas = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(canvas, "RGBA")
    base_dim = min(w, h)
    cx, cy = w * 0.50, h * (0.60 if h > w else 0.58)

    _draw_editorial_margins(draw, w, h, "MULTIPLY · 08", "8", (15, 14, 14, 255), progress)

    hub_r = base_dim * 0.22
    draw.ellipse((cx - hub_r, cy - hub_r, cx + hub_r, cy + hub_r), fill=red)
    im = _load_art_rgba(art_id)
    if im is not None:
        n_spokes = 8
        cw = max(18, int(base_dim * 0.22))
        ch = max(18, int(round(im.height * cw / max(1, im.width))))
        base_im = im.resize((cw, ch), Image.Resampling.LANCZOS)
        orbit_r = base_dim * 0.28
        for i in range(n_spokes):
            sp = _clamp01((progress - i * 0.04) / 0.36)
            e = 1.0 - ((1.0 - sp) ** 5)
            ang_deg = i * (360.0 / n_spokes) + progress * 38.0 - (1.0 - e) * 45.0
            rad = math.radians(ang_deg)
            sx = cx + math.cos(rad) * orbit_r * e
            sy = cy + math.sin(rad) * orbit_r * e
            rot = base_im.rotate(-ang_deg, resample=Image.Resampling.BICUBIC, expand=True)
            if sp > 0.02:
                canvas.alpha_composite(rot, (int(sx - rot.width * 0.5), int(sy - rot.height * 0.5)))

    draw = ImageDraw.Draw(canvas, "RGBA")
    _draw_two_tier_eclipse_type(
        draw,
        cx,
        h * (0.16 if h > w else 0.11),
        small_line,
        big_line,
        w * 0.86,
        base_dim,
        color=(10, 9, 9, 255),
        progress=progress,
        shadow=False,
    )
    return alpha_composite_bgr_over_rgba(out, canvas)


# ---------------------------------------------------------------------------
# 13. Eclipse: Studio Lamp Illumination + Barcode (`ec_lamp_reveal`)
# ---------------------------------------------------------------------------
def render_ec_lamp_reveal(
    frame_bgr: np.ndarray, progress: float, _frame_idx: int, event: Any, ctx: EffectRenderContext
) -> np.ndarray:
    """Light poster starting in dramatic darkness with a studio lamp sweeping bright + Swiss barcode & cutout."""
    h, w = frame_bgr.shape[:2]
    p = event.parameters or {}
    from app.core.color_palettes import resolve_active_accent_hex

    red = hex_to_rgba(resolve_active_accent_hex(str(p.get("accent_hex") or ECLIPSE_RED_HEX)), 255)
    small_line = str(p.get("small_line", "switch"))
    big_line = str(p.get("big_line", "the light"))
    art_id = _resolve_art_for_text(str(p.get("art", "gramo")), f"{small_line} {big_line}")
    code_label = str(p.get("code_label", "NO HANDS · 001")).upper()[:20]

    out = _light_ground_bgr(w, h).copy()
    canvas = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(canvas, "RGBA")
    base_dim = min(w, h)
    cx, cy = w * 0.50, h * (0.56 if h > w else 0.54)

    _draw_editorial_margins(draw, w, h, "LAMP · REVEAL", "05", (15, 14, 14, 255), progress)

    disc_r = base_dim * 0.28
    draw.ellipse((cx - disc_r, cy - disc_r, cx + disc_r, cy + disc_r), fill=red)
    _paste_art_cutout(canvas, art_id, cx, cy, int(base_dim * 0.58), drop_shadow=True)

    # Swiss editorial barcode pinned near bottom
    draw = ImageDraw.Draw(canvas, "RGBA")
    bc_w = int(base_dim * 0.42)
    bc_h = max(22, int(base_dim * 0.06))
    bx = int(cx - bc_w * 0.5)
    by = int(h * 0.84)
    rng = np.random.default_rng(13)
    cur = 0
    while cur < bc_w:
        bw = int(rng.integers(1, 5))
        gap = int(rng.integers(2, 8))
        draw.rectangle((bx + cur, by, min(bx + bc_w, bx + cur + bw), by + bc_h), fill=(16, 16, 18, 220))
        cur += bw + gap
    f_bc = _load_inter_tight(max(9, int(base_dim * 0.018)), weight=600)
    bb_bc = draw.textbbox((0, 0), code_label, font=f_bc)
    draw.text((cx - (bb_bc[2] - bb_bc[0]) * 0.5, by + bc_h + 4), code_label, font=f_bc, fill=(16, 16, 18, 220))

    _draw_two_tier_eclipse_type(
        draw,
        cx,
        h * (0.16 if h > w else 0.11),
        small_line,
        big_line,
        w * 0.86,
        base_dim,
        color=(10, 9, 9, 255),
        progress=progress,
        shadow=False,
    )
    lit = alpha_composite_bgr_over_rgba(out, canvas)

    # Directional lamp veil fading from deep warm-dark shadow (0.0) to full daylight (0.55)
    lamp_dark = 1.0 - _ease_io3(_clamp01(progress / 0.52))
    if lamp_dark > 0.01:
        xx = np.linspace(0.92, 0.32, w, dtype=np.float32)[None, :, None]
        shade = np.clip(1.0 - xx * lamp_dark, 0.08, 1.0)
        lit = np.clip(lit.astype(np.float32) * shade, 0, 255).astype(np.uint8)
    return lit


ECLIPSE_FRAME_RENDERERS: dict[str, Any] = {
    "ec_poster_light": render_ec_poster_light,
    "ec_poster_dark": render_ec_poster_dark,
    "ec_behind_head_disc": render_ec_behind_head_disc,
    "ec_idea_bulb": render_ec_idea_bulb,
    "ec_red_eclipse": render_ec_red_eclipse,
    "ec_pie_timer": render_ec_pie_timer,
    "ec_3d_polyhedron": render_ec_3d_polyhedron,
    "ec_tv_eye_screen": render_ec_tv_eye_screen,
    "ec_watch_hands": render_ec_watch_hands,
    "ec_slabs_reveal": render_ec_slabs_reveal,
    "ec_wheel_fan": render_ec_wheel_fan,
    "ec_lamp_reveal": render_ec_lamp_reveal,
}

ECLIPSE_OVERLAY_RENDERERS: dict[str, Any] = {
    "ec_marquee_scroll": render_ec_marquee_scroll,
}


def dispatch_eclipse_frame(
    effect_id: str,
    frame_bgr: np.ndarray,
    progress: float,
    frame_idx: int,
    event: Any,
    ctx: EffectRenderContext,
) -> np.ndarray:
    fn = ECLIPSE_FRAME_RENDERERS.get(effect_id)
    if fn is None:
        return frame_bgr
    return fn(frame_bgr, progress, frame_idx, event, ctx)


def dispatch_eclipse_overlay(
    effect_id: str,
    canvas: Image.Image,
    progress: float,
    frame_idx: int,
    event: Any,
    ctx: EffectRenderContext,
) -> None:
    fn = ECLIPSE_OVERLAY_RENDERERS.get(effect_id)
    if fn is not None:
        fn(canvas, progress, frame_idx, event, ctx)
