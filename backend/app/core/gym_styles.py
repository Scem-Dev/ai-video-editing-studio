"""Gym / Hype Edits renderers (7 `gy_*` skills) & Teal-Green / Warm-Skin Cinema LUT.

Ported cleanly from Gym Edits (`render.py` MIT) into native OpenCV/NumPy/Pillow with
bundled SIL OFL `Anton-Regular.ttf`. Works seamlessly in both 9:16 portrait and 16:9 landscape
without requiring any external footage cache.
"""

from __future__ import annotations

import math
from functools import lru_cache
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from app.core.render_primitives import EffectRenderContext

GY_ASSETS_DIR = Path(__file__).resolve().parent.parent / "assets" / "gym_edits"
GY_FONTS_DIR = GY_ASSETS_DIR / "fonts"
GY_RED_HEX = "#DE171A"

_PLATE_STEPS = (3, 3, 2, 3, 4, 3, 3, 2)


def _clamp01(v: float) -> float:
    return max(0.0, min(1.0, float(v)))


def _build_lut3(
    b: tuple[int, ...],
    g: tuple[int, ...],
    r: tuple[int, ...],
    xs: tuple[int, ...] = (0, 8, 16, 24, 32, 48, 64, 96, 128, 168, 205, 235, 255),
) -> np.ndarray:
    return (
        np.stack([np.interp(np.arange(256), xs, v) for v in (b, g, r)], axis=1)
        .round()
        .clip(0, 255)
        .astype(np.uint8)[None]
    )


_TEAL_LUT = _build_lut3(
    (1, 6, 16, 30, 44, 73, 98, 133, 162, 190, 218, 237, 246),
    (1, 7, 18, 33, 50, 82, 110, 147, 177, 208, 233, 247, 252),
    (0, 4, 11, 21, 32, 55, 77, 105, 125, 155, 181, 215, 235),
)
_WARM_LUT = _build_lut3(
    (0, 4, 10, 18, 26, 38, 56, 85, 112, 148, 192, 226, 240),
    (0, 6, 15, 27, 42, 61, 80, 113, 147, 185, 217, 238, 245),
    (0, 5, 14, 23, 37, 61, 85, 121, 154, 196, 226, 244, 251),
)
_TONE_LUT = (
    (
        np.interp(
            np.arange(256) / 255.0,
            [
                0.0,
                4 / 255,
                9 / 255,
                16 / 255,
                25 / 255,
                40 / 255,
                65 / 255,
                100 / 255,
                150 / 255,
                210 / 255,
                240 / 255,
                1.0,
            ],
            [
                2 / 255,
                9 / 255,
                16 / 255,
                24 / 255,
                33 / 255,
                51 / 255,
                87 / 255,
                133 / 255,
                181 / 255,
                223 / 255,
                246 / 255,
                1.0,
            ],
        )
        * 255.0
    )
    .round()
    .clip(0, 255)
    .astype(np.uint8)
)


@lru_cache(maxsize=8)
def _vig_mask(w: int, h: int) -> np.ndarray:
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    nx, ny = (xx / max(1, w)) * 2.0 - 1.0, (yy / max(1, h)) * 2.0 - 1.0
    v = np.clip(1.0 - 0.16 * ((nx * nx + ny * ny) ** 1.35), 0.45, 1.0)
    return cv2.merge([(v * 255.0).astype(np.uint8)] * 3)


def apply_gym_teal_grade(
    frame_bgr: np.ndarray,
    teal: float = 0.88,
    warm_skin: float = 0.92,
    desat: float = 0.12,
    edge_side: str = "none",
) -> np.ndarray:
    """Signature Gym Edits teal-green crushed-black LUT with warm skin-tone protection & subtle vignette."""
    h, w = frame_bgr.shape[:2]
    a_ = cv2.LUT(frame_bgr, _TEAL_LUT)
    if teal < 0.99:
        a_ = cv2.addWeighted(a_, float(teal), frame_bgr, 1.0 - float(teal), 0)

    sm = cv2.resize(frame_bgr, (max(8, w // 4), max(8, h // 4)), interpolation=cv2.INTER_AREA).astype(np.float32)
    b, _gg, r = cv2.split(sm)
    key = np.clip((r - b - 5.0) * 0.045, 0.0, 1.0) * np.clip((r - 35.0) / 38.0, 0.0, 1.0) * float(warm_skin)
    key = cv2.resize(cv2.GaussianBlur(key, (9, 9), 2.1), (w, h))
    w_ = cv2.LUT(frame_bgr, _WARM_LUT)
    a_ = cv2.blendLinear(w_, a_, key, 1.0 - key)

    a_ = cv2.multiply(a_, _vig_mask(w, h), scale=1.0 / 255.0)
    a_ = cv2.LUT(a_, _TONE_LUT)
    if desat > 0.01:
        gray = cv2.cvtColor(cv2.cvtColor(a_, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
        a_ = cv2.addWeighted(a_, 1.0 - float(desat), gray, float(desat), 0)

    if edge_side in ("left", "right"):
        ew = max(8, int(w * 0.15))
        u = np.linspace(0.76, 0.0, ew, dtype=np.float32) ** 2
        if edge_side == "right":
            u = u[::-1]
        cut = a_[:, :ew] if edge_side == "left" else a_[:, -ew:]
        m = np.tile(u, (h, 1))
        soft = cv2.convertScaleAbs(
            cv2.resize(
                cv2.GaussianBlur(cv2.resize(cut, (max(2, ew // 6), max(2, h // 6))), (0, 0), 4),
                (ew, h),
            ),
            alpha=0.54,
        )
        cut[:] = cv2.blendLinear(soft, cut, m, 1.0 - m)
    return a_


def _over(bg: np.ndarray, fg: np.ndarray, alpha_u8: np.ndarray) -> np.ndarray:
    a = alpha_u8.astype(np.float32) * (1.0 / 255.0)
    return cv2.blendLinear(fg, bg, a, 1.0 - a)


def _plate_index(frame_idx: int, shift: int = 0) -> int:
    k, acc = 0, 0
    x = max(0, int(frame_idx))
    while acc + _PLATE_STEPS[k % len(_PLATE_STEPS)] <= x:
        acc += _PLATE_STEPS[k % len(_PLATE_STEPS)]
        k += 1
    return k + shift


def _bw_strobe_plate(frame_bgr: np.ndarray, frame_idx: int, shift: int = 0) -> np.ndarray:
    """Atmospheric darkened B&W kinetic backdrop plates (blurred so speaker's face never ghost-clones behind ear)."""
    h, w = frame_bgr.shape[:2]
    k = _plate_index(frame_idx, shift=shift)
    g = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    z = (1.35, 1.18, 1.48, 1.24, 1.40)[k % 5]
    cw, ch = max(16, int(w / z)), max(16, int(h / z))
    x0 = int((w - cw) * (0.50, 0.72, 0.26)[k % 3])
    y0 = int((h - ch) * (0.28, 0.18, 0.38)[k % 3])
    crop = cv2.resize(g[y0 : y0 + ch, x0 : x0 + cw], (w, h), interpolation=cv2.INTER_LINEAR)
    if k % 2 == 1:
        crop = crop[:, ::-1]

    # Soft studio bokeh blur + low-key charcoal grade eliminates ghost face echoes while keeping kinetic B&W energy!
    sm = cv2.resize(crop, (max(24, w // 8), max(24, h // 8)), interpolation=cv2.INTER_AREA)
    sm = cv2.GaussianBlur(sm, (0, 0), sigmaX=3.2)
    soft = cv2.resize(sm, (w, h), interpolation=cv2.INTER_LINEAR)

    # Subtle pulsing dark charcoal range (never washing out behind-head typography!)
    gain = (0.42, 0.56, 0.36, 0.50)[k % 4]
    dark = np.clip(soft.astype(np.float32) * gain, 10, 128).astype(np.uint8)
    return cv2.merge([dark, dark, cv2.convertScaleAbs(dark, alpha=0.95)])


@lru_cache(maxsize=24)
def _anton_word_mask(word: str) -> np.ndarray:
    text = (word.strip().upper() or "DISCIPLINE")[:18]
    fp = GY_FONTS_DIR / "Anton-Regular.ttf"
    f = ImageFont.truetype(str(fp), 320) if fp.is_file() else ImageFont.load_default()
    im = Image.new("L", (340 * max(4, len(text)), 480), 0)
    ImageDraw.Draw(im).text((20, 20), text, font=f, fill=255)
    bbox = im.getbbox()
    if bbox is None:
        return np.zeros((32, 64), dtype=np.uint8)
    return np.array(im.crop(bbox), dtype=np.uint8)


def _paint_red_anton_word(
    img: np.ndarray,
    word: str,
    target_h: int,
    cy_norm: float = 0.49,
    hex_color: str = GY_RED_HEX,
) -> np.ndarray:
    h, w = img.shape[:2]
    mask = _anton_word_mask(word)
    word_w = int(w * (0.72 if w > h else 0.90))
    th = max(6, min(h, int(target_h)))
    m = cv2.resize(mask, (word_w, th), interpolation=cv2.INTER_AREA)

    hc = hex_color.lstrip("#")
    if len(hc) != 6:
        hc = "DE171A"
    word_bgr = (int(hc[4:6], 16), int(hc[2:4], 16), int(hc[0:2], 16))

    x0 = (w - word_w) // 2
    y0 = int(h * cy_norm - th * 0.5)
    ya, yb = max(0, y0), min(h, y0 + th)
    if yb <= ya:
        return img
    area = img[ya:yb, x0 : x0 + word_w]
    layer = np.empty_like(area)
    layer[:] = word_bgr
    area[:] = _over(area, layer, m[ya - y0 : yb - y0])
    return img


def _subject_matte(frame_bgr: np.ndarray, progress: float, event: Any, ctx: EffectRenderContext) -> np.ndarray:
    from app.services.visual_analysis import compute_foreground_mask

    fbox = None
    if ctx.visual_analysis and ctx.visual_analysis.frames:
        t_cur = float(getattr(event, "start_sec", 0.0)) + progress * max(0.2, float(event.end_sec - event.start_sec))
        tel = min(ctx.visual_analysis.frames, key=lambda fr: abs(fr.timestamp_sec - t_cur))
        fbox = tel.face_box_norm
    m = compute_foreground_mask(frame_bgr, face_box_norm=fbox)
    return cv2.GaussianBlur(m, (5, 5), 0.85)


# ---------------------------------------------------------------------------
# 1. Gym: Expanding Horizontal Slit + Huge Red Anton Word Behind Subject (`gy_slit_red_title`)
# ---------------------------------------------------------------------------
def render_gy_slit_red_title(
    frame_bgr: np.ndarray, progress: float, frame_idx: int, event: Any, ctx: EffectRenderContext
) -> np.ndarray:
    """Horizontal slit opens behind full-color subject revealing B&W plates + theme-adapted stretched Anton word."""
    from app.core.adaptive_style_engine import compute_face_safe_layout, resolve_adaptive_style

    h, w = frame_bgr.shape[:2]
    p = event.parameters or {}
    ad = resolve_adaptive_style(frame_bgr, event, ctx, default_accent_hex=GY_RED_HEX)
    word = str(p.get("word", "DISCIPLINE")).strip()
    from app.core.color_palettes import get_active_studio_palette

    color_hex = (
        ad.accent_hex
        if get_active_studio_palette() is not None
        else (str(p.get("word_color") or GY_RED_HEX) if ad.visual_style_mode == "gym_hype" else ad.accent_hex)
    )

    tel = ctx.telemetry_at(float(getattr(event, "start_sec", 0.0)))
    fbox = list(tel.face_box_norm) if (tel and tel.face_box_norm) else None
    layout = compute_face_safe_layout(w, h, fbox)
    cy_norm = max(0.24, min(0.46, layout.behind_text_y / float(max(1, h))))

    base = apply_gym_teal_grade(frame_bgr)
    fg_mask = _subject_matte(frame_bgr, progress, event, ctx)

    u = _clamp01(progress)
    plate = _bw_strobe_plate(frame_bgr, frame_idx, shift=0)
    word_h = int(np.interp(u, [0.0, 0.24, 0.86, 1.0], [0.18 * h, 0.25 * h, 0.40 * h, 0.40 * h]))
    _paint_red_anton_word(plate, word, word_h, cy_norm=cy_norm, hex_color=color_hex)

    band_h = min(h, int(h * (u**0.60) * 1.24))
    top = max(0, int(h * cy_norm - band_h * 0.5))
    bot = min(h, top + band_h)
    bg = base.copy()
    if bot > top:
        bg[top:bot] = plate[top:bot]
        if (bot - top) < h - 4:
            bg[top : min(h, top + 2)] = (235, 240, 238)
            bg[max(0, bot - 2) : bot] = (235, 240, 238)

    return _over(bg, base, fg_mask)


# ---------------------------------------------------------------------------
# 2. Gym: Full-Background B&W Strobe Plate Flicker (`gy_bw_plate_flicker`)
# ---------------------------------------------------------------------------
def render_gy_bw_plate_flicker(
    frame_bgr: np.ndarray, progress: float, frame_idx: int, event: Any, ctx: EffectRenderContext
) -> np.ndarray:
    """High-contrast B&W plates flicker every 2-4 frames behind full-color subject (optional adaptive Anton punch)."""
    from app.core.adaptive_style_engine import compute_face_safe_layout, resolve_adaptive_style

    h, w = frame_bgr.shape[:2]
    p = event.parameters or {}
    ad = resolve_adaptive_style(frame_bgr, event, ctx, default_accent_hex=GY_RED_HEX)
    show_word = bool(p.get("show_word", False))
    word = str(p.get("word", "FOCUS")).strip()
    from app.core.color_palettes import get_active_studio_palette

    color_hex = (
        ad.accent_hex
        if get_active_studio_palette() is not None
        else (str(p.get("word_color") or GY_RED_HEX) if ad.visual_style_mode == "gym_hype" else ad.accent_hex)
    )

    tel = ctx.telemetry_at(float(getattr(event, "start_sec", 0.0)))
    fbox = list(tel.face_box_norm) if (tel and tel.face_box_norm) else None
    layout = compute_face_safe_layout(w, h, fbox)
    cy_norm = max(0.24, min(0.45, layout.behind_text_y / float(max(1, h))))

    base = apply_gym_teal_grade(frame_bgr)
    fg_mask = _subject_matte(frame_bgr, progress, event, ctx)
    bg = _bw_strobe_plate(frame_bgr, frame_idx, shift=3)
    if show_word and word:
        _paint_red_anton_word(bg, word, int(0.38 * h), cy_norm=cy_norm, hex_color=color_hex)
    return _over(bg, base, fg_mask)


# ---------------------------------------------------------------------------
# 3. Gym: Sweeping Vertical / Diagonal / Pivoting B&W Bands (`gy_sweep_bw_bands`)
# ---------------------------------------------------------------------------
def render_gy_sweep_bw_bands(
    frame_bgr: np.ndarray, progress: float, frame_idx: int, event: Any, ctx: EffectRenderContext
) -> np.ndarray:
    """Sweeping vertical window, sliding diagonal band, or pivoting diagonal band of B&W plates behind subject."""
    h, w = frame_bgr.shape[:2]
    p = event.parameters or {}
    mode = str(p.get("mode", "diagonal")).strip().lower()
    direction = str(p.get("direction", "right")).strip().lower()

    base = apply_gym_teal_grade(frame_bgr)
    fg_mask = _subject_matte(frame_bgr, progress, event, ctx)
    plate = _bw_strobe_plate(frame_bgr, frame_idx, shift=7)
    bg = base.copy()
    u = _clamp01(progress)

    if mode == "vertical":
        cx_f = (1.05 - u * 1.10) if direction == "right" else (u * 1.10 - 0.05)
        cx = int(cx_f * w)
        half = max(12, int(w * 0.145))
        x0, x1 = max(0, cx - half), min(w, cx + half)
        if x1 > x0:
            bg[:, x0:x1] = plate[:, x0:x1]
    else:
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        nx, ny = (xx / max(1, w)) * 2.0 - 1.0, (yy / max(1, h)) * 2.0 - 1.0
        if mode == "pivot":
            th = (u - 0.5) * 2.12
            band = np.abs(nx * math.cos(th) + ny * 0.56 * math.sin(th) - 0.08) < 0.34
        else:
            v = u if direction == "right" else 1.0 - u
            band = np.abs(nx * 0.94 + ny - (v * 3.8 - 1.9)) < 0.36
        bg = _over(bg, plate, (band.astype(np.uint8) * 255))

    return _over(bg, base, fg_mask)


# ---------------------------------------------------------------------------
# 4. Gym: Side Panels Squeeze / Cinema Outro Shutter (`gy_side_panels_outro`)
# ---------------------------------------------------------------------------
def render_gy_side_panels_outro(
    frame_bgr: np.ndarray, progress: float, frame_idx: int, event: Any, ctx: EffectRenderContext
) -> np.ndarray:
    """Symmetrical B&W side panels pushing inward behind subject OR top/bottom black shutter closing for outro."""
    h, w = frame_bgr.shape[:2]
    p = event.parameters or {}
    mode = str(p.get("mode", "panels")).strip().lower()

    base = apply_gym_teal_grade(frame_bgr)
    fg_mask = _subject_matte(frame_bgr, progress, event, ctx)
    plate = _bw_strobe_plate(frame_bgr, frame_idx, shift=11)
    u = _clamp01(progress)

    if mode == "outro":
        bg = np.full_like(base, (4, 5, 3), dtype=np.uint8)
        band_h = max(0, int(round(h * (1.0 - u * 0.98))))
        top = (h - band_h) // 2
        if band_h > 0:
            bg[top : top + band_h] = plate[top : top + band_h]
    else:
        bg = base.copy()
        pw = int(w * 0.42 * (1.0 - (1.0 - u) ** 1.4))
        if pw > 0:
            bg[:, :pw] = plate[:, :pw]
            bg[:, w - pw :] = plate[:, w - pw :]
            # Thin crisp accent edge
            bg[:, max(0, pw - 2) : pw] = (225, 232, 230)
            bg[:, w - pw : min(w, w - pw + 2)] = (225, 232, 230)

    return _over(bg, base, fg_mask)


# ---------------------------------------------------------------------------
# 5. Gym: Rise / Clone Symmetrical Split (`gy_clone_rise_split`)
# ---------------------------------------------------------------------------
def render_gy_clone_rise_split(
    frame_bgr: np.ndarray, progress: float, _frame_idx: int, event: Any, ctx: EffectRenderContext
) -> np.ndarray:
    """Clean symmetrical echo split: two full stylized translucent clones glide out smoothly behind the speaker."""
    h, w = frame_bgr.shape[:2]
    base = apply_gym_teal_grade(frame_bgr, teal=0.72, warm_skin=0.95, desat=0.08)
    fg_mask = _subject_matte(frame_bgr, progress, event, ctx)

    bg = base.copy()
    # Stylized high-contrast cool-monochrome tint so echoes read unmistakably as intentional graphic trails
    echo_gray = cv2.cvtColor(cv2.cvtColor(base, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
    echo_color = cv2.addWeighted(base, 0.35, echo_gray, 0.65, 6)

    u = _clamp01(progress)
    # Smooth symmetrical envelope peaking around midpoint (never mid-head decapitation!)
    reach = math.sin(u * math.pi)
    if reach > 0.04:
        alpha_scale = min(0.58, reach * 0.72)
        for side in (-1, 1):
            dx = int(round(0.22 * w * side * (reach**0.75)))
            dy = -int(round(0.025 * h * reach))
            mat = np.float32([[1.0, 0.0, float(dx)], [0.0, 1.0, float(dy)]])
            shifted_fg = cv2.warpAffine(echo_color, mat, (w, h), borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0))
            shifted_ma = cv2.warpAffine(fg_mask, mat, (w, h), borderMode=cv2.BORDER_CONSTANT, borderValue=0)
            shifted_ma = np.clip(shifted_ma.astype(np.float32) * alpha_scale, 0, 255).astype(np.uint8)
            bg = _over(bg, shifted_fg, shifted_ma)

    return _over(bg, base, fg_mask)


# ---------------------------------------------------------------------------
# 6. Gym: 4-Step Horizontal White-Flash Shutter Wipe (`gy_stepped_white_wipe`)
# ---------------------------------------------------------------------------
def render_gy_stepped_white_wipe(
    frame_bgr: np.ndarray, progress: float, frame_idx: int, event: Any, ctx: EffectRenderContext
) -> np.ndarray:
    """4-step horizontal staircase shutter wipe with crisp solid-white flash bars edging each active step."""
    h, _w = frame_bgr.shape[:2]
    live = apply_gym_teal_grade(frame_bgr)
    prev = _bw_strobe_plate(frame_bgr, frame_idx, shift=2)

    u = _clamp01(progress)
    step = min(4, int(u * 4.2) + 1)
    step_local = (u * 4.0) % 1.0
    band = max(4, h // 4)

    out = prev.copy()
    cut_y = min(h, step * band)
    out[:cut_y] = live[:cut_y]
    # Crisp bright white shutter flash bar on the leading edge of each newly revealed step
    if step_local < 0.42:
        y0 = (step - 1) * band
        bar_h = max(4, int(band * (0.85 * (1.0 - step_local / 0.42))))
        out[y0 : min(h, y0 + bar_h)] = (242, 246, 244)
    return out


# ---------------------------------------------------------------------------
# 7. Gym: White Border Punch Zoom / Rack-Focus Snap (`gy_border_punch_focus`)
# ---------------------------------------------------------------------------
def render_gy_border_punch_focus(
    frame_bgr: np.ndarray, progress: float, _frame_idx: int, event: Any, ctx: EffectRenderContext
) -> np.ndarray:
    """High-energy 4% beat punch-in zoom with contracting white frame border OR sharp rack-focus entrance snap."""
    h, w = frame_bgr.shape[:2]
    p = event.parameters or {}
    mode = str(p.get("mode", "border")).strip().lower()
    edge_side = str(p.get("edge_side", "none")).strip().lower()

    out = apply_gym_teal_grade(frame_bgr, edge_side=edge_side)
    u = _clamp01(progress)

    if mode == "focus":
        sig = max(0.0, (1.0 - min(1.0, u / 0.45)) ** 2 * (7.5 * max(w, h) / 1080.0))
        if sig >= 0.4:
            out = cv2.GaussianBlur(out, (0, 0), sig)
    else:
        z = 1.0 + 0.055 * (1.0 - u)
        mat = cv2.getRotationMatrix2D((w * 0.5, h * 0.5), 0.0, z)
        out = cv2.warpAffine(out, mat, (w, h), borderMode=cv2.BORDER_REFLECT)
        b = max(3, int(min(w, h) * 0.042 * (1.0 - u * 0.65)))
        out[:b] = (245, 248, 246)
        out[-b:] = (245, 248, 246)
        out[:, :b] = (245, 248, 246)
        out[:, -b:] = (245, 248, 246)
    return out


# ---------------------------------------------------------------------------
# Unified Dispatcher
# ---------------------------------------------------------------------------
GYM_FRAME_RENDERERS: dict[str, Any] = {
    "gy_slit_red_title": render_gy_slit_red_title,
    "gy_bw_plate_flicker": render_gy_bw_plate_flicker,
    "gy_sweep_bw_bands": render_gy_sweep_bw_bands,
    "gy_side_panels_outro": render_gy_side_panels_outro,
    "gy_clone_rise_split": render_gy_clone_rise_split,
    "gy_stepped_white_wipe": render_gy_stepped_white_wipe,
    "gy_border_punch_focus": render_gy_border_punch_focus,
}


def dispatch_gym_frame(
    skill_id: str,
    frame_bgr: np.ndarray,
    progress: float,
    frame_idx: int,
    event: Any,
    ctx: EffectRenderContext,
) -> np.ndarray:
    fn = GYM_FRAME_RENDERERS.get(skill_id)
    if fn is None:
        return frame_bgr
    return fn(frame_bgr, progress, frame_idx, event, ctx)
