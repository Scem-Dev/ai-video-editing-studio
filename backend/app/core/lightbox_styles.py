"""Native Python/OpenCV/Pillow renderers porting the MIT-licensed Lightbox Editorial Skill (`lb_*`).

Attribution:
- Ported from Lightbox — Free Skill (MIT License).
- Bundled SIL OFL fonts in `backend/app/assets/lightbox/fonts/`:
  InstrumentSerif-Italic.woff2, InstrumentSerif-Regular.woff2, InterTight-Var.woff2,
  Inter-Var.woff2, PlayfairDisplay-Var.woff2.

Visual DNA:
- Warm-grey studio spotlight canvas with cast diagonal window-blind shadows, faint graph grid, and fine grain.
- Editorial typography pairing: graceful `Instrument Serif Italic` setup lines over bold `Inter Tight` headlines.
- Single crimson accent (`#f0352b`) for sweeping highlight labels, active glass-card indices, and hand-drawn pen marks.
- Interactive tactile objects (thermal receipt printer, brushed-chrome stopwatch), behind-the-head giant words &
  playing tile rows, obsidian glass cards with running edge lights, selection drag boxes, and circle-wipe splits.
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

LB_FONTS_DIR = Path(__file__).resolve().parent.parent / "assets" / "lightbox" / "fonts"
LB_RED_HEX = "#f0352b"


def _clamp01(x: float) -> float:
    return max(0.0, min(1.0, float(x)))


def _ease_out3(x: float) -> float:
    u = _clamp01(x)
    return 1.0 - ((1.0 - u) ** 3)


def _ease_io3(x: float) -> float:
    u = _clamp01(x)
    return 4.0 * u * u * u if u < 0.5 else 1.0 - ((-2.0 * u + 2.0) ** 3) / 2.0


@lru_cache(maxsize=128)
def _load_lb_font(role: str, size: int, weight: int = 700) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    px = max(10, int(size))
    mapping = {
        "italic": LB_FONTS_DIR / "InstrumentSerif-Italic.woff2",
        "serif": LB_FONTS_DIR / "InstrumentSerif-Regular.woff2",
        "playfair": LB_FONTS_DIR / "PlayfairDisplay-Var.woff2",
        "bold": LB_FONTS_DIR / "InterTight-Var.woff2",
        "inter": LB_FONTS_DIR / "Inter-Var.woff2",
    }
    fp = mapping.get(role, LB_FONTS_DIR / "InterTight-Var.woff2")
    if fp.is_file():
        try:
            f = ImageFont.truetype(str(fp), px)
            if role in ("bold", "inter", "playfair"):
                try:
                    f.set_variation_by_axes([max(100, min(900, int(weight)))])
                except Exception:  # noqa: BLE001
                    pass
            return f
        except Exception:  # noqa: BLE001
            pass
    fallback = "C:/Windows/Fonts/georgiai.ttf" if role == "italic" else "C:/Windows/Fonts/segoeuib.ttf"
    try:
        return ImageFont.truetype(fallback, px)
    except Exception:  # noqa: BLE001
        return ImageFont.load_default()


def _fit_lb_font(
    draw: ImageDraw.ImageDraw,
    text: str,
    max_w: float,
    target_px: int,
    role: str = "bold",
    weight: int = 700,
    min_px: int = 12,
) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    px = max(min_px, int(target_px))
    while px > min_px:
        f = _load_lb_font(role, px, weight=weight)
        bb = draw.textbbox((0, 0), text, font=f)
        if (bb[2] - bb[0]) <= max_w:
            return f
        px = max(min_px, int(px * 0.88))
    return _load_lb_font(role, min_px, weight=weight)


def _lb_ink_rgba(alpha: int = 245) -> tuple[int, int, int, int]:
    """Return high-contrast text ink matching the active palette-tinted Lightbox backdrop."""
    from app.core.color_palettes import get_active_studio_palette

    pal = get_active_studio_palette()
    if pal is not None:
        return (248, 250, 252, alpha)
    return (24, 24, 28, alpha)


def _lightbox_spotlight_bgr(width: int, height: int) -> np.ndarray:
    """Palette-harmonized Lightbox spotlight studio ground + faint grid + diagonal window shadows + grain."""
    from app.core.color_palettes import get_active_studio_palette

    pal = get_active_studio_palette()
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    rx = (xx - width * 0.50) / max(1.0, width * 0.72)
    ry = (yy - height * 0.48) / max(1.0, height * 0.58)
    dist = np.clip(np.sqrt(rx * rx + ry * ry), 0.0, 1.25)

    # Subtle architectural graph grid in the center spotlight
    step = max(18, int(min(width, height) * 0.068))
    grid_mask = ((xx.astype(np.int32) % step == 0) | (yy.astype(np.int32) % step == 0)).astype(np.float32)
    center_fade = np.clip(1.0 - dist * 1.1, 0.0, 1.0)

    # Soft cast window-frame shadows (diagonal mullions + vertical light bars)
    mullion_v = np.exp(-(((xx / max(1.0, width) - 0.14) / 0.045) ** 2)) + np.exp(
        -(((xx / max(1.0, width) - 0.86) / 0.05) ** 2)
    )
    diag = (xx * 0.35 + yy * 0.94) / max(1.0, height)
    slats = (0.5 + 0.5 * np.sin(diag * math.pi * 6.0)) ** 3
    shadow = np.clip(mullion_v * 24.0 + slats * 12.0, 0.0, 34.0)
    k = max(15, int(min(width, height) * 0.05) | 1)
    shadow = cv2.GaussianBlur(shadow.astype(np.float32), (k, k), 0)
    grain = np.random.default_rng(42).normal(0.0, 2.0, (height, width)).astype(np.float32)

    if pal is not None:
        # Rich active-palette studio spotlight (matches video's ColorHunt theme — zero blinding white flash!)
        sd = hex_to_rgba(pal.surface_dark_hex, 255)[:3]
        pr = hex_to_rgba(pal.primary_hex, 255)[:3]
        spot_w = np.clip(1.0 - (dist**1.15) * 0.72, 0.18, 1.0)
        adj = grid_mask * center_fade * 14.0 - shadow * 0.65 + grain
        r = sd[0] * (1.0 - spot_w * 0.38) + pr[0] * (spot_w * 0.38) + adj
        g = sd[1] * (1.0 - spot_w * 0.38) + pr[1] * (spot_w * 0.38) + adj
        b = sd[2] * (1.0 - spot_w * 0.38) + pr[2] * (spot_w * 0.38) + adj
        return np.stack([np.clip(b, 0, 255), np.clip(g, 0, 255), np.clip(r, 0, 255)], axis=-1).astype(np.uint8)

    base = np.clip(244.0 - 78.0 * (dist**1.15), 146.0, 246.0)
    base -= grid_mask * center_fade * 10.0
    base = np.clip(base - shadow, 108.0, 248.0)
    luma = np.clip(base + grain, 0, 255)
    return np.stack([np.clip(luma - 3, 0, 255), np.clip(luma - 1, 0, 255), luma], axis=-1).astype(np.uint8)


def _draw_sweeping_red_label(
    canvas: Image.Image,
    cx: float,
    cy: float,
    text: str,
    max_w: float,
    font_px: int,
    red_rgba: tuple[int, int, int, int],
    sweep_p: float,
) -> tuple[int, int]:
    """Lightbox red highlight bar sweeping smoothly left-to-right revealing crisp white bold text."""
    if not text or sweep_p <= 0.01:
        return 0, 0
    tmp = ImageDraw.Draw(canvas, "RGBA")
    f = _fit_lb_font(tmp, text, max_w * 0.88, font_px, role="bold", weight=800, min_px=13)
    bb = tmp.textbbox((0, 0), text, font=f)
    tw, th = bb[2] - bb[0], bb[3] - bb[1]
    pad_x = max(10, int(th * 0.38))
    pad_y = max(6, int(th * 0.22))
    bw, bh = tw + pad_x * 2, th + pad_y * 2

    lbl = Image.new("RGBA", (bw, bh), (0, 0, 0, 0))
    ld = ImageDraw.Draw(lbl, "RGBA")
    ld.rectangle((0, 0, bw, bh), fill=red_rgba)
    ld.text((pad_x - bb[0], pad_y - bb[1]), text, font=f, fill=(255, 255, 255, 255))

    vis_w = max(2, int(round(bw * _ease_io3(sweep_p))))
    cropped = lbl.crop((0, 0, vis_w, bh))
    px = int(round(cx - bw * 0.5))
    py = int(round(cy - bh * 0.5))

    # Subtle red-tinted drop shadow
    sh = Image.new("RGBA", (vis_w + 16, bh + 16), (0, 0, 0, 0))
    ImageDraw.Draw(sh, "RGBA").rectangle((8, 12, 8 + vis_w, 12 + bh), fill=(110, 12, 8, 65))
    sh = sh.filter(ImageFilter.GaussianBlur(radius=5))
    canvas.alpha_composite(sh, (px - 8, py - 6))
    canvas.alpha_composite(cropped, (px, py))
    return bw, bh


def _draw_hand_pen_strike(
    draw: ImageDraw.ImageDraw,
    x1: float,
    x2: float,
    y: float,
    color: tuple[int, int, int, int],
    prog: float,
    width: int = 5,
) -> None:
    if prog <= 0.01:
        return
    p = _ease_out3(prog)
    n = max(4, int(24 * p))
    pts = []
    for i in range(n + 1):
        u = i / 24.0
        if u > p:
            break
        px = x1 + (x2 - x1) * u
        py = y + math.sin(u * math.pi * 1.5) * 2.4
        pts.append((px, py))
    if len(pts) >= 2:
        draw.line(pts, fill=color, width=max(2, width), joint="curve")


def _draw_hand_pen_circle(
    draw: ImageDraw.ImageDraw,
    cx: float,
    cy: float,
    rx: float,
    ry: float,
    color: tuple[int, int, int, int],
    prog: float,
    width: int = 5,
) -> None:
    if prog <= 0.01:
        return
    p = _ease_out3(prog)
    steps = 44
    pts = []
    for i in range(int(steps * p) + 1):
        u = i / float(steps)
        ang = -2.35 + u * math.pi * 2.16
        k = 1.0 + (u - 0.5) * 0.06
        pts.append((cx + math.cos(ang) * rx * k, cy + math.sin(ang) * ry * k))
    if len(pts) >= 2:
        draw.line(pts, fill=color, width=max(2, width), joint="curve")


# ---------------------------------------------------------------------------
# 1. Lightbox: Thermal Receipt Printer (`lb_receipt_printer`)
# ---------------------------------------------------------------------------
def render_lb_receipt_printer(
    frame_bgr: np.ndarray, progress: float, _frame_idx: int, event: Any, ctx: EffectRenderContext
) -> np.ndarray:
    """Window-shadow spotlight + glossy black printer slot feeding an itemized receipt cleanly above subtitles."""
    from app.core.adaptive_style_engine import resolve_adaptive_style

    h, w = frame_bgr.shape[:2]
    p = event.parameters or {}
    ad = resolve_adaptive_style(frame_bgr, event, ctx, default_accent_hex=LB_RED_HEX)
    accent_hex = (
        str(p.get("accent_hex") or LB_RED_HEX) if ad.visual_style_mode == "lightbox_editorial" else ad.accent_hex
    )
    red = hex_to_rgba(accent_hex, 255)
    setup_line = str(p.get("setup_line", "you needed")).strip()
    receipt_title = str(p.get("receipt_title", "ONE EDIT")).strip().upper()
    receipt_sub = str(p.get("receipt_sub", "before AI")).strip()
    raw_rows = str(p.get("items", "After Effects:1x|Hours:a lot|Skills:a lot"))
    rows = []
    for chunk in raw_rows.split("|"):
        k, _, v = chunk.partition(":")
        if k.strip():
            rows.append((k.strip(), v.strip() or "1x"))
    rows = rows[:4]
    label_text = str(p.get("label_text", "a lot of skills")).strip()

    out = _lightbox_spotlight_bgr(w, h).copy()
    canvas = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(canvas, "RGBA")
    base_dim = min(w, h)
    cx = w * 0.50

    # Top italic serif setup line (lifted cleanly in portrait so entire receipt + stamp clear bottom subtitles!)
    if setup_line:
        f_it = _fit_lb_font(draw, setup_line, w * 0.80, int(base_dim * 0.082), role="italic", min_px=16)
        bb = draw.textbbox((0, 0), setup_line, font=f_it)
        a_top = int(255 * _ease_out3(_clamp01(progress * 5.0)))
        draw.text(
            (cx - (bb[2] - bb[0]) * 0.5, h * (0.085 if h > w else 0.075)),
            setup_line,
            font=f_it,
            fill=(18, 18, 20, a_top),
        )

    # Printer slot geometry — strictly above portrait subtitle band (y <= 0.65 including bottom stamp!)
    slot_w = int(base_dim * (0.64 if h > w else 0.56))
    slot_h = max(24, int(slot_w * 0.14))
    slot_y = int(h * (0.545 if h > w else 0.68))
    sx1, sx2 = int(cx - slot_w * 0.5), int(cx + slot_w * 0.5)

    # Paper receipt feeding upward out of the slot
    paper_w = int(slot_w * 0.78)
    full_paper_h = int(base_dim * (0.50 if h > w else 0.48))
    feed_p = _ease_out3(_clamp01((progress - 0.04) / 0.48))
    vis_h = max(14, int(full_paper_h * feed_p))
    px1 = int(cx - paper_w * 0.5)
    py_bot = slot_y + int(slot_h * 0.35)
    py_top = py_bot - vis_h

    # Receipt paper patch (clipped cleanly at the slot mouth)
    paper = Image.new("RGBA", (paper_w + 20, full_paper_h + 24), (0, 0, 0, 0))
    pd = ImageDraw.Draw(paper, "RGBA")
    # Jagged top edge polygon
    teeth = 14
    tooth_w = paper_w / teeth
    poly = []
    for i in range(teeth):
        poly.append((10 + i * tooth_w, 14))
        poly.append((10 + (i + 0.5) * tooth_w, 8))
    poly.extend([(10 + paper_w, 14), (10 + paper_w, full_paper_h + 14), (10, full_paper_h + 14)])
    pd.polygon(poly, fill=(252, 251, 248, 255), outline=(220, 218, 214, 255))

    # Receipt typography
    f_rt = _fit_lb_font(pd, receipt_title, paper_w * 0.84, int(paper_w * 0.14), role="bold", weight=800, min_px=12)
    bb_rt = pd.textbbox((0, 0), receipt_title, font=f_rt)
    pd.text((10 + (paper_w - (bb_rt[2] - bb_rt[0])) * 0.5, 24), receipt_title, font=f_rt, fill=(16, 16, 18, 255))

    f_rs = _fit_lb_font(pd, receipt_sub, paper_w * 0.76, int(paper_w * 0.085), role="italic", min_px=10)
    bb_rs = pd.textbbox((0, 0), receipt_sub, font=f_rs)
    pd.text(
        (10 + (paper_w - (bb_rs[2] - bb_rs[0])) * 0.5, 30 + (bb_rt[3] - bb_rt[1])),
        receipt_sub,
        font=f_rs,
        fill=(100, 100, 105, 255),
    )

    row_y = 54 + (bb_rt[3] - bb_rt[1]) + (bb_rs[3] - bb_rs[1])
    row_step = max(20, int(full_paper_h * 0.165))
    val_px = max(10, int(paper_w * 0.092))
    f_rk = _load_lb_font("bold", val_px, weight=700)
    f_rv = _load_lb_font("italic", val_px)
    # Windows Segoe UI supports ₹ cleanly; fallback to "Rs." if unavailable so zero missing-glyph boxes appear!
    f_rupee: ImageFont.FreeTypeFont | ImageFont.ImageFont | None = None
    for sys_fp in ("C:/Windows/Fonts/segoeui.ttf", "C:/Windows/Fonts/arial.ttf"):
        if Path(sys_fp).is_file():
            try:
                f_rupee = ImageFont.truetype(sys_fp, val_px)
                break
            except Exception:  # noqa: BLE001
                continue
    for k_txt, v_txt in rows:
        k_clean = k_txt[:18]
        v_clean = v_txt[:12]
        if "₹" in k_clean and f_rupee is None:
            k_clean = k_clean.replace("₹", "Rs.")
        if "₹" in v_clean:
            if f_rupee is not None:
                val_font = f_rupee
            else:
                v_clean = v_clean.replace("₹", "Rs.")
                val_font = f_rv
        else:
            val_font = f_rv
        key_font = f_rupee if ("₹" in k_clean and f_rupee is not None) else f_rk
        pd.text((22, row_y), k_clean, font=key_font, fill=(20, 20, 22, 255))
        bb_v = pd.textbbox((0, 0), v_clean, font=val_font)
        pd.text((10 + paper_w - 14 - (bb_v[2] - bb_v[0]), row_y), v_clean, font=val_font, fill=(72, 74, 82, 255))
        row_y += row_step

    cropped_paper = paper.crop((0, 0, paper_w + 20, min(paper.height, vis_h + 14)))
    canvas.alpha_composite(cropped_paper, (px1 - 10, py_top))

    # Glossy black thermal printer bezel sitting over the paper exit slot
    draw = ImageDraw.Draw(canvas, "RGBA")
    rad = max(8, slot_h // 3)
    draw.rounded_rectangle((sx1 + 4, slot_y + 7, sx2 + 4, slot_y + slot_h + 7), radius=rad, fill=(0, 0, 0, 105))
    draw.rounded_rectangle(
        (sx1, slot_y, sx2, slot_y + slot_h), radius=rad, fill=(22, 22, 25, 255), outline=(65, 65, 72, 255), width=2
    )
    # Recessed black paper mouth slit + glowing status LED
    draw.rounded_rectangle(
        (px1 - 8, slot_y + int(slot_h * 0.34), px1 + paper_w + 8, slot_y + int(slot_h * 0.56)),
        radius=4,
        fill=(6, 6, 8, 255),
    )
    led_r = max(3, int(slot_h * 0.10))
    led_x, led_y = sx2 - int(slot_h * 0.45), slot_y + int(slot_h * 0.30)
    draw.ellipse((led_x - led_r, led_y - led_r, led_x + led_r, led_y + led_r), fill=red)

    # Sweeping accent label strictly ABOVE bottom subtitle safe zone (y <= 0.64 * h in portrait!)
    if label_text and progress > 0.24:
        stamp_y = min(int(h * 0.64), slot_y + slot_h + int(base_dim * 0.068))
        _draw_sweeping_red_label(
            canvas,
            cx,
            stamp_y,
            label_text,
            w * 0.80,
            int(base_dim * 0.076),
            red,
            _clamp01((progress - 0.24) / 0.22),
        )

    return alpha_composite_bgr_over_rgba(out, canvas)


# ---------------------------------------------------------------------------
# 2. Lightbox: 3D Chrome Stopwatch (`lb_chrome_stopwatch`)
# ---------------------------------------------------------------------------
def render_lb_chrome_stopwatch(
    frame_bgr: np.ndarray, progress: float, _frame_idx: int, event: Any, ctx: EffectRenderContext
) -> np.ndarray:
    """Brushed-chrome stopwatch with live red sweeping sector, italic serif setup, red label & pen strike."""
    h, w = frame_bgr.shape[:2]
    p = event.parameters or {}
    from app.core.color_palettes import resolve_active_accent_hex

    red = hex_to_rgba(resolve_active_accent_hex(str(p.get("accent_hex") or LB_RED_HEX)), 255)
    setup_line = str(p.get("setup_line") or "").strip()
    highlight_label = str(p.get("highlight_label") or p.get("headline") or "").strip()
    strike_prefix = str(p.get("strike_prefix") or "").strip()
    strike_word = str(p.get("strike_word") or "").strip()

    out = _lightbox_spotlight_bgr(w, h).copy()
    canvas = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(canvas, "RGBA")
    base_dim = min(w, h)
    cx = w * 0.50
    cy = h * (0.40 if h > w else 0.48)

    # Top italic serif + sweeping highlight bar (palette-harmonized high-contrast ink!)
    f_it = _fit_lb_font(draw, setup_line or " ", w * 0.84, int(base_dim * 0.070), role="italic", min_px=15)
    if setup_line:
        bb = draw.textbbox((0, 0), setup_line, font=f_it)
        draw.text(
            (cx - (bb[2] - bb[0]) * 0.5, h * (0.08 if h > w else 0.05)), setup_line, font=f_it, fill=_lb_ink_rgba(250)
        )
    if highlight_label and progress > 0.16:
        _draw_sweeping_red_label(
            canvas,
            cx,
            h * (0.16 if h > w else 0.15),
            highlight_label,
            w * 0.82,
            int(base_dim * 0.078),
            red,
            _clamp01((progress - 0.16) / 0.24),
        )

    # Brushed-chrome stopwatch body
    r = base_dim * (0.20 if h > w else 0.21) * (0.85 + 0.15 * _ease_out3(_clamp01(progress * 4.0)))
    # Soft cast shadow beneath watch
    sh = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    ImageDraw.Draw(sh, "RGBA").ellipse((cx - r + 6, cy - r + 14, cx + r + 6, cy + r + 14), fill=(0, 0, 0, 75))
    sh = sh.filter(ImageFilter.GaussianBlur(radius=max(6, int(r * 0.12))))
    canvas.alpha_composite(sh)
    draw = ImageDraw.Draw(canvas, "RGBA")

    # Top crown + right angled pusher
    cr_w = int(r * 0.28)
    draw.rectangle((cx - cr_w * 0.35, cy - r * 1.18, cx + cr_w * 0.35, cy - r * 0.98), fill=(120, 124, 130, 255))
    draw.rounded_rectangle(
        (cx - cr_w * 0.5, cy - r * 1.34, cx + cr_w * 0.5, cy - r * 1.14),
        radius=4,
        fill=(58, 60, 66, 255),
        outline=(180, 184, 190, 255),
        width=2,
    )
    # Metallic bezel rings
    draw.ellipse(
        (cx - r, cy - r, cx + r, cy + r),
        fill=(196, 200, 206, 255),
        outline=(92, 96, 102, 255),
        width=max(2, int(r * 0.03)),
    )
    ir = r * 0.86
    draw.ellipse(
        (cx - ir, cy - ir, cx + ir, cy + ir),
        fill=(250, 250, 252, 255),
        outline=(145, 148, 154, 255),
        width=max(2, int(r * 0.025)),
    )

    # Sweeping crimson sector (0 -> 108 deg)
    sweep_deg = 108.0 * _ease_io3(_clamp01((progress - 0.12) / 0.55))
    if sweep_deg > 1.0:
        sr = ir * 0.90
        draw.pieslice(
            (cx - sr, cy - sr, cx + sr, cy + sr), start=-90.0, end=-90.0 + sweep_deg, fill=(red[0], red[1], red[2], 215)
        )

    # Crisp tick marks around dial
    for i in range(60):
        ang = math.radians(-90.0 + i * 6.0)
        is_maj = i % 5 == 0
        r0 = ir * (0.78 if is_maj else 0.85)
        r1 = ir * 0.93
        draw.line(
            [(cx + math.cos(ang) * r0, cy + math.sin(ang) * r0), (cx + math.cos(ang) * r1, cy + math.sin(ang) * r1)],
            fill=(28, 30, 34, 255),
            width=max(1, int(r * (0.022 if is_maj else 0.010))),
        )

    # Dial numerals (12, 3, 6, 9)
    f_dial = _load_lb_font("bold", max(9, int(r * 0.15)), weight=700)
    for num, deg in (("12", -90), ("3", 0), ("6", 90), ("9", 180)):
        ang = math.radians(deg)
        nx, ny = cx + math.cos(ang) * ir * 0.64, cy + math.sin(ang) * ir * 0.64
        bb_n = draw.textbbox((0, 0), num, font=f_dial)
        draw.text(
            (nx - (bb_n[2] - bb_n[0]) * 0.5, ny - (bb_n[3] - bb_n[1]) * 0.55), num, font=f_dial, fill=(24, 24, 28, 255)
        )

    # Live spinning stopwatch hands
    h_ang = math.radians(-90.0 + sweep_deg)
    draw.line(
        [(cx, cy), (cx + math.cos(h_ang) * ir * 0.78, cy + math.sin(h_ang) * ir * 0.78)],
        fill=(20, 20, 24, 255),
        width=max(2, int(r * 0.032)),
    )
    red_ang = math.radians(-90.0 + sweep_deg * 2.6)
    draw.line(
        [(cx, cy), (cx + math.cos(red_ang) * ir * 0.84, cy + math.sin(red_ang) * ir * 0.84)],
        fill=red,
        width=max(2, int(r * 0.022)),
    )
    cr = max(3, int(r * 0.06))
    draw.ellipse((cx - cr, cy - cr, cx + cr, cy + cr), fill=(24, 24, 28, 255))

    # Bottom contrast + red pen strikethrough — proper bearing offset so lines NEVER collide!
    if progress > 0.40 and (strike_prefix or strike_word):
        ink_main = _lb_ink_rgba(245)
        by = min(h * (0.58 if h > w else 0.72), cy + r + int(base_dim * 0.055))
        if strike_prefix:
            bb_p = draw.textbbox((0, 0), strike_prefix, font=f_it)
            draw.text((cx - (bb_p[2] - bb_p[0]) * 0.5 - bb_p[0], by - bb_p[1]), strike_prefix, font=f_it, fill=ink_main)
            by += (bb_p[3] - bb_p[1]) + 14
        if strike_word:
            f_sw = _fit_lb_font(draw, strike_word, w * 0.78, int(base_dim * 0.072), role="bold", weight=800, min_px=14)
            bb_sw = draw.textbbox((0, 0), strike_word, font=f_sw)
            sw_w, sw_h = bb_sw[2] - bb_sw[0], bb_sw[3] - bb_sw[1]
            sx0 = cx - sw_w * 0.5
            draw.text((sx0 - bb_sw[0], by - bb_sw[1]), strike_word, font=f_sw, fill=ink_main)
            _draw_hand_pen_strike(
                draw,
                sx0 - 8,
                sx0 + sw_w + 8,
                by + sw_h * 0.55,
                red,
                _clamp01((progress - 0.55) / 0.25),
                width=max(3, int(base_dim * 0.009)),
            )

    return alpha_composite_bgr_over_rgba(out, canvas)


# ---------------------------------------------------------------------------
# 3. Lightbox: Dark Glass Card with Running Edge Light (`lb_glass_edge_card`)
# ---------------------------------------------------------------------------
def render_lb_glass_edge_card(
    canvas: Image.Image, progress: float, _frame_idx: int, event: Any, ctx: EffectRenderContext
) -> None:
    """Obsidian diagonal glass card with animated glowing perimeter gleam & sequential red italic rows."""
    w, h = canvas.size
    p = event.parameters or {}
    from app.core.color_palettes import resolve_active_accent_hex

    red = hex_to_rgba(resolve_active_accent_hex(str(p.get("accent_hex") or LB_RED_HEX)), 255)
    title = str(p.get("title", "How it works")).strip()
    raw_rows = str(p.get("rows", "Film it once|AI edits every beat|Export ready in minutes"))
    rows = [r.strip() for r in raw_rows.replace(";", "|").split("|") if r.strip()][:4]

    base_dim = min(w, h)
    enter = _ease_out3(_clamp01(progress * 4.0))
    cw = int(w * (0.84 if h > w else 0.58))
    ch = int(max(78, h * (0.20 if h > w else 0.34)))
    x1 = (w - cw) // 2
    y1 = int(h * (0.64 if h > w else 0.58) + (1.0 - enter) * 24)
    x2, y2 = x1 + cw, y1 + ch
    rad = max(12, int(ch * 0.14))

    # Diagonal obsidian-to-charcoal glass fill
    draw = ImageDraw.Draw(canvas, "RGBA")
    draw.rounded_rectangle((x1 + 4, y1 + 8, x2 + 4, y2 + 8), radius=rad, fill=(0, 0, 0, 125))
    draw.rounded_rectangle((x1, y1, x2, y2), radius=rad, fill=(22, 24, 28, 232), outline=(88, 92, 102, 195), width=2)

    # Animated bright specular gleam traveling along top & bottom edges
    gleam_x = x1 + rad + int((cw - rad * 2) * ((progress * 1.4) % 1.0))
    gleam_w = max(24, cw // 4)
    gx0, gx1 = max(x1 + rad, gleam_x - gleam_w // 2), min(x2 - rad, gleam_x + gleam_w // 2)
    draw.line([(gx0, y1 + 1), (gx1, y1 + 1)], fill=(255, 255, 255, 225), width=3)
    draw.line([(x2 - (gx1 - x1), y2 - 1), (x2 - (gx0 - x1), y2 - 1)], fill=(255, 255, 255, 160), width=2)

    pad = max(12, cw // 18)
    f_hdr = _load_lb_font("inter", max(9, int(ch * 0.12)), weight=500)
    draw.text((x1 + pad, y1 + int(ch * 0.10)), title, font=f_hdr, fill=(160, 166, 178, 235))
    badge_txt = f"{len(rows)} steps"
    bb_b = draw.textbbox((0, 0), badge_txt, font=f_hdr)
    bx1 = x2 - pad - (bb_b[2] - bb_b[0]) - 14
    draw.rounded_rectangle((bx1, y1 + int(ch * 0.08), x2 - pad, y1 + int(ch * 0.24)), radius=6, fill=(44, 48, 56, 220))
    draw.text((bx1 + 7, y1 + int(ch * 0.10)), badge_txt, font=f_hdr, fill=(215, 220, 230, 240))

    # Sequential rows: active row bright white + crimson italic index; older rows softly dimmed
    active_idx = min(len(rows) - 1, int(_clamp01(progress / 0.85) * len(rows))) if rows else 0
    row_top = y1 + int(ch * 0.30)
    row_h = max(16, int((ch * 0.64) / max(1, len(rows))))
    f_num = _load_lb_font("italic", max(11, int(row_h * 0.62)))
    f_txt = _fit_lb_font(
        draw,
        max(rows, key=len) if rows else "Step",
        cw - pad * 3 - 26,
        max(11, int(row_h * 0.56)),
        role="bold",
        weight=700,
        min_px=10,
    )

    for idx, r_txt in enumerate(rows):
        if idx > active_idx:
            break
        ry = row_top + idx * row_h
        is_cur = idx == active_idx
        num_col = red if is_cur else (120, 124, 134, 190)
        txt_col = (252, 252, 255, 255) if is_cur else (145, 150, 160, 205)
        draw.text((x1 + pad, ry), f"{idx + 1:02d}", font=f_num, fill=num_col)
        draw.text((x1 + pad + max(24, int(base_dim * 0.055)), ry + 1), r_txt[:34], font=f_txt, fill=txt_col)


# ---------------------------------------------------------------------------
# 4. Lightbox: Behind-Head Giant Word + Video Tiles (`lb_behind_head_word_tiles`)
# ---------------------------------------------------------------------------
def render_lb_behind_head_word_tiles(
    frame_bgr: np.ndarray, progress: float, _frame_idx: int, event: Any, ctx: EffectRenderContext
) -> np.ndarray:
    """Real-color speaker in front of contrast-adaptive giant bold word rising cleanly above hairline + video tiles."""
    from app.core.adaptive_style_engine import compute_face_safe_layout, resolve_adaptive_style

    h, w = frame_bgr.shape[:2]
    p = event.parameters or {}
    word = str(p.get("word", "SHOW")).strip().upper()[:10]
    mode = str(p.get("mode", "word")).strip().lower()
    tel = ctx.telemetry_at(float(getattr(event, "start_sec", 0.0)))
    fbox = list(tel.face_box_norm) if (tel and tel.face_box_norm) else None
    layout = compute_face_safe_layout(w, h, fbox)
    ad = resolve_adaptive_style(frame_bgr, event, ctx, region_y0=0.06, region_y1=0.45)

    back_canvas = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(back_canvas, "RGBA")
    base_dim = min(w, h)

    # Optional sleek frosted editorial glass tiles gliding in open upper backdrop (never self-cloning speaker face!)
    if mode in ("tiles", "word_and_tiles"):
        tile_w = int(w * (0.24 if h > w else 0.16))
        tile_h = int(tile_w * 0.72)
        gap = max(12, int(tile_w * 0.16))
        ty = int(max(h * 0.07, layout.head_top_y - tile_h * 1.15))
        card_rgba = hex_to_rgba(ad.backdrop_dark_hex, 128) if ad.is_light_bg else hex_to_rgba(ad.accent_hex, 72)
        edge_rgba = hex_to_rgba(ad.accent_hex, 165)
        tile_im = Image.new("RGBA", (tile_w, tile_h), (0, 0, 0, 0))
        td = ImageDraw.Draw(tile_im, "RGBA")
        td.rounded_rectangle(
            (0, 0, tile_w - 1, tile_h - 1),
            radius=max(10, tile_w // 10),
            fill=card_rgba,
            outline=edge_rgba,
            width=2,
        )
        scroll_x = int(-progress * (tile_w + gap) * 1.1)
        for k in range(5):
            tx = scroll_x + k * (tile_w + gap)
            if -tile_w < tx < w:
                back_canvas.alpha_composite(tile_im, (tx, ty))

    # Giant bold word rising cleanly ABOVE/SKIMMING hairline with automatic light/dark wall contrast!
    if mode in ("word", "word_and_tiles") and word:
        draw = ImageDraw.Draw(back_canvas, "RGBA")
        f_big = _fit_lb_font(draw, word, w * 0.92, int(base_dim * 0.29), role="bold", weight=800, min_px=26)
        bb = draw.textbbox((0, 0), word, font=f_big)
        tw, th = bb[2] - bb[0], bb[3] - bb[1]
        rise = (1.0 - _ease_out3(_clamp01(progress * 3.8))) * th * 0.45
        wx = (w - tw) * 0.5 - bb[0]
        wy = max(h * 0.08, layout.head_top_y - th * 0.72) + rise
        # On bright marble/white walls: use deep rich theme ink so word is 100% crisp instead of white-on-white!
        word_fill = ad.text_on_video_rgba if ad.is_light_bg else (255, 255, 255, 252)
        sh_fill = ad.shadow_on_video_rgba if ad.is_light_bg else (0, 0, 0, 155)
        draw.text((wx + 3, wy + 5), word, font=f_big, fill=sh_fill)
        draw.text((wx, wy), word, font=f_big, fill=word_fill)

    bg_with_art = alpha_composite_bgr_over_rgba(frame_bgr, back_canvas)
    fg_mask = compute_foreground_mask(frame_bgr, fbox)
    return composite_foreground_over(bg_with_art, frame_bgr, fg_mask)


# ---------------------------------------------------------------------------
# 5. Lightbox: Selection Drag Box + Pen Circle (`lb_selection_drag_box`)
# ---------------------------------------------------------------------------
def render_lb_selection_drag_box(
    frame_bgr: np.ndarray, progress: float, _frame_idx: int, event: Any, ctx: EffectRenderContext
) -> np.ndarray:
    """Spotlight editorial scene: ghost words turn jet-black as an I-beam selection box drags across + red pen mark."""
    h, w = frame_bgr.shape[:2]
    p = event.parameters or {}
    from app.core.color_palettes import resolve_active_accent_hex

    red = hex_to_rgba(resolve_active_accent_hex(str(p.get("accent_hex") or LB_RED_HEX)), 255)
    kicker = str(p.get("kicker") or "").strip()
    phrase = str(p.get("phrase") or p.get("headline") or "").strip()

    out = _lightbox_spotlight_bgr(w, h).copy()
    canvas = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(canvas, "RGBA")
    base_dim = min(w, h)
    cx, cy = w * 0.50, h * 0.48
    ink_hi = _lb_ink_rgba(250)
    ghost_col = (148, 163, 184, 150) if ink_hi[0] > 200 else (182, 182, 186, 255)

    if kicker:
        f_k = _fit_lb_font(draw, kicker, w * 0.82, int(base_dim * 0.085), role="italic", min_px=15)
        bb_k = draw.textbbox((0, 0), kicker, font=f_k)
        draw.text((cx - (bb_k[2] - bb_k[0]) * 0.5, cy - base_dim * 0.215), kicker, font=f_k, fill=ink_hi)

    f_p = _fit_lb_font(draw, phrase or " ", w * 0.84, int(base_dim * 0.125), role="bold", weight=800, min_px=18)
    bb_p = draw.textbbox((0, 0), phrase or " ", font=f_p)
    tw, th = bb_p[2] - bb_p[0], bb_p[3] - bb_p[1]
    px0 = cx - tw * 0.5 - bb_p[0]
    py0 = cy - th * 0.45 - bb_p[1]

    # Ghost text first
    draw.text((px0, py0), phrase, font=f_p, fill=ghost_col)

    # Dragging selection box turning text crisp high-contrast ink under it
    sel_p = _ease_io3(_clamp01((progress - 0.14) / 0.42))
    bx1 = int(cx - tw * 0.5 - 10)
    by1 = int(cy - th * 0.5 - 10)
    by2 = int(cy + th * 0.6 + 10)
    bx2 = bx1 + max(4, int((tw + 20) * sel_p))

    if sel_p > 0.01:
        draw.rectangle((bx1, by1, bx2, by2), fill=(red[0], red[1], red[2], 42))
        ink_layer = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        ImageDraw.Draw(ink_layer, "RGBA").text((px0, py0), phrase, font=f_p, fill=ink_hi)
        clipped = ink_layer.crop((max(0, bx1), max(0, by1), min(w, bx2), min(h, by2)))
        canvas.alpha_composite(clipped, (max(0, bx1), max(0, by1)))

        # Crisp vertical I-beam handles with circular end dots
        draw = ImageDraw.Draw(canvas, "RGBA")
        dr = max(4, int(base_dim * 0.010))
        for hx, dot_y in ((bx1, by1), (bx2, by2)):
            draw.line([(hx, by1), (hx, by2)], fill=red, width=3)
            draw.ellipse((hx - dr, dot_y - dr, hx + dr, dot_y + dr), fill=red)

    # Hand-drawn crimson pen circle around phrase near the end
    if progress > 0.56:
        draw = ImageDraw.Draw(canvas, "RGBA")
        _draw_hand_pen_circle(
            draw,
            cx,
            cy + th * 0.06,
            tw * 0.58,
            th * 0.88,
            red,
            _clamp01((progress - 0.56) / 0.30),
            width=max(3, int(base_dim * 0.008)),
        )

    return alpha_composite_bgr_over_rgba(out, canvas)


# ---------------------------------------------------------------------------
# 6. Lightbox: Cutout Giant Word Filled With Video (`lb_cutout_video_word`)
# ---------------------------------------------------------------------------
def render_lb_cutout_video_word(
    frame_bgr: np.ndarray, progress: float, _frame_idx: int, event: Any, ctx: EffectRenderContext
) -> np.ndarray:
    """Giant bold editorial word filled bottom-to-top with live moving video inside its letterforms."""
    h, w = frame_bgr.shape[:2]
    p = event.parameters or {}
    kicker = str(p.get("kicker") or "").strip()
    word = str(p.get("word") or p.get("headline") or "").strip().upper()[:11]

    out = _lightbox_spotlight_bgr(w, h).copy()
    canvas = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(canvas, "RGBA")
    base_dim = min(w, h)
    cx, cy = w * 0.50, h * 0.50
    ink_hi = _lb_ink_rgba(245)

    if kicker:
        f_k = _fit_lb_font(draw, kicker, w * 0.82, int(base_dim * 0.082), role="italic", min_px=15)
        bb_k = draw.textbbox((0, 0), kicker, font=f_k)
        draw.text((cx - (bb_k[2] - bb_k[0]) * 0.5, cy - base_dim * 0.24), kicker, font=f_k, fill=ink_hi)

    f_w = _fit_lb_font(draw, word or " ", w * 0.90, int(base_dim * 0.36), role="bold", weight=900, min_px=30)
    bb_w = draw.textbbox((0, 0), word or " ", font=f_w)
    tw, th = bb_w[2] - bb_w[0], bb_w[3] - bb_w[1]
    wx = cx - tw * 0.5 - bb_w[0]
    wy = cy - th * 0.5 - bb_w[1]

    # Ghost outline letters underneath
    draw.text((wx, wy), word, font=f_w, fill=(148, 163, 184, 150) if ink_hi[0] > 200 else (195, 194, 192, 255))
    out = alpha_composite_bgr_over_rgba(out, canvas)

    # Build crisp letterform mask rising bottom-to-top
    mask_img = Image.new("L", (w, h), 0)
    ImageDraw.Draw(mask_img).text((wx, wy), word, font=f_w, fill=255)
    mask_arr = np.asarray(mask_img, dtype=np.uint8).copy()
    fill_p = _ease_io3(_clamp01((progress - 0.12) / 0.48))
    cut_y = int(round((cy + th * 0.52) - (th * 1.10) * fill_p))
    if cut_y > 0:
        mask_arr[: min(h, cut_y), :] = 0

    # Deepen live video slightly so letterforms read bold and contrasty against light spotlight ground
    vid_rich = np.clip(frame_bgr.astype(np.float32) * 0.84, 0, 255).astype(np.uint8)
    return composite_foreground_over(out, vid_rich, mask_arr)


# ---------------------------------------------------------------------------
# 7. Lightbox: Circle Wipe -> Split Panel (`lb_circle_wipe_split`)
# ---------------------------------------------------------------------------
def render_lb_circle_wipe_split(
    frame_bgr: np.ndarray, progress: float, _frame_idx: int, event: Any, ctx: EffectRenderContext
) -> np.ndarray:
    """Expanding white circle wipe opening into a top-half editorial spotlight panel with live speaker below."""
    h, w = frame_bgr.shape[:2]
    p = event.parameters or {}
    from app.core.color_palettes import resolve_active_accent_hex

    red = hex_to_rgba(resolve_active_accent_hex(str(p.get("accent_hex") or LB_RED_HEX)), 255)
    italic_line = str(p.get("italic_line") or "").strip()
    bold_line = str(p.get("bold_line") or p.get("headline") or "").strip()
    badge = str(p.get("badge") or "").strip()
    base_dim = min(w, h)

    # Phase 1 (0..0.24): Signature Lightbox expanding white circle wipe from center
    if progress < 0.24:
        k = _ease_io3(progress / 0.24)
        rad = int(math.hypot(w, h) * 0.58 * k)
        canvas = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        ImageDraw.Draw(canvas, "RGBA").ellipse(
            (w * 0.5 - rad, h * 0.52 - rad, w * 0.5 + rad, h * 0.52 + rad),
            fill=(248, 248, 250, 255),
        )
        return alpha_composite_bgr_over_rgba(frame_bgr, canvas)

    # Phase 2 (0.24..1.0): Top 48% white spotlight panel slides neatly into place, speaker framed live below
    split_p = _ease_out3(_clamp01((progress - 0.24) / 0.18))
    exit_p = _ease_out3(_clamp01((progress - 0.86) / 0.14)) if progress > 0.86 else 0.0
    panel_h = int(h * (0.48 if h > w else 0.50) * (1.0 - exit_p))
    panel_h = max(0, min(h, int(h - (h - panel_h) * split_p)))

    out = frame_bgr.copy()
    if panel_h > 12:
        spot = _lightbox_spotlight_bgr(w, h)[:panel_h, :]
        out[:panel_h, :] = spot
        canvas = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        draw = ImageDraw.Draw(canvas, "RGBA")
        # Crisp hairline shadow border at the split seam
        draw.rectangle((0, panel_h - 2, w, panel_h + 2), fill=(0, 0, 0, 55))

        cx = w * 0.50
        cy_top = panel_h * 0.30
        if italic_line:
            f_it = _fit_lb_font(draw, italic_line, w * 0.82, int(base_dim * 0.082), role="italic", min_px=14)
            bb = draw.textbbox((0, 0), italic_line, font=f_it)
            draw.text((cx - (bb[2] - bb[0]) * 0.5, cy_top), italic_line, font=f_it, fill=(24, 24, 28, 245))
            cy_top += (bb[3] - bb[1]) + 8
        if bold_line:
            f_bd = _fit_lb_font(draw, bold_line, w * 0.84, int(base_dim * 0.115), role="bold", weight=800, min_px=18)
            bb = draw.textbbox((0, 0), bold_line, font=f_bd)
            draw.text((cx - (bb[2] - bb[0]) * 0.5, cy_top), bold_line, font=f_bd, fill=(14, 14, 16, 255))
            cy_top += (bb[3] - bb[1]) + int(base_dim * 0.05)
        if badge and progress > 0.36:
            _draw_sweeping_red_label(
                canvas,
                cx,
                min(panel_h - 28, cy_top + 14),
                badge,
                w * 0.70,
                int(base_dim * 0.062),
                red,
                _clamp01((progress - 0.36) / 0.25),
            )
        out = alpha_composite_bgr_over_rgba(out, canvas)
    return out


LIGHTBOX_FRAME_RENDERERS: dict[str, Any] = {
    "lb_receipt_printer": render_lb_receipt_printer,
    "lb_chrome_stopwatch": render_lb_chrome_stopwatch,
    "lb_behind_head_word_tiles": render_lb_behind_head_word_tiles,
    "lb_selection_drag_box": render_lb_selection_drag_box,
    "lb_cutout_video_word": render_lb_cutout_video_word,
    "lb_circle_wipe_split": render_lb_circle_wipe_split,
}

LIGHTBOX_OVERLAY_RENDERERS: dict[str, Any] = {
    "lb_glass_edge_card": render_lb_glass_edge_card,
}


def dispatch_lightbox_frame(
    effect_id: str,
    frame_bgr: np.ndarray,
    progress: float,
    frame_idx: int,
    event: Any,
    ctx: EffectRenderContext,
) -> np.ndarray:
    fn = LIGHTBOX_FRAME_RENDERERS.get(effect_id)
    if fn is None:
        return frame_bgr
    return fn(frame_bgr, progress, frame_idx, event, ctx)


def dispatch_lightbox_overlay(
    effect_id: str,
    canvas: Image.Image,
    progress: float,
    frame_idx: int,
    event: Any,
    ctx: EffectRenderContext,
) -> None:
    fn = LIGHTBOX_OVERLAY_RENDERERS.get(effect_id)
    if fn is not None:
        fn(canvas, progress, frame_idx, event, ctx)
