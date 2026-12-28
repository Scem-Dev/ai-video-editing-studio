"""Zero-dependency pure-Python anti-aliased SVG vector renderer & 2D-to-3D extrusion engine ($0 local).

Renders palette-tokenized `<svg>` documents (both built-in starter vectors and AI-generated SVGs)
into crisp 2x-supersampled RGBA images using OpenCV anti-aliased curve/polygon rasterization + Pillow,
with optional sticker/neon/glass surface finishes and real-time 2D-vector -> 3D perspective extrusion.
"""

from __future__ import annotations

import hashlib
import math
import re
import xml.etree.ElementTree as ET
from collections import OrderedDict

import cv2
import numpy as np
from PIL import Image

_NAMED_COLORS: dict[str, tuple[int, int, int]] = {
    "white": (255, 255, 255),
    "black": (15, 23, 42),
    "red": (239, 68, 68),
    "crimson": (220, 38, 38),
    "blue": (59, 130, 246),
    "navy": (30, 58, 138),
    "sky": (14, 165, 233),
    "cyan": (6, 182, 212),
    "teal": (20, 184, 166),
    "green": (34, 197, 94),
    "emerald": (16, 185, 129),
    "yellow": (250, 204, 21),
    "gold": (245, 158, 11),
    "amber": (245, 158, 11),
    "orange": (249, 115, 22),
    "coral": (251, 113, 133),
    "pink": (236, 72, 153),
    "purple": (147, 51, 234),
    "violet": (139, 92, 246),
    "indigo": (99, 102, 241),
    "gray": (148, 163, 184),
    "grey": (148, 163, 184),
    "silver": (203, 213, 225),
    "slate": (71, 85, 105),
    "brown": (146, 64, 14),
}

_SVG_RASTER_CACHE: OrderedDict[str, Image.Image] = OrderedDict()
_SVG_CACHE_MAX = 256


def _parse_hex_or_css_color(raw: str | None, default_alpha: float = 1.0) -> tuple[int, int, int, int] | None:
    if raw is None:
        return None
    s = raw.strip().lower()
    if not s or s in ("none", "transparent"):
        return None
    if s.startswith("url("):
        return None
    a = int(round(max(0.0, min(1.0, default_alpha)) * 255.0))
    if s in _NAMED_COLORS:
        r, g, b = _NAMED_COLORS[s]
        return (r, g, b, a)
    if s.startswith("#"):
        hx = s[1:]
        if len(hx) == 3:
            hx = "".join(c * 2 for c in hx)
        if len(hx) == 6:
            try:
                return (int(hx[0:2], 16), int(hx[2:4], 16), int(hx[4:6], 16), a)
            except ValueError:
                return None
        if len(hx) == 8:
            try:
                return (
                    int(hx[0:2], 16),
                    int(hx[2:4], 16),
                    int(hx[4:6], 16),
                    int(round(int(hx[6:8], 16) * max(0.0, min(1.0, default_alpha)))),
                )
            except ValueError:
                return None
    m_rgb = re.match(r"rgba?\(\s*([\d.]+)\s*,\s*([\d.]+)\s*,\s*([\d.]+)(?:\s*,\s*([\d.]+))?\s*\)", s)
    if m_rgb:
        r = int(max(0, min(255, float(m_rgb.group(1)))))
        g = int(max(0, min(255, float(m_rgb.group(2)))))
        b = int(max(0, min(255, float(m_rgb.group(3)))))
        aa = float(m_rgb.group(4)) if m_rgb.group(4) is not None else 1.0
        return (r, g, b, int(round(max(0.0, min(1.0, aa * default_alpha)) * 255.0)))
    return None


def apply_palette_tokens_to_svg(
    svg_text: str,
    *,
    primary_hex: str = "#F59E0B",
    secondary_hex: str = "#0EA5E9",
    accent_hex: str = "#EC4899",
    surface_hex: str = "#F8FAFC",
    ink_hex: str = "#0F172A",
) -> str:
    """Substitute semantic palette tokens into an SVG so one vector matches all 40+ studio palettes at $0."""
    repl = {
        "#PRIMARY#": primary_hex,
        "#SECONDARY#": secondary_hex,
        "#ACCENT#": accent_hex,
        "#SURFACE#": surface_hex,
        "#INK#": ink_hex,
        "var(--primary)": primary_hex,
        "var(--secondary)": secondary_hex,
        "var(--accent)": accent_hex,
        "var(--surface)": surface_hex,
        "var(--ink)": ink_hex,
    }
    out = svg_text
    for k, v in repl.items():
        out = out.replace(k, v).replace(k.lower(), v)
    return out


def _mat_identity() -> np.ndarray:
    return np.eye(3, dtype=np.float64)


def _parse_transform(tf_str: str | None) -> np.ndarray:
    if not tf_str or not tf_str.strip():
        return _mat_identity()
    mat = _mat_identity()
    for m in re.finditer(r"(translate|scale|rotate|matrix)\s*\(([^)]+)\)", tf_str):
        kind = m.group(1)
        nums = [float(x) for x in re.findall(r"[-+]?(?:\d*\.\d+|\d+)(?:[eE][-+]?\d+)?", m.group(2))]
        if kind == "translate" and len(nums) >= 1:
            tx = nums[0]
            ty = nums[1] if len(nums) >= 2 else 0.0
            cur = np.array([[1.0, 0.0, tx], [0.0, 1.0, ty], [0.0, 0.0, 1.0]], dtype=np.float64)
            mat = mat @ cur
        elif kind == "scale" and len(nums) >= 1:
            sx = nums[0]
            sy = nums[1] if len(nums) >= 2 else sx
            cur = np.array([[sx, 0.0, 0.0], [0.0, sy, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
            mat = mat @ cur
        elif kind == "rotate" and len(nums) >= 1:
            rad = math.radians(nums[0])
            c, s = math.cos(rad), math.sin(rad)
            if len(nums) >= 3:
                cx, cy = nums[1], nums[2]
                t1 = np.array([[1.0, 0.0, cx], [0.0, 1.0, cy], [0.0, 0.0, 1.0]])
                r = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
                t2 = np.array([[1.0, 0.0, -cx], [0.0, 1.0, -cy], [0.0, 0.0, 1.0]])
                mat = mat @ (t1 @ r @ t2)
            else:
                mat = mat @ np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
        elif kind == "matrix" and len(nums) >= 6:
            a, b, c, d, e, f = nums[:6]
            mat = mat @ np.array([[a, c, e], [b, d, f], [0.0, 0.0, 1.0]])
    return mat


def _apply_mat(pts: list[tuple[float, float]], mat: np.ndarray) -> np.ndarray:
    if not pts:
        return np.zeros((0, 2), dtype=np.float64)
    arr = np.asarray(pts, dtype=np.float64)
    ones = np.ones((len(arr), 1), dtype=np.float64)
    hom = np.hstack([arr, ones])
    out = (mat @ hom.T).T
    return out[:, :2]


def _sample_cubic(
    p0: tuple[float, float],
    p1: tuple[float, float],
    p2: tuple[float, float],
    p3: tuple[float, float],
    steps: int = 16,
) -> list[tuple[float, float]]:
    pts: list[tuple[float, float]] = []
    for i in range(1, steps + 1):
        t = i / float(steps)
        mt = 1.0 - t
        x = mt**3 * p0[0] + 3 * mt**2 * t * p1[0] + 3 * mt * t**2 * p2[0] + t**3 * p3[0]
        y = mt**3 * p0[1] + 3 * mt**2 * t * p1[1] + 3 * mt * t**2 * p2[1] + t**3 * p3[1]
        pts.append((x, y))
    return pts


def _sample_quad(
    p0: tuple[float, float],
    p1: tuple[float, float],
    p2: tuple[float, float],
    steps: int = 12,
) -> list[tuple[float, float]]:
    pts: list[tuple[float, float]] = []
    for i in range(1, steps + 1):
        t = i / float(steps)
        mt = 1.0 - t
        x = mt**2 * p0[0] + 2 * mt * t * p1[0] + t**2 * p2[0]
        y = mt**2 * p0[1] + 2 * mt * t * p1[1] + t**2 * p2[1]
        pts.append((x, y))
    return pts


def _sample_svg_arc(
    p0: tuple[float, float],
    rx: float,
    ry: float,
    x_rot_deg: float,
    large_arc: int,
    sweep: int,
    p1: tuple[float, float],
    steps: int = 16,
) -> list[tuple[float, float]]:
    """Convert SVG endpoint-parameterized elliptical arc into smooth polyline points."""
    x1, y1 = p0
    x2, y2 = p1
    if abs(rx) < 1e-6 or abs(ry) < 1e-6 or (abs(x1 - x2) < 1e-6 and abs(y1 - y2) < 1e-6):
        return [p1]
    rx, ry = abs(rx), abs(ry)
    phi = math.radians(x_rot_deg % 360.0)
    cos_p, sin_p = math.cos(phi), math.sin(phi)
    dx2 = (x1 - x2) * 0.5
    dy2 = (y1 - y2) * 0.5
    x1p = cos_p * dx2 + sin_p * dy2
    y1p = -sin_p * dx2 + cos_p * dy2

    lam = (x1p**2) / (rx**2) + (y1p**2) / (ry**2)
    if lam > 1.0:
        s = math.sqrt(lam)
        rx *= s
        ry *= s

    num = max(0.0, (rx**2) * (ry**2) - (rx**2) * (y1p**2) - (ry**2) * (x1p**2))
    den = max(1e-12, (rx**2) * (y1p**2) + (ry**2) * (x1p**2))
    coef = math.sqrt(num / den) * (-1.0 if large_arc == sweep else 1.0)
    cxp = coef * (rx * y1p / ry)
    cyp = coef * (-ry * x1p / rx)
    cx = cos_p * cxp - sin_p * cyp + (x1 + x2) * 0.5
    cy = sin_p * cxp + cos_p * cyp + (y1 + y2) * 0.5

    def _ang(ux: float, uy: float, vx: float, vy: float) -> float:
        dot = ux * vx + uy * vy
        mag = max(1e-12, math.hypot(ux, uy) * math.hypot(vx, vy))
        val = max(-1.0, min(1.0, dot / mag))
        a = math.acos(val)
        return -a if (ux * vy - uy * vx) < 0 else a

    t1 = _ang(1.0, 0.0, (x1p - cxp) / rx, (y1p - cyp) / ry)
    dt = _ang((x1p - cxp) / rx, (y1p - cyp) / ry, (-x1p - cxp) / rx, (-y1p - cyp) / ry)
    if sweep == 0 and dt > 0:
        dt -= 2.0 * math.pi
    elif sweep == 1 and dt < 0:
        dt += 2.0 * math.pi

    pts: list[tuple[float, float]] = []
    for i in range(1, steps + 1):
        ang = t1 + dt * (i / float(steps))
        ca, sa = math.cos(ang), math.sin(ang)
        x = cos_p * rx * ca - sin_p * ry * sa + cx
        y = sin_p * rx * ca + cos_p * ry * sa + cy
        pts.append((x, y))
    return pts


def _parse_svg_path_d(d: str) -> list[tuple[list[tuple[float, float]], bool]]:
    """Parse SVG `<path d='...'>` into subpaths `(points, is_closed)` supporting M/L/H/V/C/S/Q/T/A/Z."""
    tokens = re.findall(r"[A-Za-z]|[-+]?(?:\d*\.\d+|\d+)(?:[eE][-+]?\d+)?", d or "")
    subpaths: list[tuple[list[tuple[float, float]], bool]] = []
    cur: list[tuple[float, float]] = []
    cx, cy = 0.0, 0.0
    sx, sy = 0.0, 0.0
    last_ctrl: tuple[float, float] | None = None
    last_cmd = ""
    i = 0
    cmd = ""

    def _next_f() -> float:
        nonlocal i
        v = float(tokens[i])
        i += 1
        return v

    while i < len(tokens):
        tok = tokens[i]
        if tok.isalpha():
            cmd = tok
            i += 1
        elif not cmd:
            break

        if cmd in ("M", "m"):
            if cur:
                subpaths.append((cur, False))
                cur = []
            x, y = _next_f(), _next_f()
            if cmd == "m":
                x += cx
                y += cy
            cx, cy = x, y
            sx, sy = x, y
            cur.append((cx, cy))
            last_ctrl = None
            last_cmd = cmd
            cmd = "L" if cmd == "M" else "l"
        elif cmd in ("L", "l"):
            x, y = _next_f(), _next_f()
            if cmd == "l":
                x += cx
                y += cy
            cx, cy = x, y
            cur.append((cx, cy))
            last_ctrl = None
            last_cmd = cmd
        elif cmd in ("H", "h"):
            x = _next_f()
            cx = cx + x if cmd == "h" else x
            cur.append((cx, cy))
            last_ctrl = None
            last_cmd = cmd
        elif cmd in ("V", "v"):
            y = _next_f()
            cy = cy + y if cmd == "v" else y
            cur.append((cx, cy))
            last_ctrl = None
            last_cmd = cmd
        elif cmd in ("C", "c"):
            x1, y1, x2, y2, x, y = _next_f(), _next_f(), _next_f(), _next_f(), _next_f(), _next_f()
            if cmd == "c":
                x1 += cx
                y1 += cy
                x2 += cx
                y2 += cy
                x += cx
                y += cy
            cur.extend(_sample_cubic((cx, cy), (x1, y1), (x2, y2), (x, y)))
            last_ctrl = (x2, y2)
            cx, cy = x, y
            last_cmd = cmd
        elif cmd in ("S", "s"):
            x2, y2, x, y = _next_f(), _next_f(), _next_f(), _next_f()
            if cmd == "s":
                x2 += cx
                y2 += cy
                x += cx
                y += cy
            if last_cmd in ("C", "c", "S", "s") and last_ctrl is not None:
                x1, y1 = 2 * cx - last_ctrl[0], 2 * cy - last_ctrl[1]
            else:
                x1, y1 = cx, cy
            cur.extend(_sample_cubic((cx, cy), (x1, y1), (x2, y2), (x, y)))
            last_ctrl = (x2, y2)
            cx, cy = x, y
            last_cmd = cmd
        elif cmd in ("Q", "q"):
            x1, y1, x, y = _next_f(), _next_f(), _next_f(), _next_f()
            if cmd == "q":
                x1 += cx
                y1 += cy
                x += cx
                y += cy
            cur.extend(_sample_quad((cx, cy), (x1, y1), (x, y)))
            last_ctrl = (x1, y1)
            cx, cy = x, y
            last_cmd = cmd
        elif cmd in ("T", "t"):
            x, y = _next_f(), _next_f()
            if cmd == "t":
                x += cx
                y += cy
            if last_cmd in ("Q", "q", "T", "t") and last_ctrl is not None:
                x1, y1 = 2 * cx - last_ctrl[0], 2 * cy - last_ctrl[1]
            else:
                x1, y1 = cx, cy
            cur.extend(_sample_quad((cx, cy), (x1, y1), (x, y)))
            last_ctrl = (x1, y1)
            cx, cy = x, y
            last_cmd = cmd
        elif cmd in ("A", "a"):
            rx, ry, rot, la, sw, x, y = (
                _next_f(),
                _next_f(),
                _next_f(),
                int(_next_f()),
                int(_next_f()),
                _next_f(),
                _next_f(),
            )
            if cmd == "a":
                x += cx
                y += cy
            cur.extend(_sample_svg_arc((cx, cy), rx, ry, rot, la, sw, (x, y)))
            cx, cy = x, y
            last_ctrl = None
            last_cmd = cmd
        elif cmd in ("Z", "z"):
            if cur:
                subpaths.append((cur, True))
                cur = []
            cx, cy = sx, sy
            last_ctrl = None
            last_cmd = cmd
            cmd = ""
        else:
            break

    if cur:
        subpaths.append((cur, False))
    return subpaths


def _parse_style_dict(el: ET.Element) -> dict[str, str]:
    style: dict[str, str] = {}
    raw = el.attrib.get("style") or ""
    for part in raw.split(";"):
        if ":" in part:
            k, v = part.split(":", 1)
            style[k.strip().lower()] = v.strip()
    return style


def _attr(el: ET.Element, name: str, inherited: dict[str, str], default: str = "") -> str:
    st = _parse_style_dict(el)
    if name in st:
        return st[name]
    if name in el.attrib:
        return el.attrib[name]
    return inherited.get(name, default)


def _alpha_blend_layer(dst: np.ndarray, mask_u8: np.ndarray, rgba: tuple[int, int, int, int]) -> None:
    """Alpha-composite a solid RGBA color through an anti-aliased uint8 coverage mask onto RGBA float/uint8 buffer."""
    r, g, b, a = rgba
    if a <= 0:
        return
    src_a = (mask_u8.astype(np.float32) / 255.0) * (a / 255.0)
    nz = src_a > 1e-4
    if not bool(np.any(nz)):
        return
    sa = src_a[nz]
    da = dst[nz, 3] / 255.0
    out_a = sa + da * (1.0 - sa)
    safe_oa = np.maximum(out_a, 1e-6)
    dst[nz, 0] = np.clip((r * sa + dst[nz, 0] * da * (1.0 - sa)) / safe_oa, 0, 255)
    dst[nz, 1] = np.clip((g * sa + dst[nz, 1] * da * (1.0 - sa)) / safe_oa, 0, 255)
    dst[nz, 2] = np.clip((b * sa + dst[nz, 2] * da * (1.0 - sa)) / safe_oa, 0, 255)
    dst[nz, 3] = np.clip(out_a * 255.0, 0, 255)


def _rounded_rect_pts(x: float, y: float, w: float, h: float, rx: float, ry: float) -> list[tuple[float, float]]:
    rx = max(0.0, min(rx, w * 0.5))
    ry = max(0.0, min(ry, h * 0.5))
    if rx < 0.5 or ry < 0.5:
        return [(x, y), (x + w, y), (x + w, y + h), (x, y + h)]
    pts: list[tuple[float, float]] = []
    corners = [
        (x + w - rx, y + ry, -math.pi * 0.5, 0.0),
        (x + w - rx, y + h - ry, 0.0, math.pi * 0.5),
        (x + rx, y + h - ry, math.pi * 0.5, math.pi),
        (x + rx, y + ry, math.pi, math.pi * 1.5),
    ]
    for cx, cy, a0, a1 in corners:
        for k in range(7):
            ang = a0 + (a1 - a0) * (k / 6.0)
            pts.append((cx + rx * math.cos(ang), cy + ry * math.sin(ang)))
    return pts


def _ellipse_pts(cx: float, cy: float, rx: float, ry: float, steps: int = 40) -> list[tuple[float, float]]:
    return [
        (cx + rx * math.cos(2.0 * math.pi * k / steps), cy + ry * math.sin(2.0 * math.pi * k / steps))
        for k in range(steps)
    ]


def apply_vector_surface_finish(
    img_rgba: Image.Image,
    finish: str = "matte_vector",
    *,
    accent_hex: str = "#F59E0B",
) -> Image.Image:
    """Apply surface finish (`matte_vector`, `sticker_diecut`, `neon_edge`, `frosted_glass`, `halftone_print`)."""
    fin = (finish or "matte_vector").strip().lower()
    arr = np.asarray(img_rgba.convert("RGBA"), dtype=np.uint8)
    h, w = arr.shape[:2]
    alpha = arr[:, :, 3]
    if int(alpha.max()) < 10:
        return img_rgba

    if fin == "sticker_diecut":
        # Thick crisp die-cut white sticker outline + subtle floating drop shadow
        pad = max(6, int(min(w, h) * 0.05))
        big_a = np.pad(alpha, ((pad, pad), (pad, pad)), mode="constant")
        big_rgb = np.pad(arr[:, :, :3], ((pad, pad), (pad, pad), (0, 0)), mode="constant")
        k_sz = max(5, (pad * 2) | 1)
        kern = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_sz, k_sz))
        border_m = cv2.dilate(big_a, kern, iterations=1)
        border_m = cv2.GaussianBlur(border_m, (3, 3), 0.8)
        sh_m = np.roll(cv2.GaussianBlur(border_m, (9, 9), 2.5), shift=(max(2, pad // 2), max(2, pad // 3)), axis=(0, 1))
        out = np.zeros((h + pad * 2, w + pad * 2, 4), dtype=np.float32)
        _alpha_blend_layer(out, sh_m, (8, 12, 24, 120))
        _alpha_blend_layer(out, border_m, (252, 252, 255, 250))
        fg_img = Image.fromarray(np.dstack([big_rgb, big_a]), mode="RGBA")
        base_img = Image.fromarray(out.astype(np.uint8), mode="RGBA")
        base_img.alpha_composite(fg_img)
        return base_img.resize((w, h), Image.Resampling.LANCZOS)

    if fin == "neon_edge":
        pad = max(8, int(min(w, h) * 0.06))
        big_a = np.pad(alpha, ((pad, pad), (pad, pad)), mode="constant")
        big_rgb = np.pad(arr[:, :, :3], ((pad, pad), (pad, pad), (0, 0)), mode="constant")
        glow = cv2.GaussianBlur(big_a, (0, 0), sigmaX=max(3.5, pad * 0.55))
        col = _parse_hex_or_css_color(accent_hex, 0.85) or (245, 158, 11, 215)
        out = np.zeros((h + pad * 2, w + pad * 2, 4), dtype=np.float32)
        _alpha_blend_layer(out, glow, col)
        base_img = Image.fromarray(out.astype(np.uint8), mode="RGBA")
        base_img.alpha_composite(Image.fromarray(np.dstack([big_rgb, big_a]), mode="RGBA"))
        return base_img.resize((w, h), Image.Resampling.LANCZOS)

    if fin == "frosted_glass":
        # Subtle diagonal specular highlight sheen across top-left of vector
        out = arr.astype(np.float32)
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        diag = (xx / max(1.0, float(w))) * 0.6 + (yy / max(1.0, float(h))) * 0.8
        sheen = np.clip((0.58 - diag) / 0.35, 0.0, 1.0) * (alpha.astype(np.float32) / 255.0) * 65.0
        out[:, :, 0] = np.clip(out[:, :, 0] + sheen, 0, 255)
        out[:, :, 1] = np.clip(out[:, :, 1] + sheen, 0, 255)
        out[:, :, 2] = np.clip(out[:, :, 2] + sheen, 0, 255)
        return Image.fromarray(out.astype(np.uint8), mode="RGBA")

    if fin == "halftone_print":
        # Crisp retro comic ink rim + subtle halftone dot overlay inside filled region
        out = arr.astype(np.float32)
        yy, xx = np.mgrid[0:h, 0:w]
        step = max(5, min(w, h) // 24)
        dots = (((xx % step) - step // 2) ** 2 + ((yy % step) - step // 2) ** 2) <= max(1, (step // 4) ** 2)
        mask_dots = dots & (alpha > 140)
        out[mask_dots, :3] = np.clip(out[mask_dots, :3] * 0.84, 0, 255)
        return Image.fromarray(out.astype(np.uint8), mode="RGBA")

    return img_rgba


def rasterize_svg_to_rgba(
    svg_text: str,
    size_px: int = 160,
    *,
    primary_hex: str = "#F59E0B",
    secondary_hex: str = "#0EA5E9",
    accent_hex: str = "#EC4899",
    surface_hex: str = "#F8FAFC",
    ink_hex: str = "#0F172A",
    finish: str = "matte_vector",
) -> Image.Image:
    """Rasterize any palette-tokenized `<svg>` into a crisp anti-aliased RGBA Pillow Image ($0 local)."""
    sz = max(24, min(1024, int(size_px)))
    colored_svg = apply_palette_tokens_to_svg(
        svg_text,
        primary_hex=primary_hex,
        secondary_hex=secondary_hex,
        accent_hex=accent_hex,
        surface_hex=surface_hex,
        ink_hex=ink_hex,
    )
    cache_key = hashlib.sha1(f"{colored_svg}|{sz}|{finish}|{accent_hex}".encode()).hexdigest()[:24]
    cached = _SVG_RASTER_CACHE.get(cache_key)
    if cached is not None:
        _SVG_RASTER_CACHE.move_to_end(cache_key)
        return cached

    try:
        root = ET.fromstring(colored_svg.strip())
    except ET.ParseError:
        return Image.new("RGBA", (sz, sz), (0, 0, 0, 0))

    # Resolve viewBox -> supersampled 2x canvas
    vb_raw = root.attrib.get("viewBox") or root.attrib.get("viewbox") or "0 0 256 256"
    vb_nums = [float(x) for x in re.findall(r"[-+]?(?:\d*\.\d+|\d+)", vb_raw)]
    if len(vb_nums) >= 4 and vb_nums[2] > 0 and vb_nums[3] > 0:
        vx, vy, vw, vh = vb_nums[:4]
    else:
        vx, vy, vw, vh = 0.0, 0.0, 256.0, 256.0

    ss = 2
    cw = sz * ss
    ch = sz * ss
    pad_frac = 0.06
    scale = min((cw * (1.0 - 2 * pad_frac)) / max(1.0, vw), (ch * (1.0 - 2 * pad_frac)) / max(1.0, vh))
    ox = (cw - vw * scale) * 0.5 - vx * scale
    oy = (ch - vh * scale) * 0.5 - vy * scale
    base_mat = np.array([[scale, 0.0, ox], [0.0, scale, oy], [0.0, 0.0, 1.0]], dtype=np.float64)

    buf = np.zeros((ch, cw, 4), dtype=np.float32)

    def _draw_shapes(
        subpaths: list[tuple[list[tuple[float, float]], bool]],
        mat: np.ndarray,
        el: ET.Element,
        inherited: dict[str, str],
    ) -> None:
        op_all = float(_attr(el, "opacity", inherited, "1") or 1.0)
        fill_op = float(_attr(el, "fill-opacity", inherited, "1") or 1.0) * op_all
        stroke_op = float(_attr(el, "stroke-opacity", inherited, "1") or 1.0) * op_all
        fill_col = _parse_hex_or_css_color(_attr(el, "fill", inherited, "#0F172A"), fill_op)
        stroke_col = _parse_hex_or_css_color(_attr(el, "stroke", inherited, "none"), stroke_op)
        sw_raw = _attr(el, "stroke-width", inherited, "0") or "0"
        try:
            sw_svg = float(re.sub(r"[^0-9.]", "", sw_raw) or 0.0)
        except ValueError:
            sw_svg = 0.0
        # Estimate matrix scale for stroke thickness
        m_scale = math.sqrt(max(1e-6, abs(mat[0, 0] * mat[1, 1] - mat[0, 1] * mat[1, 0])))
        sw_px = max(1, int(round(sw_svg * m_scale))) if sw_svg > 0 else 0

        if fill_col is not None:
            fill_polys: list[np.ndarray] = []
            for pts, _closed in subpaths:
                if len(pts) >= 3:
                    tpts = np.round(_apply_mat(pts, mat)).astype(np.int32)
                    fill_polys.append(tpts)
            if fill_polys:
                mask = np.zeros((ch, cw), dtype=np.uint8)
                cv2.fillPoly(mask, fill_polys, 255, lineType=cv2.LINE_AA)
                _alpha_blend_layer(buf, mask, fill_col)

        if stroke_col is not None and sw_px > 0:
            mask_s = np.zeros((ch, cw), dtype=np.uint8)
            for pts, is_closed in subpaths:
                if len(pts) >= 2:
                    tpts = np.round(_apply_mat(pts, mat)).astype(np.int32)
                    cv2.polylines(mask_s, [tpts], isClosed=is_closed, color=255, thickness=sw_px, lineType=cv2.LINE_AA)
            _alpha_blend_layer(buf, mask_s, stroke_col)

    def _walk(node: ET.Element, cur_mat: np.ndarray, inherited: dict[str, str]) -> None:
        tag = node.tag.split("}")[-1].lower()
        tf = _parse_transform(node.attrib.get("transform"))
        mat = cur_mat @ tf
        next_inh = dict(inherited)
        st = _parse_style_dict(node)
        for k in ("fill", "stroke", "stroke-width", "opacity", "fill-opacity", "stroke-opacity"):
            if k in st:
                next_inh[k] = st[k]
            elif k in node.attrib:
                next_inh[k] = node.attrib[k]

        if tag in ("svg", "g"):
            for child in node:
                _walk(child, mat, next_inh)
            return
        if tag == "path":
            subs = _parse_svg_path_d(node.attrib.get("d") or "")
            if subs:
                _draw_shapes(subs, mat, node, next_inh)
        elif tag == "circle":
            cx = float(node.attrib.get("cx") or 0)
            cy = float(node.attrib.get("cy") or 0)
            r = float(node.attrib.get("r") or 0)
            if r > 0:
                _draw_shapes([(_ellipse_pts(cx, cy, r, r), True)], mat, node, next_inh)
        elif tag == "ellipse":
            cx = float(node.attrib.get("cx") or 0)
            cy = float(node.attrib.get("cy") or 0)
            rx = float(node.attrib.get("rx") or 0)
            ry = float(node.attrib.get("ry") or 0)
            if rx > 0 and ry > 0:
                _draw_shapes([(_ellipse_pts(cx, cy, rx, ry), True)], mat, node, next_inh)
        elif tag == "rect":
            x = float(node.attrib.get("x") or 0)
            y = float(node.attrib.get("y") or 0)
            rw = float(node.attrib.get("width") or 0)
            rh = float(node.attrib.get("height") or 0)
            rx = float(node.attrib.get("rx") or node.attrib.get("ry") or 0)
            ry = float(node.attrib.get("ry") or rx)
            if rw > 0 and rh > 0:
                _draw_shapes([(_rounded_rect_pts(x, y, rw, rh, rx, ry), True)], mat, node, next_inh)
        elif tag in ("polygon", "polyline"):
            nums = [float(x) for x in re.findall(r"[-+]?(?:\d*\.\d+|\d+)", node.attrib.get("points") or "")]
            pts = [(nums[k], nums[k + 1]) for k in range(0, len(nums) - 1, 2)]
            if len(pts) >= 2:
                _draw_shapes([(pts, tag == "polygon")], mat, node, next_inh)
        elif tag == "line":
            x1 = float(node.attrib.get("x1") or 0)
            y1 = float(node.attrib.get("y1") or 0)
            x2 = float(node.attrib.get("x2") or 0)
            y2 = float(node.attrib.get("y2") or 0)
            _draw_shapes([([(x1, y1), (x2, y2)], False)], mat, node, next_inh)

    _walk(root, base_mat, {"fill": "#0F172A", "stroke": "none", "stroke-width": "0", "opacity": "1"})

    hi_img = Image.fromarray(np.clip(buf, 0, 255).astype(np.uint8), mode="RGBA")
    out_img = hi_img.resize((sz, sz), Image.Resampling.LANCZOS)
    if finish and finish != "matte_vector":
        out_img = apply_vector_surface_finish(out_img, finish=finish, accent_hex=accent_hex)

    _SVG_RASTER_CACHE[cache_key] = out_img
    while len(_SVG_RASTER_CACHE) > _SVG_CACHE_MAX:
        _SVG_RASTER_CACHE.popitem(last=False)
    return out_img


def render_extruded_3d_vector(
    icon_rgba: Image.Image,
    *,
    rot_y_rad: float = 0.0,
    rot_x_rad: float = 0.14,
    depth_layers: int = 12,
    depth_px: float = 18.0,
    side_tint_rgb: tuple[int, int, int] | None = None,
) -> Image.Image:
    """Turn ANY 2D RGBA vector icon (balloon, bulb, cloud, telephone, scooter) into a rotating shaded 3D object!"""
    src = np.asarray(icon_rgba.convert("RGBA"), dtype=np.uint8)
    h, w = src.shape[:2]
    pad = int(max(24, min(w, h) * 0.24))
    cw, ch = w + pad * 2, h + pad * 2

    # Clamp yaw to [-62deg, +62deg] oscillating smoothly so the front graphic stays vividly legible in 3D
    yaw = math.sin(rot_y_rad) * 0.68
    pitch = float(rot_x_rad)

    cx, cy = w * 0.5, h * 0.5
    f = float(max(w, h)) * 2.1

    cyaw, syaw = math.cos(yaw), math.sin(yaw)
    cpit, spit = math.cos(pitch), math.sin(pitch)

    # 3D rotation matrix Ry(yaw) @ Rx(pitch)
    r_y = np.array([[cyaw, 0.0, syaw], [0.0, 1.0, 0.0], [-syaw, 0.0, cyaw]], dtype=np.float64)
    r_x = np.array([[1.0, 0.0, 0.0], [0.0, cpit, -spit], [0.0, spit, cpit]], dtype=np.float64)
    rot_m = r_y @ r_x

    src_corners = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], dtype=np.float32)

    def _project_slice(z_offset: float) -> np.ndarray:
        dst_pts = []
        for x0, y0 in [(0, 0), (w - 1, 0), (w - 1, h - 1), (0, h - 1)]:
            v = np.array([x0 - cx, y0 - cy, z_offset], dtype=np.float64)
            vr = rot_m @ v
            denom = max(40.0, f + vr[2])
            px = (vr[0] * f / denom) + cw * 0.5
            py = (vr[1] * f / denom) + ch * 0.5
            dst_pts.append([px, py])
        return np.array(dst_pts, dtype=np.float32)

    canvas = Image.new("RGBA", (cw, ch), (0, 0, 0, 0))
    n_layers = max(4, min(20, int(depth_layers)))

    # Soft ground/ambient shadow behind the extruded 3D sculpture
    back_mat = cv2.getPerspectiveTransform(src_corners, _project_slice(depth_px * 0.9))
    sh_warped = cv2.warpPerspective(src[:, :, 3], back_mat, (cw, ch), flags=cv2.INTER_LINEAR)
    sh_blur = cv2.GaussianBlur(sh_warped, (15, 15), 4.5)
    sh_rgba = np.zeros((ch, cw, 4), dtype=np.uint8)
    sh_rgba[:, :, :3] = (8, 12, 24)
    sh_rgba[:, :, 3] = np.clip(sh_blur.astype(np.float32) * 0.36, 0, 110).astype(np.uint8)
    canvas.alpha_composite(Image.fromarray(sh_rgba, mode="RGBA"), dest=(0, max(3, int(depth_px * 0.35))))

    # Render depth extrusion slices from back -> front with smooth ambient-occlusion shading
    for k in range(n_layers, 0, -1):
        frac = k / float(n_layers)
        z_val = frac * depth_px
        shade = 0.44 + 0.34 * (1.0 - frac)
        slice_arr = src.copy()
        if side_tint_rgb is not None:
            sr_c, sg_c, sb_c = side_tint_rgb
            slice_arr[:, :, 0] = np.clip(src[:, :, 0] * 0.55 * shade + sr_c * 0.45 * shade, 0, 255).astype(np.uint8)
            slice_arr[:, :, 1] = np.clip(src[:, :, 1] * 0.55 * shade + sg_c * 0.45 * shade, 0, 255).astype(np.uint8)
            slice_arr[:, :, 2] = np.clip(src[:, :, 2] * 0.55 * shade + sb_c * 0.45 * shade, 0, 255).astype(np.uint8)
        else:
            slice_arr[:, :, :3] = np.clip(src[:, :, :3].astype(np.float32) * shade, 0, 255).astype(np.uint8)
        H_mat = cv2.getPerspectiveTransform(src_corners, _project_slice(z_val))
        warped = cv2.warpPerspective(slice_arr, H_mat, (cw, ch), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
        canvas.alpha_composite(Image.fromarray(warped, mode="RGBA"))

    # Crisp lit front face with gentle dynamic directional specular highlight
    front_arr = src.astype(np.float32)
    spec = max(0.0, math.cos(yaw - 0.35)) * 18.0
    front_arr[:, :, :3] = np.clip(front_arr[:, :, :3] + spec, 0, 255)
    H_front = cv2.getPerspectiveTransform(src_corners, _project_slice(0.0))
    w_front = cv2.warpPerspective(
        front_arr.astype(np.uint8), H_front, (cw, ch), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT
    )
    canvas.alpha_composite(Image.fromarray(w_front, mode="RGBA"))
    return canvas


def render_procedural_3d_shape(
    shape: str,
    size_px: int,
    *,
    rot_y: float = 0.0,
    rot_x: float = 0.35,
    primary_rgb: tuple[int, int, int] = (245, 158, 11),
    secondary_rgb: tuple[int, int, int] = (14, 165, 233),
    wireframe_only: bool = False,
) -> Image.Image:
    """Render a solid shaded 3D primitive (`diamond`, `pyramid`, `icosahedron`, `cube`, `prism`, `coin`)."""
    sz = max(48, int(size_px))
    buf = np.zeros((sz, sz, 4), dtype=np.float32)
    sh = (shape or "diamond").strip().lower()

    verts: list[tuple[float, float, float]] = []
    faces: list[tuple[int, ...]] = []

    if sh == "pyramid":
        verts = [(0, -1.15, 0), (-1, 0.85, -1), (1, 0.85, -1), (1, 0.85, 1), (-1, 0.85, 1)]
        faces = [(0, 1, 2), (0, 2, 3), (0, 3, 4), (0, 4, 1), (1, 4, 3, 2)]
    elif sh == "diamond":
        verts = [(0, -1.25, 0), (1, 0, 0), (0, 0, 1), (-1, 0, 0), (0, 0, -1), (0, 1.25, 0)]
        faces = [
            (0, 1, 2),
            (0, 2, 3),
            (0, 3, 4),
            (0, 4, 1),
            (5, 2, 1),
            (5, 3, 2),
            (5, 4, 3),
            (5, 1, 4),
        ]
    elif sh == "icosahedron":
        phi = (1.0 + math.sqrt(5.0)) * 0.5
        raw = [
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
        norm = math.sqrt(1.0 + phi * phi)
        verts = [(x / norm * 1.15, y / norm * 1.15, z / norm * 1.15) for x, y, z in raw]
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
    elif sh in ("prism", "hexagon", "coin"):
        n_sides = 14 if sh == "coin" else 6
        h_half = 0.22 if sh == "coin" else 0.92
        rad = 1.12 if sh == "coin" else 0.95
        for k in range(n_sides):
            ang = 2.0 * math.pi * k / n_sides
            verts.append((rad * math.cos(ang), -h_half, rad * math.sin(ang)))
        for k in range(n_sides):
            ang = 2.0 * math.pi * k / n_sides
            verts.append((rad * math.cos(ang), h_half, rad * math.sin(ang)))
        faces.append(tuple(range(n_sides)))
        faces.append(tuple(reversed(range(n_sides, 2 * n_sides))))
        for k in range(n_sides):
            kn = (k + 1) % n_sides
            faces.append((k, kn, n_sides + kn, n_sides + k))
    else:
        # Solid shaded cube
        verts = [
            (-0.88, -0.88, -0.88),
            (0.88, -0.88, -0.88),
            (0.88, 0.88, -0.88),
            (-0.88, 0.88, -0.88),
            (-0.88, -0.88, 0.88),
            (0.88, -0.88, 0.88),
            (0.88, 0.88, 0.88),
            (-0.88, 0.88, 0.88),
        ]
        faces = [
            (0, 1, 2, 3),
            (4, 7, 6, 5),
            (0, 4, 5, 1),
            (2, 6, 7, 3),
            (1, 5, 6, 2),
            (0, 3, 7, 4),
        ]

    cy, sy = math.cos(rot_y), math.sin(rot_y)
    cx, sx = math.cos(rot_x), math.sin(rot_x)
    rot_verts: list[np.ndarray] = []
    proj_pts: list[tuple[float, float]] = []
    scale = sz * 0.32
    for vx, vy, vz in verts:
        x1 = vx * cy + vz * sy
        z1 = -vx * sy + vz * cy
        y2 = vy * cx - z1 * sx
        z2 = vy * sx + z1 * cx
        rot_verts.append(np.array([x1, y2, z2], dtype=np.float64))
        persp = 4.2 / max(1.6, 4.2 + z2)
        proj_pts.append((sz * 0.5 + x1 * scale * persp, sz * 0.5 + y2 * scale * persp))

    light_dir = np.array([-0.42, -0.68, -0.60], dtype=np.float64)
    light_dir /= np.linalg.norm(light_dir)

    # Painter's algorithm sort (farthest z first)
    draw_list: list[tuple[float, tuple[int, ...]]] = []
    for f_idx in faces:
        avg_z = sum(float(rot_verts[idx][2]) for idx in f_idx) / float(len(f_idx))
        draw_list.append((avg_z, f_idx))
    draw_list.sort(key=lambda item: item[0], reverse=True)

    for _z, f_idx in draw_list:
        poly = np.round(np.array([proj_pts[i] for i in f_idx], dtype=np.float64)).astype(np.int32)
        v0, v1, v2 = rot_verts[f_idx[0]], rot_verts[f_idx[1]], rot_verts[f_idx[2]]
        nrm = np.cross(v1 - v0, v2 - v0)
        nlen = float(np.linalg.norm(nrm))
        if nlen > 1e-6:
            nrm /= nlen
        diff = abs(float(np.dot(nrm, light_dir)))
        shade = 0.42 + 0.58 * diff
        blend_t = 0.5 + 0.5 * float(nrm[1])
        r = int(np.clip((primary_rgb[0] * (1.0 - blend_t) + secondary_rgb[0] * blend_t) * shade, 0, 255))
        g = int(np.clip((primary_rgb[1] * (1.0 - blend_t) + secondary_rgb[1] * blend_t) * shade, 0, 255))
        b = int(np.clip((primary_rgb[2] * (1.0 - blend_t) + secondary_rgb[2] * blend_t) * shade, 0, 255))

        if not wireframe_only:
            mask_f = np.zeros((sz, sz), dtype=np.uint8)
            cv2.fillPoly(mask_f, [poly], 255, lineType=cv2.LINE_AA)
            _alpha_blend_layer(buf, mask_f, (r, g, b, 232))

        mask_e = np.zeros((sz, sz), dtype=np.uint8)
        cv2.polylines(mask_e, [poly], isClosed=True, color=255, thickness=max(2, sz // 52), lineType=cv2.LINE_AA)
        edge_col = (255, 255, 255, 190) if not wireframe_only else (primary_rgb[0], primary_rgb[1], primary_rgb[2], 245)
        _alpha_blend_layer(buf, mask_e, edge_col)

    return Image.fromarray(np.clip(buf, 0, 255).astype(np.uint8), mode="RGBA")
