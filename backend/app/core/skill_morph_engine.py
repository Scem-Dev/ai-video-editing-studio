"""6-Axis Skill Morph Engine — transforms existing skills into 1,000+ structurally distinct looks ($0 local).

Axes morphed per video / graphic event (far beyond color swaps):
  1. `frame_style`    : 10 container/card shapes (cloud_bubble, notched_ticket, taped_polaroid, comic_burst,
                        hud_chamfer, torn_paper, ribbon_banner, sketch_boil, rounded_glass, pill_clean)
  2. `line_style`     : 7 line & divider structures (icon_chain repeating tiny vectors!, wave_sine, sketch_boil,
                        dashed_blueprint, dotted_soft, neon_glow, solid_sleek)
  3. `vector_id`      : Reusable palette-colored SVG from `storage/vector_vault/` (48 starter + AI vectors)
  4. `vector_motion`  : 10 animated physics curves (float_bob, ring_wiggle, glow_pulse, rubber_pop,
                        pendulum_swing, orbit_drift, stamp_slam, slide_peek, bounce_drop, tilt_3d)
  5. `shape_3d`       : 3D extrusion of ANY 2D vector (`extruded_vector`) or shaded 3D primitives
                        (diamond, icosahedron, pyramid, cube, coin, prism)
  6. `surface_finish` : 5 tactile finishes (matte_vector, sticker_diecut, neon_edge, frosted_glass, halftone_print)
"""

from __future__ import annotations

import math
from typing import Any

from PIL import Image, ImageDraw

from app.core.svg_vector_renderer import render_extruded_3d_vector
from app.services.vector_vault import match_vector_for_context, render_vault_vector_rgba

FRAME_STYLES: tuple[str, ...] = (
    "rounded_glass",
    "cloud_bubble",
    "notched_ticket",
    "taped_polaroid",
    "comic_burst",
    "hud_chamfer",
    "torn_paper",
    "ribbon_banner",
    "sketch_boil",
    "pill_clean",
)

LINE_STYLES: tuple[str, ...] = (
    "icon_chain",
    "wave_sine",
    "sketch_boil",
    "dashed_blueprint",
    "dotted_soft",
    "neon_glow",
    "solid_sleek",
)

VECTOR_MOTIONS: tuple[str, ...] = (
    "float_bob",
    "ring_wiggle",
    "glow_pulse",
    "rubber_pop",
    "pendulum_swing",
    "orbit_drift",
    "stamp_slam",
    "slide_peek",
    "bounce_drop",
    "tilt_3d",
)

SURFACE_FINISHES: tuple[str, ...] = (
    "sticker_diecut",
    "matte_vector",
    "frosted_glass",
    "neon_edge",
    "halftone_print",
)

SHAPES_3D: tuple[str, ...] = (
    "extruded_vector",
    "diamond",
    "icosahedron",
    "pyramid",
    "coin",
    "prism",
    "cube",
)

# Genre-aware morph palettes so family vlogs feel warm/playful (clouds, polaroids, stickers, balloons)
# while tech/business feels crisp/editorial (HUD chamfers, tickets, icon chains, 3D extruded icons)
_GENRE_FRAME_PREFS: dict[str, tuple[str, ...]] = {
    "personal_family_vlog": (
        "cloud_bubble",
        "taped_polaroid",
        "torn_paper",
        "ribbon_banner",
        "sketch_boil",
        "pill_clean",
    ),
    "product_showroom_demo": (
        "hud_chamfer",
        "notched_ticket",
        "rounded_glass",
        "comic_burst",
        "ribbon_banner",
        "pill_clean",
    ),
    "business_tech_explainer": (
        "notched_ticket",
        "hud_chamfer",
        "sketch_boil",
        "cloud_bubble",
        "rounded_glass",
        "torn_paper",
    ),
    "hype_motivational": ("comic_burst", "hud_chamfer", "ribbon_banner", "sketch_boil", "notched_ticket"),
}

_GENRE_LINE_PREFS: dict[str, tuple[str, ...]] = {
    "personal_family_vlog": ("icon_chain", "wave_sine", "dotted_soft", "sketch_boil"),
    "product_showroom_demo": ("neon_glow", "dashed_blueprint", "icon_chain", "solid_sleek"),
    "business_tech_explainer": ("icon_chain", "dashed_blueprint", "sketch_boil", "wave_sine"),
    "hype_motivational": ("neon_glow", "icon_chain", "sketch_boil", "wave_sine"),
}

_GENRE_FINISH_PREFS: dict[str, tuple[str, ...]] = {
    "personal_family_vlog": ("sticker_diecut", "matte_vector", "halftone_print"),
    "product_showroom_demo": ("frosted_glass", "neon_edge", "sticker_diecut"),
    "business_tech_explainer": ("sticker_diecut", "frosted_glass", "matte_vector", "halftone_print"),
    "hype_motivational": ("neon_edge", "sticker_diecut", "halftone_print"),
}


def compute_vector_motion_transform(
    motion: str,
    progress: float,
    frame_idx: int,
    base_size: int,
) -> tuple[float, float, float, float, float]:
    """Compute animated `(dx_px, dy_px, scale, rot_deg, alpha_mult)` for 10 distinct motion physics curves."""
    p = max(0.0, min(1.0, float(progress)))
    m = (motion or "float_bob").strip().lower()
    # Smooth entrance/exit envelope
    enter = min(1.0, p / 0.16)
    leave = min(1.0, (1.0 - p) / 0.12)
    alpha_m = max(0.0, min(1.0, enter * leave))

    # Elastic spring pop helper
    def _spring(t: float) -> float:
        if t <= 0.0:
            return 0.0
        if t >= 1.0:
            return 1.0
        return 1.0 - math.exp(-6.5 * t) * math.cos(t * 14.0)

    dx, dy, sc, rot = 0.0, 0.0, 1.0, 0.0
    if m == "float_bob":
        sc = 0.25 + 0.75 * _spring(min(1.0, p / 0.24))
        dy = -math.sin(p * 2.0 * math.pi * 1.45) * (base_size * 0.14)
        dx = math.cos(p * 2.0 * math.pi * 0.75) * (base_size * 0.06)
        rot = math.sin(p * 2.0 * math.pi * 1.15) * 9.5
    elif m == "ring_wiggle":
        sc = 0.30 + 0.70 * _spring(min(1.0, p / 0.20))
        # Dramatic ringing telephone / notification bell vibration burst!
        burst = max(0.0, math.sin(p * 2.0 * math.pi * 2.4))
        rot = math.sin(p * 2.0 * math.pi * 12.0) * 21.0 * burst
        dx = math.cos(p * 2.0 * math.pi * 12.0) * (base_size * 0.05) * burst
    elif m == "glow_pulse":
        sc = (0.35 + 0.65 * _spring(min(1.0, p / 0.22))) * (1.0 + 0.12 * math.sin(p * 2.0 * math.pi * 2.4))
        dy = -math.sin(p * math.pi) * (base_size * 0.08)
        rot = math.sin(p * 2.0 * math.pi) * 4.5
    elif m == "rubber_pop":
        sc = 0.15 + 0.85 * _spring(min(1.0, p / 0.30))
        rot = (1.0 - min(1.0, p / 0.26)) * -22.0 + math.sin(p * 2.0 * math.pi * 1.5) * 5.0
    elif m == "pendulum_swing":
        sc = 0.40 + 0.60 * _spring(min(1.0, p / 0.22))
        rot = math.sin(p * 2.0 * math.pi * 1.65) * 20.0
        dx = math.sin(p * 2.0 * math.pi * 1.65) * (base_size * 0.08)
    elif m == "orbit_drift":
        sc = 0.40 + 0.60 * _spring(min(1.0, p / 0.22))
        ang = p * 2.0 * math.pi * 1.4
        dx = math.cos(ang) * (base_size * 0.13)
        dy = math.sin(ang) * (base_size * 0.09)
        rot = math.sin(ang) * 14.0
    elif m == "stamp_slam":
        t_in = min(1.0, p / 0.18)
        sc = 1.68 - 0.68 * (t_in**0.42) if t_in < 1.0 else (1.0 + 0.04 * math.sin(p * 18.0))
        rot = -9.0 + (1.0 - t_in) * 18.0
    elif m == "slide_peek":
        t_in = min(1.0, p / 0.24)
        ease = 1.0 - (1.0 - t_in) ** 3
        dx = (1.0 - ease) * (base_size * 0.68)
        dy = math.sin(p * 2.0 * math.pi * 1.3) * (base_size * 0.06)
        sc = 0.65 + 0.35 * ease
        rot = (1.0 - ease) * 14.0
    elif m == "bounce_drop":
        t_in = min(1.0, p / 0.30)
        dy = -abs(math.cos(t_in * math.pi * 2.5)) * (1.0 - t_in) * (base_size * 0.68)
        sc = 0.65 + 0.35 * min(1.0, p / 0.16)
        rot = math.sin(t_in * math.pi * 3.0) * (1.0 - t_in) * 12.0
    elif m == "tilt_3d":
        sc = 0.45 + 0.55 * _spring(min(1.0, p / 0.22))
        dy = -math.sin(p * 2.0 * math.pi * 1.25) * (base_size * 0.09)
    else:
        sc = 0.45 + 0.55 * _spring(min(1.0, p / 0.22))
        dy = -math.sin(p * 2.0 * math.pi) * (base_size * 0.10)

    # Tiny hand-animated boil jitter every 4 frames on sketch-like motion
    if m in ("rubber_pop", "stamp_slam") and (frame_idx // 4) % 2 == 1:
        rot += 0.6

    return dx, dy, max(0.15, sc), rot, alpha_m


def draw_morphed_frame(
    canvas: Image.Image,
    box: tuple[int, int, int, int],
    *,
    frame_style: str = "rounded_glass",
    fill_rgba: tuple[int, int, int, int] = (15, 23, 42, 224),
    border_rgba: tuple[int, int, int, int] = (245, 158, 11, 230),
    accent_rgba: tuple[int, int, int, int] = (14, 165, 233, 210),
    frame_idx: int = 0,
) -> None:
    """Draw a structurally morphed container/card shape instead of a plain rectangle."""
    x0, y0, x1, y1 = int(box[0]), int(box[1]), int(box[2]), int(box[3])
    bw = max(24, x1 - x0)
    bh = max(24, y1 - y0)
    style = (frame_style or "rounded_glass").strip().lower()
    draw = ImageDraw.Draw(canvas, "RGBA")

    # Soft floating shadow under every container
    sh = (8, 12, 24, min(115, int(fill_rgba[3] * 0.48)))

    if style == "cloud_bubble":
        # Fluffy speech/thought cloud silhouette using overlapping scalloped lobes
        lobe_r = max(16, int(min(bw, bh) * 0.24))
        draw.rounded_rectangle((x0 + 4, y0 + 6, x1 + 4, y1 + 6), radius=lobe_r, fill=sh)
        # Perimeter cloud bumps
        n_top = max(3, bw // max(24, int(lobe_r * 1.4)))
        bumps: list[tuple[int, int, int]] = []
        for i in range(n_top + 1):
            bx = x0 + int((i / float(n_top)) * bw)
            rr = int(lobe_r * (0.95 + 0.18 * math.sin(i * 1.7)))
            bumps.append((bx, y0 + int(lobe_r * 0.3), rr))
            bumps.append((bx, y1 - int(lobe_r * 0.3), rr))
        bumps.append((x0 + int(lobe_r * 0.25), (y0 + y1) // 2, int(lobe_r * 1.05)))
        bumps.append((x1 - int(lobe_r * 0.25), (y0 + y1) // 2, int(lobe_r * 1.05)))
        # Border outer pass then inner fill pass
        for bx, by, rr in bumps:
            draw.ellipse((bx - rr - 3, by - rr - 3, bx + rr + 3, by + rr + 3), fill=border_rgba)
        draw.rounded_rectangle((x0 - 2, y0 - 2, x1 + 2, y1 + 2), radius=lobe_r, fill=border_rgba)
        for bx, by, rr in bumps:
            draw.ellipse((bx - rr, by - rr, bx + rr, by + rr), fill=fill_rgba)
        draw.rounded_rectangle((x0, y0, x1, y1), radius=lobe_r, fill=fill_rgba)
        return

    if style == "notched_ticket":
        # Vintage cinema/boarding ticket with semicircular side punches & perforated dashed rail
        r_cut = max(10, int(min(bw, bh) * 0.12))
        mid_y = (y0 + y1) // 2
        draw.rounded_rectangle((x0 + 4, y0 + 5, x1 + 4, y1 + 5), radius=12, fill=sh)
        draw.rounded_rectangle((x0, y0, x1, y1), radius=12, fill=fill_rgba, outline=border_rgba, width=3)
        # Inner double border frame
        draw.rounded_rectangle(
            (x0 + 8, y0 + 8, x1 - 8, y1 - 8),
            radius=8,
            outline=(accent_rgba[0], accent_rgba[1], accent_rgba[2], 145),
            width=2,
        )
        # Semicircular ticket notches on left & right edges
        draw.pieslice(
            (x0 - r_cut, mid_y - r_cut, x0 + r_cut, mid_y + r_cut),
            270,
            90,
            fill=(0, 0, 0, 0),
            outline=border_rgba,
            width=3,
        )
        draw.pieslice(
            (x1 - r_cut, mid_y - r_cut, x1 + r_cut, mid_y + r_cut),
            90,
            270,
            fill=(0, 0, 0, 0),
            outline=border_rgba,
            width=3,
        )
        return

    if style == "taped_polaroid":
        # Editorial polaroid frame with crisp border & diagonal translucent masking tape strips at top corners
        draw.rectangle((x0 + 6, y0 + 8, x1 + 6, y1 + 8), fill=sh)
        draw.rectangle((x0, y0, x1, y1), fill=fill_rgba, outline=border_rgba, width=4)
        tape_col = (accent_rgba[0], accent_rgba[1], accent_rgba[2], 185)
        tw = max(28, int(bw * 0.14))
        th = max(10, int(bh * 0.08))
        draw.polygon(
            [(x0 - 8, y0 + th), (x0 + tw, y0 - 8), (x0 + tw + 10, y0 + 6), (x0 + 2, y0 + th + 12)],
            fill=tape_col,
        )
        draw.polygon(
            [(x1 - tw - 10, y0 - 6), (x1 + 8, y0 + th), (x1 - 2, y0 + th + 12), (x1 - tw - 18, y0 + 6)],
            fill=tape_col,
        )
        return

    if style == "hud_chamfer":
        # Futuristic angled cut-corner HUD panel with glowing corner brackets
        cut = max(16, int(min(bw, bh) * 0.14))
        pts = [
            (x0 + cut, y0),
            (x1 - cut, y0),
            (x1, y0 + cut),
            (x1, y1 - cut),
            (x1 - cut, y1),
            (x0 + cut, y1),
            (x0, y1 - cut),
            (x0, y0 + cut),
        ]
        sh_pts = [(px + 4, py + 5) for px, py in pts]
        draw.polygon(sh_pts, fill=sh)
        draw.polygon(pts, fill=fill_rgba, outline=border_rgba)
        draw.line(pts + [pts[0]], fill=border_rgba, width=3)
        # Bright L-bracket accents
        b_len = max(14, int(cut * 1.15))
        draw.line([(x0 + cut, y0 - 3), (x0 + cut + b_len, y0 - 3)], fill=accent_rgba, width=4)
        draw.line([(x1 - cut - b_len, y1 + 3), (x1 - cut, y1 + 3)], fill=accent_rgba, width=4)
        return

    if style == "comic_burst":
        # Bold pop-art offset block shadow + playful notched burst corners
        off = max(7, int(min(bw, bh) * 0.035))
        draw.rounded_rectangle((x0 + off, y0 + off, x1 + off, y1 + off), radius=14, fill=accent_rgba)
        draw.rounded_rectangle((x0, y0, x1, y1), radius=14, fill=fill_rgba, outline=border_rgba, width=4)
        # Little starburst sparks at top-left & bottom-right corners
        for sx, sy in [(x0 + 6, y0 + 6), (x1 - 6, y1 - 6)]:
            draw.line([(sx - 10, sy), (sx + 10, sy)], fill=accent_rgba, width=3)
            draw.line([(sx, sy - 10), (sx, sy + 10)], fill=accent_rgba, width=3)
        return

    if style == "torn_paper":
        # Organic zigzag torn-paper edge at top & bottom
        step = max(12, bw // 18)
        top_pts = [(x, y0 + ((i % 2) * 6 - 3)) for i, x in enumerate(range(x0, x1 + 1, step))]
        if top_pts[-1][0] < x1:
            top_pts.append((x1, y0))
        bot_pts = [(x, y1 + (((i + 1) % 2) * 6 - 3)) for i, x in enumerate(range(x1, x0 - 1, -step))]
        if bot_pts[-1][0] > x0:
            bot_pts.append((x0, y1))
        poly = top_pts + bot_pts
        draw.polygon([(px + 4, py + 6) for px, py in poly], fill=sh)
        draw.polygon(poly, fill=fill_rgba, outline=border_rgba)
        draw.line(poly + [poly[0]], fill=border_rgba, width=2)
        return

    if style == "ribbon_banner":
        # Folded editorial banner with swallowtail accent tabs on both sides
        tab = max(14, int(bw * 0.05))
        draw.polygon(
            [
                (x0 - tab, y0 + 14),
                (x0 + 6, y0 + 14),
                (x0 + 6, y1 + 8),
                (x0 - tab, y1 + 8),
                (x0 - tab // 2, (y0 + y1) // 2 + 10),
            ],
            fill=accent_rgba,
        )
        draw.polygon(
            [
                (x1 + tab, y0 + 14),
                (x1 - 6, y0 + 14),
                (x1 - 6, y1 + 8),
                (x1 + tab, y1 + 8),
                (x1 + tab // 2, (y0 + y1) // 2 + 10),
            ],
            fill=accent_rgba,
        )
        draw.rounded_rectangle((x0, y0, x1, y1), radius=10, fill=fill_rgba, outline=border_rgba, width=3)
        return

    if style == "sketch_boil":
        # Animated hand-drawn double-pass marker outline (boils organically every 4 frames!)
        boil = (frame_idx // 4) % 3
        rad = max(10, int(min(bw, bh) * 0.08))
        draw.rounded_rectangle((x0 + 4, y0 + 5, x1 + 4, y1 + 5), radius=rad, fill=sh)
        draw.rounded_rectangle((x0, y0, x1, y1), radius=rad, fill=fill_rgba)
        j1 = (boil - 1) * 2
        j2 = ((boil + 1) % 3 - 1) * 2
        draw.rounded_rectangle((x0 + j1, y0 - j2, x1 - j2, y1 + j1), radius=rad, outline=border_rgba, width=3)
        draw.rounded_rectangle((x0 - j2, y0 + j1, x1 + j1, y1 - j2), radius=rad, outline=accent_rgba, width=2)
        return

    if style == "pill_clean":
        rad = max(16, min(bh // 2, 42))
        draw.rounded_rectangle((x0 + 3, y0 + 5, x1 + 3, y1 + 5), radius=rad, fill=sh)
        draw.rounded_rectangle((x0, y0, x1, y1), radius=rad, fill=fill_rgba, outline=border_rgba, width=3)
        return

    # Default: `rounded_glass`
    rad = max(14, int(min(bw, bh) * 0.10))
    draw.rounded_rectangle((x0 + 4, y0 + 6, x1 + 4, y1 + 6), radius=rad, fill=sh)
    draw.rounded_rectangle((x0, y0, x1, y1), radius=rad, fill=fill_rgba, outline=border_rgba, width=2)
    # Subtle top glass highlight rim
    draw.line([(x0 + rad, y0 + 2), (x1 - rad, y0 + 2)], fill=(255, 255, 255, 90), width=2)


def draw_morphed_divider(
    canvas: Image.Image,
    x0: int,
    y0: int,
    x1: int,
    y1: int,
    *,
    line_style: str = "solid_sleek",
    color_rgba: tuple[int, int, int, int] = (245, 158, 11, 230),
    primary_hex: str = "#F59E0B",
    secondary_hex: str = "#0EA5E9",
    accent_hex: str = "#EC4899",
    vector_id: str | None = None,
    frame_idx: int = 0,
    progress: float = 0.5,
    width: int = 4,
) -> None:
    """Draw morphed line/divider (dashed, wave, sketchy boil, neon, or repeating mini-vector icon chains)."""
    draw = ImageDraw.Draw(canvas, "RGBA")
    style = (line_style or "solid_sleek").strip().lower()
    dx = x1 - x0
    dy = y1 - y0
    length = max(1.0, math.hypot(dx, dy))
    ux, uy = dx / length, dy / length
    nx, ny = -uy, ux

    if style == "icon_chain" and vector_id:
        # Bold repeating mini-vector symbols (balloons, clouds, bulbs, phones, stars) along a dashed connector!
        icon_sz = max(36, min(58, int(length * 0.14)))
        mini = render_vault_vector_rgba(
            vector_id,
            size_px=icon_sz,
            primary_hex=primary_hex,
            secondary_hex=secondary_hex,
            accent_hex=accent_hex,
            finish="matte_vector",
        )
        # Soft dashed rail underneath
        step = max(14, icon_sz // 2)
        n_segs = max(2, int(length // step))
        for k in range(0, n_segs, 2):
            t0 = k / float(n_segs)
            t1 = min(1.0, (k + 0.85) / float(n_segs))
            draw.line(
                [(x0 + dx * t0, y0 + dy * t0), (x0 + dx * t1, y0 + dy * t1)],
                fill=(color_rgba[0], color_rgba[1], color_rgba[2], 145),
                width=max(2, width - 1),
            )
        if mini is not None:
            n_icons = max(3, min(7, int(length // max(36, int(icon_sz * 1.65)))))
            for k in range(n_icons):
                t = (k + 0.5) / float(n_icons)
                bob = math.sin(progress * 2.0 * math.pi * 1.5 + k * 0.9) * 4.0
                px = int(round(x0 + dx * t + nx * bob - icon_sz * 0.5))
                py = int(round(y0 + dy * t + ny * bob - icon_sz * 0.5))
                canvas.alpha_composite(mini, dest=(px, py))
            return

    if style == "wave_sine":
        pts = []
        n_pts = max(16, int(length // 6))
        amp = max(4.0, width * 1.6)
        phase = progress * 2.0 * math.pi * 2.0
        for k in range(n_pts + 1):
            t = k / float(n_pts)
            w_off = math.sin(t * 2.0 * math.pi * 3.5 + phase) * amp
            pts.append((x0 + dx * t + nx * w_off, y0 + dy * t + ny * w_off))
        draw.line(pts, fill=color_rgba, width=width)
        return

    if style == "sketch_boil":
        boil = (frame_idx // 4) % 3
        n_pts = max(10, int(length // 16))
        pts = []
        for k in range(n_pts + 1):
            t = k / float(n_pts)
            jit = math.sin(k * 2.7 + boil * 1.9) * 2.8
            pts.append((x0 + dx * t + nx * jit, y0 + dy * t + ny * jit))
        draw.line(pts, fill=color_rgba, width=width)
        pts2 = [(px + nx * 2.0, py + ny * 2.0) for px, py in pts]
        draw.line(pts2, fill=(color_rgba[0], color_rgba[1], color_rgba[2], 140), width=max(1, width - 2))
        return

    if style == "dashed_blueprint":
        dash = 14.0
        gap = 9.0
        pos = 0.0
        while pos < length:
            end_p = min(length, pos + dash)
            draw.line(
                [(x0 + ux * pos, y0 + uy * pos), (x0 + ux * end_p, y0 + uy * end_p)],
                fill=color_rgba,
                width=width,
            )
            pos += dash + gap
        # Blueprint endpoint nodes
        r_n = max(4, width + 1)
        draw.ellipse((x0 - r_n, y0 - r_n, x0 + r_n, y0 + r_n), fill=color_rgba)
        draw.ellipse((x1 - r_n, y1 - r_n, x1 + r_n, y1 + r_n), fill=color_rgba)
        return

    if style == "dotted_soft":
        step = max(10, width * 3)
        n_dots = max(3, int(length // step))
        r_d = max(2, width // 2 + 1)
        for k in range(n_dots + 1):
            t = k / float(n_dots)
            px = int(round(x0 + dx * t))
            py = int(round(y0 + dy * t))
            draw.ellipse((px - r_d, py - r_d, px + r_d, py + r_d), fill=color_rgba)
        return

    if style == "neon_glow":
        draw.line([(x0, y0), (x1, y1)], fill=(color_rgba[0], color_rgba[1], color_rgba[2], 85), width=width + 8)
        draw.line([(x0, y0), (x1, y1)], fill=color_rgba, width=width + 2)
        draw.line([(x0, y0), (x1, y1)], fill=(255, 255, 255, 215), width=max(1, width // 2))
        return

    draw.line([(x0, y0), (x1, y1)], fill=color_rgba, width=width)


def paste_animated_vault_vector(
    canvas: Image.Image,
    vector_id: str,
    cx: float,
    cy: float,
    size_px: int,
    progress: float,
    frame_idx: int,
    *,
    motion: str = "float_bob",
    finish: str = "sticker_diecut",
    primary_hex: str = "#F59E0B",
    secondary_hex: str = "#0EA5E9",
    accent_hex: str = "#EC4899",
    surface_hex: str = "#F8FAFC",
    ink_hex: str = "#0F172A",
    extrude_3d: bool = False,
) -> bool:
    """Render and composite an animated, palette-colored vault vector (2D or 3D-extruded) onto `canvas`."""
    sz = max(32, int(size_px))
    icon = render_vault_vector_rgba(
        vector_id,
        size_px=sz,
        primary_hex=primary_hex,
        secondary_hex=secondary_hex,
        accent_hex=accent_hex,
        surface_hex=surface_hex,
        ink_hex=ink_hex,
        finish="matte_vector" if extrude_3d else finish,
    )
    if icon is None:
        return False

    dx, dy, sc, rot_deg, alpha_m = compute_vector_motion_transform(motion, progress, frame_idx, sz)
    if alpha_m <= 0.02:
        return False

    if extrude_3d or motion == "tilt_3d":
        img = render_extruded_3d_vector(
            icon,
            rot_y_rad=progress * 2.0 * math.pi * 1.15,
            rot_x_rad=0.14 + 0.08 * math.sin(progress * 2.0 * math.pi),
            depth_layers=10,
            depth_px=max(10.0, sz * 0.11),
        )
    else:
        img = icon

    if abs(sc - 1.0) > 0.015:
        nw = max(12, int(round(img.width * sc)))
        nh = max(12, int(round(img.height * sc)))
        img = img.resize((nw, nh), Image.Resampling.LANCZOS)

    if abs(rot_deg) > 0.4:
        img = img.rotate(rot_deg, resample=Image.Resampling.BICUBIC, expand=True)

    if alpha_m < 0.98:
        a_band = img.getchannel("A").point(lambda v: int(round(v * alpha_m)))
        img = img.copy()
        img.putalpha(a_band)

    px = int(round(cx + dx - img.width * 0.5))
    py = int(round(cy + dy - img.height * 0.5))
    cw, ch = canvas.size
    if px >= cw or py >= ch or px + img.width <= 0 or py + img.height <= 0:
        return False
    canvas.alpha_composite(img, dest=(px, py))
    return True


def _extract_event_context_text(ev: Any, stitched_transcript: Any | None = None) -> str:
    params = getattr(ev, "parameters", None) or {}
    parts: list[str] = [str(getattr(ev, "effect_id", "")).replace("_", " ")]
    for k in (
        "headline",
        "title",
        "text",
        "kicker",
        "subtitle",
        "subline",
        "label",
        "caption",
        "word",
        "top_line",
        "hero_word",
        "prompt",
    ):
        v = params.get(k)
        if isinstance(v, str) and v.strip():
            parts.append(v.strip())
    for lk in ("items", "steps", "nodes", "bullets"):
        lv = params.get(lk)
        if isinstance(lv, list):
            for it in lv[:4]:
                if isinstance(it, str):
                    parts.append(it)
                elif isinstance(it, dict):
                    parts.append(str(it.get("label") or it.get("title") or it.get("text") or ""))
    if stitched_transcript is not None and getattr(stitched_transcript, "clips", None):
        s0 = float(getattr(ev, "start_sec", 0.0))
        s1 = float(getattr(ev, "end_sec", s0 + 2.0))
        for cl in stitched_transcript.clips:
            for w in cl.words or []:
                if s0 - 0.5 <= float(w.start_sec) <= s1 + 0.5:
                    parts.append(str(w.text))
    return " ".join(p for p in parts if p).strip()


def assign_composition_morph_profiles(
    composition: Any,
    *,
    genre: str = "business_tech_explainer",
    round_vector_counts: dict[str, int] | None = None,
    round_morph_index: int = 0,
    stitched_transcript: Any | None = None,
) -> Any:
    """Attach a cohesive, cross-video rotating `_morph` spec onto every graphic/3D event in `composition`.

    Guarantees that Video #1, Video #2, Video #3... use genuinely different container shapes,
    line/icon-chain dividers, animated Vector Vault props, 3D extruded shapes, and motion physics!
    """
    frames_pool = _GENRE_FRAME_PREFS.get(genre, FRAME_STYLES)
    lines_pool = _GENRE_LINE_PREFS.get(genre, LINE_STYLES)
    finishes_pool = _GENRE_FINISH_PREFS.get(genre, SURFACE_FINISHES)

    # Pick a distinct cohesive base style per video in a batch (`round_morph_index`)
    video_frame = frames_pool[round_morph_index % len(frames_pool)]
    video_line = lines_pool[round_morph_index % len(lines_pool)]
    video_finish = finishes_pool[round_morph_index % len(finishes_pool)]

    used_in_video: set[str] = set()
    r_counts = round_vector_counts if round_vector_counts is not None else {}

    new_events = []
    graphic_idx = 0
    for ev in composition.events:
        if ev.track in ("captions", "audio_fx", "audio_sfx", "b_roll", "camera_motion", "transitions"):
            new_events.append(ev)
            continue

        params = dict(ev.parameters or {})
        if isinstance(params.get("_morph"), dict) and params["_morph"].get("vector_id"):
            used_in_video.add(str(params["_morph"]["vector_id"]))
            new_events.append(ev)
            graphic_idx += 1
            continue

        ctx_txt = _extract_event_context_text(ev, stitched_transcript=stitched_transcript)
        vec = match_vector_for_context(
            ctx_txt,
            genre=genre,
            used_in_video=used_in_video,
            round_vector_counts=r_counts,
            seed_index=round_morph_index * 11 + graphic_idx,
        )
        vid = str(vec["id"])
        used_in_video.add(vid)
        r_counts[vid] = int(r_counts.get(vid, 0)) + 1

        # Rotate frame/line slightly per beat while maintaining cohesive video identity
        ev_frame = (
            video_frame if (graphic_idx % 2 == 0) else frames_pool[(round_morph_index + graphic_idx) % len(frames_pool)]
        )
        ev_line = (
            video_line if (graphic_idx % 2 == 0) else lines_pool[(round_morph_index + graphic_idx) % len(lines_pool)]
        )
        ev_motion = str(
            vec.get("default_motion") or VECTOR_MOTIONS[(round_morph_index + graphic_idx) % len(VECTOR_MOTIONS)]
        )
        ev_shape_3d = (
            "extruded_vector"
            if (graphic_idx % 2 == 0)
            else SHAPES_3D[1 + ((round_morph_index + graphic_idx) % (len(SHAPES_3D) - 1))]
        )
        ev_placement = ("top_right_sticker", "top_left_sticker", "header_emblem")[graphic_idx % 3]

        params["_morph"] = {
            "vector_id": vid,
            "vector_name": str(vec.get("name") or vid),
            "vector_motion": ev_motion,
            "frame_style": ev_frame,
            "line_style": ev_line,
            "surface_finish": video_finish,
            "shape_3d": ev_shape_3d,
            "vector_placement": ev_placement,
        }
        new_events.append(ev.model_copy(update={"parameters": params}))
        graphic_idx += 1

    return composition.model_copy(update={"events": new_events})


def composite_morph_companion_vector(
    canvas: Image.Image,
    event: Any,
    progress: float,
    frame_idx: int,
    *,
    bbox: tuple[int, int, int, int] | None,
    primary_hex: str,
    secondary_hex: str,
    accent_hex: str,
    surface_hex: str = "#F8FAFC",
    ink_hex: str = "#0F172A",
) -> None:
    """Attach a compact, non-overlapping Vector Vault accent ONLY when explicitly requested.

    Default behavior skips corner stamping on self-contained typography, cards, CTAs, and badges
    so random stickers never collide with text or clutter clean editorial graphics.
    """
    params = getattr(event, "parameters", None) or {}
    if not bool(params.get("attach_companion_sticker", False)):
        return
    morph = params.get("_morph")
    if not isinstance(morph, dict) or not morph.get("vector_id") or bbox is None:
        return
    # Never stamp companion stickers onto self-contained typography, cards, CTAs, or 3D/vector suites
    eid = str(getattr(event, "effect_id", "")).strip()
    if (
        eid
        in (
            "custom_3d_object",
            "ec_3d_polyhedron",
            "ec_idea_bulb",
            "product_launch_cta",
            "stop_motion_collage",
            "learned_style_card",
            "social_follow_pill",
            "cold_viewer_context_banner",
        )
        or eid.startswith(("ae_", "ag_", "am_", "ec_", "ge_", "lb_", "vl_"))
    ):
        return

    w, h = canvas.size
    x0, y0, x1, y1 = bbox
    bw = x1 - x0
    bh = y1 - y0
    if bw < 60 or bh < 26:
        return
    # Don't decorate full-screen frame replacements (let them control their own layout)
    if bw > w * 0.92 and bh > h * 0.85:
        return

    # Compact accent sticker placed cleanly OUTSIDE the overlay's text bbox (never overlapping letters!)
    icon_sz = max(38, min(56, int(min(w, h) * 0.068)))
    pad_outside = max(6, int(icon_sz * 0.14))
    place = str(morph.get("vector_placement") or "top_right_sticker")
    # Require clear room strictly above the overlay bbox; skip if placing it would collide with bbox
    cy = float(y0) - (icon_sz * 0.50) - pad_outside
    if cy < icon_sz * 0.56:
        return
    if place == "top_left_sticker":
        cx = max(icon_sz * 0.56, min(w - icon_sz * 0.56, float(x0) + icon_sz * 0.52))
    else:
        cx = max(icon_sz * 0.56, min(w - icon_sz * 0.56, float(x1) - icon_sz * 0.52))

    paste_animated_vault_vector(
        canvas,
        str(morph["vector_id"]),
        cx,
        cy,
        icon_sz,
        progress,
        frame_idx,
        motion=str(morph.get("vector_motion") or "float_bob"),
        finish=str(morph.get("surface_finish") or "sticker_diecut"),
        primary_hex=primary_hex,
        secondary_hex=secondary_hex,
        accent_hex=accent_hex,
        surface_hex=surface_hex,
        ink_hex=ink_hex,
    )
