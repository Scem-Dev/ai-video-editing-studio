"""Orbit 3D headless Pillow renderer — palette-adaptive 3D extruded vector / shaded solid orbiting ring."""

from __future__ import annotations

import math

from PIL import Image, ImageDraw

from app.core.adaptive_style_engine import resolve_adaptive_style
from app.core.render_primitives import EffectRenderContext, fit_font, hex_to_rgba
from app.core.skill_morph_engine import paste_animated_vault_vector
from app.core.svg_vector_renderer import render_procedural_3d_shape


def draw_overlay_rgba(canvas: Image.Image, progress: float, frame_idx: int, event, context: EffectRenderContext):
    draw = ImageDraw.Draw(canvas, "RGBA")
    w, h = context.width, context.height
    base_dim = min(w, h)
    p = event.parameters or {}
    ad = resolve_adaptive_style(context.current_frame_bgr, event, context)
    accent = hex_to_rgba(ad.accent_hex, 255)
    sec = hex_to_rgba(ad.secondary_hex, 255)

    cx = (0.5 if h > w else event.position.x_norm) * w
    cy = min(h * 0.21, event.position.y_norm * h) if h > w else event.position.y_norm * h
    rad = base_dim * 0.14

    draw.ellipse(
        (cx - rad * 1.5, cy - rad * 0.55, cx + rad * 1.5, cy + rad * 0.55),
        outline=(accent[0], accent[1], accent[2], 175),
        width=4,
    )

    angle = progress * 2.0 * math.pi
    ox = cx + math.cos(angle) * rad * 1.4
    oy = cy + math.sin(angle) * rad * 0.48
    obj_sz = max(78, int(base_dim * 0.18))

    morph = p.get("_morph") if isinstance(p.get("_morph"), dict) else {}
    m_vec_id = str(morph.get("vector_id") or "")
    if m_vec_id:
        paste_animated_vault_vector(
            canvas,
            m_vec_id,
            ox,
            oy,
            obj_sz,
            progress,
            frame_idx,
            motion="tilt_3d",
            finish="matte_vector",
            primary_hex=ad.accent_hex,
            secondary_hex=ad.secondary_hex,
            accent_hex=ad.wall_swap_hex,
            extrude_3d=True,
        )
    else:
        solid = render_procedural_3d_shape(
            "diamond",
            obj_sz,
            rot_y=angle * 1.8,
            primary_rgb=accent[:3],
            secondary_rgb=sec[:3],
        )
        canvas.alpha_composite(solid, dest=(int(round(ox - solid.width * 0.5)), int(round(oy - solid.height * 0.5))))

    label = str(p.get("label") or p.get("headline") or "").strip().upper()[:24]
    if label:
        f = fit_font(draw, label, int(w * 0.72), max(16, int(base_dim * 0.032)), bold=True)
        bb = draw.textbbox((0, 0), label, font=f)
        tw, th = bb[2] - bb[0], bb[3] - bb[1]
        px = int(cx - tw * 0.5 - 14)
        py = int(cy + rad * 0.72)
        draw.rounded_rectangle(
            (px, py, px + tw + 28, py + th + 14),
            radius=(th + 14) // 2,
            fill=hex_to_rgba(ad.backdrop_dark_hex, 224),
            outline=accent,
            width=2,
        )
        draw.text((px + 14 - bb[0], py + 7 - bb[1]), label, font=f, fill=(248, 250, 252, 252))
