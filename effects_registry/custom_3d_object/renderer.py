"""Custom 3D Object renderer — supports 2D-Vector -> 3D Extrusion & shaded 3D primitives (face-safe + theme-adaptive)."""

from __future__ import annotations

import math

from PIL import Image, ImageDraw

from app.core.adaptive_style_engine import compute_face_safe_layout, resolve_adaptive_style
from app.core.render_primitives import EffectRenderContext, fit_styled_font, hex_to_rgba
from app.core.skill_morph_engine import paste_animated_vault_vector
from app.core.svg_vector_renderer import render_procedural_3d_shape
from app.services.vector_vault import match_vector_for_context


def draw_overlay_rgba(canvas: Image.Image, progress: float, frame_idx: int, event, context: EffectRenderContext):
    draw = ImageDraw.Draw(canvas, "RGBA")
    w, h = context.width, context.height
    base_dim = min(w, h)
    p = event.parameters or {}

    fbox = None
    tel = context.telemetry_at(float(getattr(event, "start_sec", 0.0)))
    if tel and tel.face_box_norm:
        fbox = list(tel.face_box_norm)
    layout = compute_face_safe_layout(w, h, fbox)
    ad = resolve_adaptive_style(context.current_frame_bgr, event, context, default_accent_hex="#f59e0b")

    raw_col = str(p.get("color") or "").strip()
    if raw_col and ad.visual_style_mode != "ai_all_combined":
        color = hex_to_rgba(raw_col, 255)
        prim_hex = raw_col
    else:
        color = hex_to_rgba(ad.accent_hex, 255)
        prim_hex = ad.accent_hex
    if ad.is_light_bg and (0.299 * color[0] + 0.587 * color[1] + 0.114 * color[2]) > 185:
        color = ad.text_on_video_rgba
    sec_hex = ad.secondary_hex
    sec_rgba = hex_to_rgba(sec_hex, 255)

    size = base_dim * (0.145 if h > w else 0.13)
    cx = float(event.position.x_norm) * w
    raw_cy = float(event.position.y_norm) * h
    if h > w and fbox is not None:
        max_cy = max(size * 1.35 + 16, layout.head_top_y - size * 1.45)
        cy = min(raw_cy, max_cy)
    else:
        cy = max(size * 1.35 + 16, min(h * 0.62, raw_cy))
    cy += math.sin(progress * 2.0 * math.pi) * 10.0

    morph = p.get("_morph") if isinstance(p.get("_morph"), dict) else {}
    # Give `_morph` priority over manifest's generic default `shape="cube"` so every 3D object looks dramatically unique!
    raw_shape = str(p.get("shape") or "").strip().lower()
    shape_3d = (
        str(morph.get("shape_3d") or "extruded_vector").strip().lower()
        if morph.get("shape_3d") or raw_shape in ("", "cube", "coin", "auto", "3d")
        else raw_shape
    )
    vector_id = str(p.get("vector_id") or morph.get("vector_id") or "").strip()
    caption = str(p.get("caption") or p.get("label") or "").strip().upper()[:24]

    if shape_3d in ("extruded_vector", "vector", "auto", "3d", "") and vector_id:
        obj_sz = max(124, int(size * 2.35))
        rendered_ok = paste_animated_vault_vector(
            canvas,
            vector_id,
            cx,
            cy,
            obj_sz,
            progress,
            frame_idx,
            motion="tilt_3d",
            finish="matte_vector",
            primary_hex=prim_hex,
            secondary_hex=sec_hex,
            accent_hex=ad.accent_hex,
            extrude_3d=True,
        )
        if not rendered_ok:
            shape_3d = "diamond"
        else:
            shape_3d = ""

    if shape_3d:
        obj_sz = max(72, int(size * 2.25))
        solid = render_procedural_3d_shape(
            shape_3d,
            obj_sz,
            rot_y=progress * 2.2 * math.pi,
            rot_x=0.35 + 0.12 * math.sin(progress * 2.0 * math.pi),
            primary_rgb=(color[0], color[1], color[2]),
            secondary_rgb=(sec_rgba[0], sec_rgba[1], sec_rgba[2]),
            wireframe_only=False,
        )
        canvas.alpha_composite(solid, dest=(int(round(cx - solid.width * 0.5)), int(round(cy - solid.height * 0.5))))

    if caption:
        f_cap = fit_styled_font(
            draw, caption, int(w * 0.72), max(16, int(base_dim * 0.030)), role="sans_bold", min_size=13
        )
        bb = draw.textbbox((0, 0), caption, font=f_cap)
        tw, th = bb[2] - bb[0], bb[3] - bb[1]
        pad_x, pad_y = 14, 7
        px = int(max(12, min(w - tw - pad_x * 2 - 12, cx - tw * 0.5 - pad_x)))
        py = int(min(layout.head_top_y - th - pad_y * 2 - 8 if (h > w and fbox) else h * 0.72, cy + size * 1.18))
        py = max(12, py)
        pill_bg = (15, 23, 42, 215) if ad.is_light_bg else (15, 23, 42, 195)
        draw.rounded_rectangle(
            (px, py, px + tw + pad_x * 2, py + th + pad_y * 2),
            radius=max(8, (th + pad_y * 2) // 2),
            fill=pill_bg,
            outline=(color[0], color[1], color[2], 210),
            width=2,
        )
        draw.text((px + pad_x - bb[0], py + pad_y - bb[1]), caption, font=f_cap, fill=(248, 250, 252, 250))
