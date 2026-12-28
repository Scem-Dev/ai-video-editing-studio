"""Bespoke Pillow RGBA headless overlay renderers for all Phase 4 2D & 3D effect plugins (9:16 & 16:9 aware)."""

from __future__ import annotations

import math

from PIL import Image, ImageDraw

from app.core.render_primitives import (
    EffectRenderContext,
    draw_rounded_card,
    ease_out_back,
    fit_font,
    hex_to_rgba,
    load_font,
)


def _anchor_box(event, ctx: EffectRenderContext, rel_w: float, rel_h: float) -> tuple[int, int, int, int]:
    is_portrait = ctx.height > ctx.width
    base_dim = min(ctx.width, ctx.height)
    cw = int(ctx.width * (min(0.88, max(0.76, rel_w * 2.2)) if is_portrait else rel_w))
    ch = int(base_dim * rel_h)
    cx = int((0.5 if is_portrait else event.position.x_norm) * ctx.width)
    cy = int(event.position.y_norm * ctx.height)
    x1 = max(20, min(ctx.width - cw - 20, cx - cw // 2))
    y1 = max(20, min(ctx.height - ch - 20, cy - ch // 2))
    return x1, y1, x1 + cw, y1 + ch


def render_overlay_by_style(
    style: str,
    canvas: Image.Image,
    progress: float,
    frame_idx: int,
    event,
    ctx: EffectRenderContext,
) -> None:
    draw = ImageDraw.Draw(canvas, "RGBA")
    p = event.parameters
    enter = ease_out_back(min(1.0, progress * 3.5))
    from app.core.color_palettes import get_active_studio_palette

    active_pal = get_active_studio_palette()
    if active_pal is not None:
        accent = hex_to_rgba(active_pal.accent_hex, 255)
        secondary = hex_to_rgba(active_pal.secondary_hex, 255)
        highlight = hex_to_rgba(active_pal.highlight_hex, 255)
        primary_col = hex_to_rgba(active_pal.primary_hex, 255)
        card_dark = hex_to_rgba(active_pal.surface_dark_hex, 232)
        card_light = hex_to_rgba(active_pal.surface_light_hex, 245)
        ink_dark = hex_to_rgba(active_pal.surface_dark_hex, 255)
    else:
        accent = hex_to_rgba(str(p.get("accent_color", p.get("color", "#6366f1"))))
        secondary = (16, 185, 129, 255)
        highlight = (234, 179, 8, 255)
        primary_col = (51, 65, 85, 220)
        card_dark = (15, 23, 42, 230)
        card_light = (248, 246, 238, 242)
        ink_dark = (15, 23, 42, 255)
    is_portrait = ctx.height > ctx.width
    base_dim = min(ctx.width, ctx.height)

    if style == "check_list":
        x1, y1, x2, y2 = _anchor_box(event, ctx, 0.32, 0.36)
        draw_rounded_card(draw, (x1, y1, x2, y2), fill=card_dark, outline=accent, radius=18)
        items = p.get("items") or ["Automate rough cut", "Track subject", "Apply 3D motion"]
        title_txt = str(p.get("title", "CHECKLIST")).upper()
        f_title = fit_font(draw, title_txt, (x2 - x1) - 40, int(base_dim * 0.032), bold=True)
        draw.text((x1 + 22, y1 + 16), title_txt, font=f_title, fill=accent)
        row_step = max(28, int((y2 - y1 - 68) / max(1, min(len(items), 5))))
        for idx, text in enumerate(items[:5]):
            checked = progress >= (idx + 0.5) / max(len(items), 1)
            ry = y1 + 58 + idx * row_step
            box_sz = max(18, int(base_dim * 0.026))
            box_fill = accent if checked else primary_col
            draw.rounded_rectangle((x1 + 22, ry, x1 + 22 + box_sz, ry + box_sz), radius=6, fill=box_fill)
            item_str = str(text)[:36]
            f_item = fit_font(draw, item_str, (x2 - x1) - 44 - box_sz, int(base_dim * 0.026), bold=False)
            if checked:
                draw.text((x1 + 26, ry - 2), "✓", font=load_font(box_sz, True, "✓"), fill=(255, 255, 255, 255))
            draw.text((x1 + 34 + box_sz, ry), item_str, font=f_item, fill=(248, 250, 252, 255))
        return

    if style == "chart_grow":
        x1, y1, x2, y2 = _anchor_box(event, ctx, 0.34, 0.34)
        draw_rounded_card(draw, (x1, y1, x2, y2), fill=card_dark, outline=accent, radius=18)
        vals = [float(v) for v in (p.get("values") or [25, 48, 72, 95])]
        max_v = max(vals) if vals else 100.0
        title_txt = str(p.get("title", "GROWTH"))
        draw.text(
            (x1 + 22, y1 + 14),
            title_txt,
            font=fit_font(draw, title_txt, (x2 - x1) - 44, int(base_dim * 0.03), bold=True),
            fill=(248, 250, 252, 255),
        )
        chart_bottom = y2 - 28
        chart_h = max(30, (y2 - y1) - 84)
        bar_w = max(14, (x2 - x1 - 60) // max(len(vals) * 2, 1))
        for i, v in enumerate(vals[:6]):
            bh = int(chart_h * (v / max(max_v, 1.0)) * min(1.0, progress * 1.6))
            bx = x1 + 30 + i * (bar_w * 2)
            bar_col = highlight if i == len(vals[:6]) - 1 else (accent if i % 2 == 0 else secondary)
            draw.rounded_rectangle((bx, chart_bottom - bh, bx + bar_w, chart_bottom), radius=6, fill=bar_col)
        return

    if style == "reject_stamp":
        label = str(p.get("text", "REJECTED")).upper()
        stamp_col = (
            (accent[0], accent[1], accent[2], 240)
            if active_pal is not None
            else hex_to_rgba(str(p.get("accent_color", "#ef4444")), 235)
        )
        scale = 1.5 - 0.5 * min(1.0, progress * 5.0)
        x1, y1, x2, y2 = _anchor_box(event, ctx, 0.34 * scale, 0.16 * scale)
        draw.rounded_rectangle(
            (x1, y1, x2, y2),
            radius=12,
            outline=stamp_col,
            width=7,
            fill=(card_dark[0], card_dark[1], card_dark[2], 145),
        )
        f = fit_font(draw, label, max(80, (x2 - x1) - 36), int(base_dim * 0.075), bold=True)
        bbox = draw.textbbox((0, 0), label, font=f)
        tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
        draw.text(((x1 + x2 - tw) // 2, (y1 + y2 - th) // 2), label, font=f, fill=stamp_col)
        return

    if style == "the_bill":
        x1, y1, x2, y2 = _anchor_box(event, ctx, 0.28, 0.42)
        reveal_h = int((y2 - y1) * min(1.0, progress * 2.0))
        draw.rectangle((x1, y1, x2, y1 + max(48, reveal_h)), fill=card_light, outline=secondary, width=2)
        vendor = str(p.get("vendor", "STUDIO RECEIPT")).upper()
        f_hd = fit_font(draw, vendor, (x2 - x1) - 36, int(base_dim * 0.028), bold=True)
        draw.text((x1 + 18, y1 + 14), vendor, font=f_hd, fill=ink_dark)
        lines = p.get("line_items") or ["Editing Hours ... $400", "Motion FX ....... $250", "TOTAL ........... $650"]
        for i, item in enumerate(lines[:6]):
            ly = y1 + 56 + i * int(base_dim * 0.048)
            if ly < y1 + reveal_h - 16:
                s_item = str(item)[:32]
                draw.text(
                    (x1 + 18, ly),
                    s_item,
                    font=fit_font(draw, s_item, (x2 - x1) - 36, int(base_dim * 0.024), bold=False),
                    fill=ink_dark,
                )
        return

    if style == "claude_ui":
        x1, y1, x2, y2 = _anchor_box(event, ctx, 0.36, 0.28)
        ui_outline = accent if active_pal is not None else (217, 119, 87, 230)
        draw_rounded_card(draw, (x1, y1, x2, y2), fill=card_dark, outline=ui_outline, radius=18)
        header_lbl = str(p.get("kicker") or p.get("badge") or p.get("label") or "KEY NOTE").strip().upper()[:22]
        f_lbl = load_font(int(base_dim * 0.022), True)
        draw.text((x1 + 20, y1 + 14), header_lbl, font=f_lbl, fill=ui_outline)
        prompt = str(p.get("prompt") or p.get("headline") or p.get("title") or "").strip()
        # Never render internal app mock strings ("Edit raw...", "AI Studio auto-stitched...", "Analyze pacing...")
        if any(bad in prompt.lower() for bad in ("edit raw", "ai studio", "analyze pacing", "storyboard")):
            prompt = str(p.get("headline") or p.get("title") or "").strip()
        reply = str(p.get("response") or p.get("subtitle") or "").strip()
        if any(bad in reply.lower() for bad in ("ai studio", "storyboard", "auto-stitched", "3d overlays")):
            reply = ""
        # Word-safe reveal (never cut mid-word like 'braa' or 'moti'!)
        if prompt:
            draw.text(
                (x1 + 20, y1 + 48),
                prompt[:42],
                font=fit_font(draw, prompt[:42], (x2 - x1) - 40, int(base_dim * 0.026), bold=True),
                fill=highlight,
            )
        if reply:
            words_r = reply.split()
            show_n = max(1, int(round(len(words_r) * min(1.0, progress * 1.45))))
            typed = " ".join(words_r[:show_n])
            draw.text(
                (x1 + 20, y1 + 88),
                typed[:48],
                font=fit_font(draw, typed[:48], (x2 - x1) - 40, int(base_dim * 0.024), bold=False),
                fill=(248, 250, 252, 255),
            )
        return

    if style == "tier_list":
        x1, y1, x2, y2 = _anchor_box(event, ctx, 0.36, 0.38)
        draw_rounded_card(draw, (x1, y1, x2, y2), fill=card_dark, outline=secondary, radius=14)
        tiers = (
            [("S", highlight), ("A", accent), ("B", secondary), ("C", primary_col)]
            if active_pal is not None
            else [
                ("S", (239, 68, 68, 255)),
                ("A", (249, 115, 22, 255)),
                ("B", (234, 179, 8, 255)),
                ("C", (34, 197, 94, 255)),
            ]
        )
        row_h = max(24, (y2 - y1 - 24) // 4)
        f_t = load_font(int(base_dim * 0.028), True)
        items = p.get("items") or ["AI Editing", "3D Motion", "Auto Sync", "Manual Cuts"]
        for i, (ltr, col) in enumerate(tiers):
            ry = y1 + 12 + i * row_h
            draw.rectangle((x1 + 12, ry, x1 + 54, ry + row_h - 6), fill=col)
            luma_t = 0.299 * col[0] + 0.587 * col[1] + 0.114 * col[2]
            draw.text((x1 + 25, ry + 4), ltr, font=f_t, fill=ink_dark if luma_t > 140 else (255, 255, 255, 255))
            if i < len(items) and progress >= i * 0.2:
                s_it = str(items[i])[:28]
                draw.text(
                    (x1 + 66, ry + 6),
                    s_it,
                    font=fit_font(draw, s_it, (x2 - x1) - 82, int(base_dim * 0.024), bold=True),
                    fill=(248, 250, 252, 255),
                )
        return

    if style == "countdown":
        start_num = int(p.get("start_from", 3))
        curr = max(1, start_num - int(progress * start_num))
        cx, cy = ctx.width // 2, ctx.height // 2
        r = int(base_dim * 0.16)
        draw.ellipse((cx - r, cy - r, cx + r, cy + r), fill=card_dark, outline=accent, width=8)
        f = load_font(int(base_dim * 0.14), True)
        txt = str(curr)
        bb = draw.textbbox((0, 0), txt, font=f)
        draw.text((cx - (bb[2] - bb[0]) // 2, cy - (bb[3] - bb[1]) // 2 - 8), txt, font=f, fill=(255, 255, 255, 255))
        return

    if style in ("doodle_boil", "scribble"):
        x1, y1, x2, y2 = _anchor_box(event, ctx, 0.28, 0.14)
        jitter = ((frame_idx % 3) - 1) * 3
        end_x = int(x1 + (x2 - x1) * min(1.0, progress * 2.2))
        draw.line((x1, y2 + jitter, end_x, y2 - jitter), fill=accent, width=7)
        draw.line((x1 + 6, y2 + 9 - jitter, end_x - 4, y2 + 7 + jitter), fill=accent, width=4)
        if p.get("label"):
            lbl = str(p["label"])[:32]
            draw.text((x1, y1), lbl, font=fit_font(draw, lbl, x2 - x1, int(base_dim * 0.036), bold=True), fill=accent)
        return

    if style == "dot_reveal":
        step = max(16, int(base_dim * 0.05))
        rad = int((step * 0.45) * math.sin(math.pi * max(0.0, min(1.0, progress))))
        if rad > 1:
            for gx in range(step // 2, ctx.width, step):
                for gy in range(step // 2, ctx.height, step):
                    draw.ellipse((gx - rad, gy - rad, gx + rad, gy + rad), fill=(accent[0], accent[1], accent[2], 185))
        return

    if style in (
        "couch_wall",
        "ui_world",
        "headline_wall",
        "rabbit_hole",
        "phone_fan",
        "3d_book_flip",
        "3d_globe_pin",
        "3d_card_tilt",
        "3d_perspective_grid",
        "3d_magnifying_glass",
    ):
        from app.core.adaptive_style_engine import resolve_adaptive_style
        from app.core.skill_morph_engine import paste_animated_vault_vector
        from app.core.svg_vector_renderer import render_procedural_3d_shape

        ad3 = resolve_adaptive_style(ctx.current_frame_bgr, event, ctx)
        cube_col = hex_to_rgba(ad3.accent_hex, 255)
        sec_col = hex_to_rgba(ad3.secondary_hex, 255)
        cx = (0.5 if is_portrait else event.position.x_norm) * ctx.width
        raw_cy = event.position.y_norm * ctx.height
        cy = min(ctx.height * 0.22, raw_cy) if is_portrait else raw_cy
        obj_sz = max(128, int(base_dim * 0.28 * (0.45 + 0.55 * enter)))

        morph = p.get("_morph") if isinstance(p.get("_morph"), dict) else {}
        m_vec_id = str(morph.get("vector_id") or "")
        m_shape = str(morph.get("shape_3d") or "extruded_vector")

        rendered_3d = False
        if m_vec_id and m_shape == "extruded_vector":
            rendered_3d = paste_animated_vault_vector(
                canvas,
                m_vec_id,
                cx,
                cy,
                obj_sz,
                progress,
                frame_idx,
                motion="tilt_3d",
                finish="matte_vector",
                primary_hex=ad3.accent_hex,
                secondary_hex=ad3.secondary_hex,
                accent_hex=ad3.wall_swap_hex,
                extrude_3d=True,
            )
        if not rendered_3d:
            valid_shapes = ("diamond", "icosahedron", "pyramid", "coin", "prism", "cube")
            prim_shape = m_shape if m_shape in valid_shapes else "diamond"
            solid = render_procedural_3d_shape(
                prim_shape,
                obj_sz,
                rot_y=progress * 2.4 * math.pi,
                rot_x=0.36 + 0.14 * math.sin(progress * 2.0 * math.pi),
                primary_rgb=(cube_col[0], cube_col[1], cube_col[2]),
                secondary_rgb=(sec_col[0], sec_col[1], sec_col[2]),
                wireframe_only=False,
            )
            dest_xy = (int(round(cx - solid.width * 0.5)), int(round(cy - solid.height * 0.5)))
            canvas.alpha_composite(solid, dest=dest_xy)

        title = str(p.get("headline") or p.get("title") or p.get("caption") or "").strip().upper()[:30]
        if title:
            f_3d = fit_font(draw, title, int(ctx.width * 0.78), int(base_dim * 0.036), bold=True)
            bb = draw.textbbox((0, 0), title, font=f_3d)
            tw, th = bb[2] - bb[0], bb[3] - bb[1]
            pad_x, pad_y = 18, 9
            px = int(max(12, min(ctx.width - tw - pad_x * 2 - 12, cx - tw * 0.5 - pad_x)))
            py = int(cy + obj_sz * 0.52)
            draw.rounded_rectangle(
                (px, py, px + tw + pad_x * 2, py + th + pad_y * 2),
                radius=max(10, (th + pad_y * 2) // 2),
                fill=card_dark,
                outline=(cube_col[0], cube_col[1], cube_col[2], 235),
                width=3,
            )
            draw.text((px + pad_x - bb[0], py + pad_y - bb[1]), title, font=f_3d, fill=(248, 250, 252, 255))
        return

    # Rich styled glass/editorial card for all remaining 2D UI & documentary graphics
    # (split_flap_counter, progress_meter_gauge, timeline_roadmap, quote_card_cinematic, etc.)
    x1, y1, x2, y2 = _anchor_box(event, ctx, 0.36, 0.22)
    y_off = int((1.0 - enter) * 24)
    draw_rounded_card(draw, (x1, y1 + y_off, x2, y2 + y_off), fill=card_dark, outline=accent, radius=20)
    # Never leak raw internal effect/skill IDs (like "QUOTE CARD CINEMATIC") onto the video!
    _FALLBACK_BADGE = {
        "quote_card_cinematic": "KEY QUOTE",
        "split_flap_counter": "KEY METRIC",
        "progress_meter_gauge": "PROGRESS",
        "timeline_roadmap": "MILESTONE",
    }
    raw_badge = p.get("badge") or p.get("kicker") or p.get("category") or _FALLBACK_BADGE.get(style, "KEY INSIGHT")
    badge = str(raw_badge).strip().upper()[:28]
    headline = str(p.get("headline") or p.get("text") or p.get("title") or p.get("quote") or badge)[:36]
    sub = str(p.get("subtitle") or p.get("author") or p.get("handle") or "")[:48]
    inner_w = max(80, (x2 - x1) - 44)
    pad_x = x1 + 22
    f_badge = fit_font(draw, badge, inner_w, int(base_dim * 0.022), bold=True)
    f_head = fit_font(draw, headline, inner_w, int(base_dim * 0.044), bold=True)
    draw.text((pad_x, y1 + y_off + 16), badge, font=f_badge, fill=highlight)
    head_y = y1 + y_off + int(base_dim * 0.052)
    draw.text((pad_x, head_y), headline, font=f_head, fill=(248, 250, 252, 255))
    if sub:
        f_sub = fit_font(draw, sub, inner_w, int(base_dim * 0.026), bold=False)
        draw.text((pad_x, head_y + int(base_dim * 0.058)), sub, font=f_sub, fill=(226, 232, 240, 240))
    # Subtle animated progress bar at bottom of gauge/roadmap/counter cards
    if style in ("progress_meter_gauge", "timeline_roadmap", "split_flap_counter"):
        bar_y = y2 + y_off - 20
        bar_w = int(inner_w * min(1.0, progress * 1.4))
        draw.rounded_rectangle(
            (pad_x, bar_y, x2 - 22, bar_y + 8), radius=4, fill=(primary_col[0], primary_col[1], primary_col[2], 190)
        )
        if bar_w > 4:
            draw.rounded_rectangle((pad_x, bar_y, pad_x + bar_w, bar_y + 8), radius=4, fill=accent)
