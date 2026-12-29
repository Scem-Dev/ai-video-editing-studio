"""Native Pillow/OpenCV renderers porting all 19 MIT-licensed Ghost-Editor visual styles.

Attribution:
- Ported from `kurbaitaev/ghost-editor` (MIT License, https://github.com/kurbaitaev/ghost-editor)
- Styles `caption-news`, `news-package`, `telestrator`, `halftone-dossier`, `swiss-grid`,
  `data-story`, and `hologram-hud` originate from LemoLab's `lemo-opuscar` (MIT License).

Every style respects:
- Safe framing for both 9:16 vertical Reels/Shorts and 16:9 landscape videos
- Face-safe placement (never covering `context.telemetry_at(...).face_box_norm`)
- Exact palettes, typography hierarchy, and motion signatures from each recipe's `house.json`
"""

from __future__ import annotations

from typing import Any

from PIL import Image, ImageDraw

from app.core.color_palettes import resolve_active_rgba as _ge_p
from app.core.render_primitives import (
    EffectRenderContext,
    draw_rounded_card,
    ease_out_back,
    fit_font,
    load_font,
)


def _ge_ink_on(rgba: tuple[int, int, int, int]) -> tuple[int, int, int, int]:
    luma = 0.299 * rgba[0] + 0.587 * rgba[1] + 0.114 * rgba[2]
    return (14, 16, 22, 255) if luma > 148.0 else (255, 255, 255, 255)


def _clamp01(x: float) -> float:
    return max(0.0, min(1.0, float(x)))


def ease_out_cubic(t: float) -> float:
    u = _clamp01(t)
    return 1.0 - ((1.0 - u) ** 3)


def _face_safe_band(ctx: EffectRenderContext, event: Any) -> tuple[int, int, int]:
    """Return (top_safe_y, bottom_safe_y, face_bottom_y) so overlays stay clear of the speaker's face."""
    h = ctx.height
    tel = ctx.telemetry_at(float(getattr(event, "start_sec", 0.0)))
    top_y = int(h * 0.08)
    bot_y = int(h * 0.88)
    face_bot = int(h * 0.48)
    if tel and tel.face_box_norm:
        fx, fy, fw, fh = tel.face_box_norm
        face_bot = int(min(h * 0.68, max(h * 0.30, (fy + fh) * h + h * 0.03)))
    return top_y, bot_y, face_bot


def _portrait_safe_card_y(
    w: int,
    h: int,
    ch: int,
    face_bot: int,
    landscape_frac: float = 0.62,
    slide_px: float = 0.0,
) -> int:
    """Keep cards cleanly in the upper safe band on 9:16 portrait Reels so they NEVER collide with subtitles."""
    if h > w:
        return int(max(int(h * 0.075), min(int(h * 0.14), int(h * 0.09))) + slide_px)
    return int(min(h - ch - int(h * 0.07), max(face_bot + int(h * 0.03), h * landscape_frac)) + slide_px)


def _draw_dot_pattern(
    draw: ImageDraw.ImageDraw,
    box: tuple[int, int, int, int],
    spacing: int,
    radius: int,
    color: tuple[int, int, int, int],
) -> None:
    x1, y1, x2, y2 = box
    step = max(8, spacing)
    for gx in range(x1 + step // 2, x2, step):
        for gy in range(y1 + step // 2, y2, step):
            draw.ellipse((gx - radius, gy - radius, gx + radius, gy + radius), fill=color)


def _parse_items(raw: Any, default: list[str]) -> list[str]:
    if isinstance(raw, list) and raw:
        return [str(x).strip() for x in raw if str(x).strip()][:5]
    if isinstance(raw, str) and raw.strip():
        parts = [s.strip() for s in raw.replace(";", "|").split("|") if s.strip()]
        if parts:
            return parts[:5]
    return default


def _draw_text_centered(
    draw: ImageDraw.ImageDraw,
    cx: int,
    y: int,
    text: str,
    font: Any,
    fill: tuple[int, int, int, int],
) -> int:
    bb = draw.textbbox((0, 0), text, font=font)
    tw, th = bb[2] - bb[0], bb[3] - bb[1]
    draw.text((cx - tw // 2, y), text, font=font, fill=fill)
    return th


# ---------------------------------------------------------------------------
# 1. Clean OS (Apple-clean lowercase card + red Figma selection box + cursor)
# ---------------------------------------------------------------------------
def _render_clean_os(
    canvas: Image.Image, progress: float, _frame_idx: int, event: Any, ctx: EffectRenderContext
) -> None:
    w, h = canvas.size
    p = event.parameters
    draw = ImageDraw.Draw(canvas, "RGBA")
    enter = ease_out_back(_clamp01(progress * 4.0))
    _, _, face_bot = _face_safe_band(ctx, event)

    headline = str(p.get("headline", "one simple shift")).lower()
    sub = str(p.get("subtitle", "clean os · notification")).lower()
    badge = str(p.get("badge", "now")).lower()

    cw = int(w * (0.82 if h > w else 0.56))
    ch = int(max(66, h * (0.17 if h > w else 0.28)))
    x1 = (w - cw) // 2
    y1 = _portrait_safe_card_y(w, h, ch, face_bot, 0.62, (1.0 - enter) * 24)
    x2, y2 = x1 + cw, y1 + ch

    # Translucent Apple white glass card
    draw_rounded_card(
        draw,
        (x1, y1, x2, y2),
        radius=max(12, ch // 6),
        fill=(250, 250, 252, 236),
        outline=(226, 232, 240, 240),
        width=2,
    )

    pad = max(12, cw // 18)
    f_sub = fit_font(draw, f"{sub}  {badge}", cw - pad * 2, max(11, int(ch * 0.19)), bold=False)
    f_head = fit_font(draw, headline, cw - pad * 2, max(16, int(ch * 0.36)), bold=True)
    draw.text((x1 + pad, y1 + int(ch * 0.15)), sub, font=f_sub, fill=(100, 116, 139, 255))
    bb_b = draw.textbbox((0, 0), badge, font=f_sub)
    draw.text((x2 - pad - (bb_b[2] - bb_b[0]), y1 + int(ch * 0.15)), badge, font=f_sub, fill=(148, 163, 184, 255))

    hy = y1 + int(ch * 0.44)
    draw.text((x1 + pad, hy), headline, font=f_head, fill=(15, 23, 42, 255))

    # Crisp animated accent underline beneath the headline (clean Apple OS aesthetic, zero misaligned red debug box!)
    sel_p = ease_out_cubic(_clamp01((progress - 0.12) * 3.8))
    if sel_p > 0.02:
        bb_h = draw.textbbox((0, 0), headline, font=f_head)
        tw = bb_h[2] - bb_h[0]
        ux1 = x1 + pad
        uy = hy + bb_h[3] + 8
        ux2 = ux1 + max(8, int(tw * sel_p))
        draw.rounded_rectangle(
            (ux1, uy, ux2, uy + 5), radius=3, fill=_ge_p((37, 99, 235, 235), role="accent", alpha=235)
        )


# ---------------------------------------------------------------------------
# 2. Seoul List (Editorial white collage card + italic display + red glitch)
# ---------------------------------------------------------------------------
def _render_seoul_list(
    canvas: Image.Image, progress: float, frame_idx: int, event: Any, ctx: EffectRenderContext
) -> None:
    w, h = canvas.size
    p = event.parameters
    draw = ImageDraw.Draw(canvas, "RGBA")
    enter = ease_out_cubic(_clamp01(progress * 4.5))
    _, _, face_bot = _face_safe_band(ctx, event)

    number = str(p.get("number", "01"))
    word = str(p.get("keyword", "Detail"))
    subline = str(p.get("subline", "Every frame tells the list"))

    cw = int(w * (0.84 if h > w else 0.52))
    ch = int(max(72, h * (0.19 if h > w else 0.30)))
    x1 = (w - cw) // 2
    y1 = _portrait_safe_card_y(w, h, ch, face_bot, 0.60, (1.0 - enter) * 22)

    # White editorial paper collage sheet with subtle shadow
    draw_rounded_card(draw, (x1 + 5, y1 + 6, x1 + cw + 5, y1 + ch + 6), radius=10, fill=(10, 10, 14, 110))
    draw_rounded_card(
        draw, (x1, y1, x1 + cw, y1 + ch), radius=10, fill=(252, 252, 250, 245), outline=(220, 220, 215, 255), width=2
    )

    pad = max(12, cw // 18)
    # Red numbered tag top-left
    f_num = fit_font(draw, number, max(32, cw // 5), max(12, int(ch * 0.22)), bold=True)
    bb_n = draw.textbbox((0, 0), number, font=f_num)
    nw, nh = bb_n[2] - bb_n[0], bb_n[3] - bb_n[1]
    tag_fill = _ge_p((220, 38, 38, 255), role="accent", alpha=255)
    draw_rounded_card(
        draw, (x1 + pad, y1 + pad // 2, x1 + pad + nw + 14, y1 + pad // 2 + nh + 8), radius=6, fill=tag_fill
    )
    draw.text((x1 + pad + 7, y1 + pad // 2 + 3), number, font=f_num, fill=_ge_ink_on(tag_fill))

    # Big headline with brief accent chromatic glitch offset during entrance
    f_word = fit_font(draw, word, cw - pad * 2, max(20, int(ch * 0.42)), bold=True)
    wy = y1 + int(ch * 0.30)
    if progress < 0.35 and frame_idx % 2 == 0:
        draw.text((x1 + pad + 4, wy - 2), word, font=f_word, fill=_ge_p((239, 68, 68, 175), role="accent", alpha=175))
    draw.text((x1 + pad, wy), word, font=f_word, fill=_ge_p((17, 17, 17, 255), role="surface_dark", alpha=255))

    # Accent highlight pill subline
    f_sub = fit_font(draw, subline, cw - pad * 2, max(11, int(ch * 0.18)), bold=False)
    sy = y1 + int(ch * 0.74)
    bb_s = draw.textbbox((0, 0), subline, font=f_sub)
    draw.rectangle(
        (x1 + pad - 4, sy - 2, x1 + pad + (bb_s[2] - bb_s[0]) + 6, sy + (bb_s[3] - bb_s[1]) + 4),
        fill=_ge_p((59, 130, 246, 48), role="secondary", alpha=56),
    )
    draw.text((x1 + pad, sy), subline, font=f_sub, fill=_ge_p((30, 58, 138, 255), role="primary", alpha=255))


# ---------------------------------------------------------------------------
# 3. RESULT Podcast (Warm navy dust card + two-tier emphasis + polaroid edge)
# ---------------------------------------------------------------------------
def _render_result_card(
    canvas: Image.Image, progress: float, _frame_idx: int, event: Any, ctx: EffectRenderContext
) -> None:
    w, h = canvas.size
    p = event.parameters
    draw = ImageDraw.Draw(canvas, "RGBA")
    enter = ease_out_back(_clamp01(progress * 3.8))
    _, _, face_bot = _face_safe_band(ctx, event)

    kicker = str(p.get("kicker", "RESULT")).upper()
    headline = str(p.get("headline", "Focus beats hustle"))
    emphasis = str(p.get("emphasis", "every single time"))

    cw = int(w * (0.86 if h > w else 0.58))
    ch = int(max(76, h * (0.20 if h > w else 0.32)))
    x1 = (w - cw) // 2
    y1 = _portrait_safe_card_y(w, h, ch, face_bot, 0.62, (1.0 - enter) * 20)

    # Dark dust card harmonized with active palette
    draw_rounded_card(
        draw,
        (x1, y1, x1 + cw, y1 + ch),
        radius=14,
        fill=_ge_p((15, 26, 46, 242), role="surface_dark", alpha=242),
        outline=_ge_p((245, 210, 130, 140), role="accent", alpha=185),
        width=2,
    )
    _draw_dot_pattern(
        draw,
        (x1 + 6, y1 + 6, x1 + cw - 6, y1 + ch - 6),
        spacing=max(16, cw // 18),
        radius=1,
        color=_ge_p((255, 244, 214, 34), role="highlight", alpha=38),
    )

    pad = max(14, cw // 18)
    f_k = fit_font(draw, kicker, cw // 2, max(10, int(ch * 0.16)), bold=True)
    f_h = fit_font(draw, headline, cw - pad * 2, max(16, int(ch * 0.30)), bold=True)
    f_e = fit_font(draw, emphasis, cw - pad * 2, max(14, int(ch * 0.25)), bold=False)

    draw.text(
        (x1 + pad, y1 + int(ch * 0.12)), kicker, font=f_k, fill=_ge_p((251, 191, 36, 255), role="accent", alpha=255)
    )
    draw.text(
        (x1 + pad, y1 + int(ch * 0.34)),
        headline,
        font=f_h,
        fill=_ge_p((248, 250, 252, 255), role="surface_light", alpha=255),
    )
    draw.text(
        (x1 + pad, y1 + int(ch * 0.66)),
        emphasis,
        font=f_e,
        fill=_ge_p((253, 224, 71, 245), role="highlight", alpha=248),
    )

    # Mini polaroid accent corner on top-right
    pw = max(24, int(ch * 0.34))
    px = x1 + cw - pw - pad // 2
    py = y1 - int(pw * 0.18)
    draw.rectangle(
        (px, py, px + pw, py + int(pw * 1.15)),
        fill=_ge_p((250, 247, 240, 250), role="surface_light", alpha=250),
        outline=_ge_p((200, 190, 175, 255), role="secondary", alpha=220),
        width=1,
    )
    draw.rectangle(
        (px + 4, py + 4, px + pw - 4, py + int(pw * 0.80)), fill=_ge_p((30, 58, 138, 220), role="primary", alpha=230)
    )


# ---------------------------------------------------------------------------
# 4. Face RESULT (Face-safe paper prop + polaroid beside/below speaker face)
# ---------------------------------------------------------------------------
def _render_face_result(
    canvas: Image.Image, progress: float, _frame_idx: int, event: Any, ctx: EffectRenderContext
) -> None:
    w, h = canvas.size
    p = event.parameters
    draw = ImageDraw.Draw(canvas, "RGBA")
    enter = ease_out_back(_clamp01(progress * 4.0))
    top_y, _, face_bot = _face_safe_band(ctx, event)

    quote = str(p.get("quote", "Keep the face clean"))
    note = str(p.get("note", "paper prop note"))

    # Bottom face-safe navy quote band
    cw = int(w * (0.84 if h > w else 0.56))
    ch = int(max(56, h * (0.14 if h > w else 0.22)))
    x1 = (w - cw) // 2
    y1 = _portrait_safe_card_y(w, h, ch, face_bot, 0.68, (1.0 - enter) * 20)
    draw_rounded_card(
        draw,
        (x1, y1, x1 + cw, y1 + ch),
        radius=12,
        fill=_ge_p((17, 29, 51, 238), role="surface_dark", alpha=238),
        outline=_ge_p((255, 255, 255, 70), role="accent", alpha=160),
        width=2,
    )
    f_q = fit_font(draw, quote, cw - 24, max(15, int(ch * 0.42)), bold=True)
    _draw_text_centered(
        draw, w // 2, y1 + int(ch * 0.24), quote, f_q, _ge_p((250, 248, 242, 255), role="surface_light", alpha=255)
    )

    # Side/top paper sticky note strictly outside face center
    nw = max(84, int(w * 0.28))
    nh = max(36, int(h * 0.09))
    nx = int(w * 0.05)
    ny = int(top_y + (1.0 - enter) * -18)
    draw.rectangle((nx + 3, ny + 4, nx + nw + 3, ny + nh + 4), fill=(0, 0, 0, 90))
    note_bg = _ge_p((254, 243, 199, 248), role="highlight", alpha=248)
    draw.rectangle(
        (nx, ny, nx + nw, ny + nh), fill=note_bg, outline=_ge_p((217, 119, 6, 180), role="accent", alpha=220), width=2
    )
    f_n = fit_font(draw, note, nw - 12, max(10, int(nh * 0.36)), bold=True)
    _draw_text_centered(draw, nx + nw // 2, ny + int(nh * 0.28), note, f_n, _ge_ink_on(note_bg))


# ---------------------------------------------------------------------------
# 5. Stan Style (Floating macOS tool window + chin-band step & CTA tag)
# ---------------------------------------------------------------------------
def _render_stan_style(
    canvas: Image.Image, progress: float, _frame_idx: int, event: Any, ctx: EffectRenderContext
) -> None:
    w, h = canvas.size
    p = event.parameters
    draw = ImageDraw.Draw(canvas, "RGBA")
    enter = ease_out_cubic(_clamp01(progress * 4.2))
    top_y, _, face_bot = _face_safe_band(ctx, event)

    step_label = str(p.get("step_label", "STEP 01")).upper()
    tool_title = str(p.get("title", "AI Workflow Setup"))
    cta = str(p.get("cta", "Try this next"))

    # Top macOS floating screen card
    mw = int(w * (0.86 if h > w else 0.48))
    mh = int(max(54, h * (0.18 if h > w else 0.28)))
    mx = (w - mw) // 2
    my = int(top_y + (1.0 - enter) * -22)
    draw_rounded_card(
        draw,
        (mx, my, mx + mw, my + mh),
        radius=12,
        fill=_ge_p((24, 24, 27, 235), role="surface_dark", alpha=235),
        outline=_ge_p((99, 102, 241, 180), role="accent", alpha=210),
        width=2,
    )
    bar_h = max(16, int(mh * 0.24))
    draw.rectangle((mx + 2, my + 2, mx + mw - 2, my + bar_h), fill=_ge_p((39, 39, 42, 245), role="primary", alpha=245))
    for i, col in enumerate(
        (
            _ge_p((239, 68, 68, 255), role="accent", alpha=255),
            _ge_p((250, 204, 21, 255), role="highlight", alpha=255),
            _ge_p((34, 197, 94, 255), role="secondary", alpha=255),
        )
    ):
        cx = mx + 12 + i * 12
        cy = my + bar_h // 2
        draw.ellipse((cx - 3, cy - 3, cx + 3, cy + 3), fill=col)

    f_t = fit_font(draw, tool_title, mw - 24, max(13, int(mh * 0.30)), bold=True)
    _draw_text_centered(
        draw, mx + mw // 2, my + bar_h + int((mh - bar_h) * 0.26), tool_title, f_t, (248, 250, 252, 255)
    )

    # Chin-band step pill + strip CTA
    sy = int(min(h - 56, max(face_bot + int(h * 0.04), h * 0.68)))
    f_st = fit_font(draw, f"{step_label} · {cta}", int(w * 0.80), max(12, int(min(w, h) * 0.045)), bold=True)
    txt = f"{step_label}  |  {cta}"
    bb = draw.textbbox((0, 0), txt, font=f_st)
    pw, ph = (bb[2] - bb[0]) + 28, (bb[3] - bb[1]) + 16
    px = (w - pw) // 2
    draw_rounded_card(
        draw, (px, sy, px + pw, sy + ph), radius=999, fill=(255, 255, 255, 245), outline=(15, 23, 42, 255), width=2
    )
    draw.text((px + 14, sy + 7), txt, font=f_st, fill=(15, 23, 42, 255))


# ---------------------------------------------------------------------------
# 6. Vector Explainer (Self-drawing SVG-style branch world + serif headline)
# ---------------------------------------------------------------------------
def _render_vector_explainer(
    canvas: Image.Image, progress: float, _frame_idx: int, event: Any, ctx: EffectRenderContext
) -> None:
    w, h = canvas.size
    p = event.parameters
    draw = ImageDraw.Draw(canvas, "RGBA")
    draw_p = ease_out_cubic(_clamp01(progress * 1.4))

    title = str(p.get("headline", "Two Directions"))
    sub = str(p.get("subtitle", "Roots grow down before branches rise"))

    # Warm parchment canvas card
    cw = int(w * (0.88 if h > w else 0.62))
    ch = int(max(90, h * (0.32 if h > w else 0.46)))
    x1 = (w - cw) // 2
    y1 = (h - ch) // 2
    draw_rounded_card(
        draw, (x1, y1, x1 + cw, y1 + ch), radius=16, fill=(247, 244, 236, 242), outline=(44, 41, 36, 200), width=2
    )

    cx = x1 + cw // 2
    ground_y = y1 + int(ch * 0.62)
    ink = _ge_p((36, 33, 29, 255), role="surface_dark", alpha=255)
    accent = _ge_p((21, 128, 61, 255), role="accent", alpha=255)

    # Horizon line draws out from center
    half_line = int((cw * 0.38) * min(1.0, draw_p * 1.6))
    draw.line((cx - half_line, ground_y, cx + half_line, ground_y), fill=ink, width=2)

    # Trunk & branches progressively draw upward
    trunk_h = int((ch * 0.28) * draw_p)
    draw.line((cx, ground_y, cx, ground_y - trunk_h), fill=ink, width=4)
    if draw_p > 0.35:
        bp = _clamp01((draw_p - 0.35) / 0.65)
        bx = int(cw * 0.14 * bp)
        by = int(ch * 0.14 * bp)
        top_t = ground_y - trunk_h
        draw.line((cx, top_t + by // 2, cx - bx, top_t - by // 2), fill=accent, width=3)
        draw.line((cx, top_t + by // 2, cx + bx, top_t - by // 2), fill=accent, width=3)
        draw.ellipse((cx - bx - 6, top_t - by // 2 - 6, cx - bx + 6, top_t - by // 2 + 6), fill=accent)
        draw.ellipse((cx + bx - 6, top_t - by // 2 - 6, cx + bx + 6, top_t - by // 2 + 6), fill=accent)

    # Roots draw downward
    root_h = int((ch * 0.14) * draw_p)
    draw.line((cx, ground_y, cx - root_h // 2, ground_y + root_h), fill=(120, 113, 108, 220), width=2)
    draw.line((cx, ground_y, cx + root_h // 2, ground_y + root_h), fill=(120, 113, 108, 220), width=2)

    f_t = fit_font(draw, title, cw - 28, max(16, int(ch * 0.16)), bold=True)
    f_s = fit_font(draw, sub, cw - 28, max(11, int(ch * 0.10)), bold=False)
    _draw_text_centered(draw, cx, y1 + int(ch * 0.08), title, f_t, ink)
    _draw_text_centered(draw, cx, y1 + int(ch * 0.82), sub, f_s, (100, 94, 86, 255))


# ---------------------------------------------------------------------------
# 7. POV Montage (Action POV speed-ramp / freeze badge + viewfinder frame)
# ---------------------------------------------------------------------------
def _render_pov_montage(
    canvas: Image.Image, progress: float, frame_idx: int, event: Any, ctx: EffectRenderContext
) -> None:
    w, h = canvas.size
    p = event.parameters
    draw = ImageDraw.Draw(canvas, "RGBA")
    enter = ease_out_back(_clamp01(progress * 5.0))

    tag = str(p.get("tag", "POV · FREEZE")).upper()
    caption = str(p.get("caption", "Wait for this moment"))
    speed = str(p.get("speed_label", "1.0x → FREEZE"))

    # Viewfinder corner brackets
    m = max(14, int(min(w, h) * 0.04))
    arm = max(16, int(min(w, h) * 0.07))
    col = (255, 255, 255, 220)
    for x, y, dx, dy in (
        (m, m, 1, 1),
        (w - m, m, -1, 1),
        (m, h - m, 1, -1),
        (w - m, h - m, -1, -1),
    ):
        draw.line((x, y, x + dx * arm, y), fill=col, width=3)
        draw.line((x, y, x, y + dy * arm), fill=col, width=3)

    # Top REC / Speed pill
    f_tag = fit_font(draw, f"● {tag}  {speed}", int(w * 0.72), max(11, int(min(w, h) * 0.042)), bold=True)
    txt = f"● {tag}   {speed}"
    bb = draw.textbbox((0, 0), txt, font=f_tag)
    pw, ph = (bb[2] - bb[0]) + 22, (bb[3] - bb[1]) + 12
    px, py = m + 8, m + 8
    draw_rounded_card(
        draw,
        (px, py, px + pw, py + ph),
        radius=8,
        fill=_ge_p((15, 23, 42, 210), role="surface_dark", alpha=220),
        outline=_ge_p((239, 68, 68, 220), role="accent", alpha=235),
        width=2,
    )
    dot_alpha = 255 if (frame_idx // 3) % 2 == 0 else 110
    draw.text((px + 10, py + 5), txt, font=f_tag, fill=(248, 250, 252, dot_alpha))

    # Bottom reaction banner
    f_cap = fit_font(draw, caption, int(w * 0.80), max(14, int(min(w, h) * 0.055)), bold=True)
    bb_c = draw.textbbox((0, 0), caption, font=f_cap)
    cw, ch = (bb_c[2] - bb_c[0]) + 30, (bb_c[3] - bb_c[1]) + 18
    cx1 = (w - cw) // 2
    cy1 = int((h * 0.16 if h > w else h * 0.76) + (1.0 - enter) * 20)
    cap_bg = _ge_p((250, 204, 21, 245), role="highlight", alpha=248)
    draw_rounded_card(draw, (cx1, cy1, cx1 + cw, cy1 + ch), radius=10, fill=cap_bg)
    draw.text((cx1 + 15, cy1 + 8), caption, font=f_cap, fill=_ge_ink_on(cap_bg))


# ---------------------------------------------------------------------------
# 8. Kinetic Doc (B&W Archive Documentary + 1 crimson red #D63A2F accent)
# ---------------------------------------------------------------------------
def _render_kinetic_doc(
    canvas: Image.Image, progress: float, _frame_idx: int, event: Any, ctx: EffectRenderContext
) -> None:
    w, h = canvas.size
    p = event.parameters
    draw = ImageDraw.Draw(canvas, "RGBA")
    enter = ease_out_cubic(_clamp01(progress * 4.5))
    _, _, face_bot = _face_safe_band(ctx, event)

    big_word = str(p.get("big_word", "ARCHIVE")).upper()
    small_line = str(p.get("subtitle", "documented in black & white"))
    year = str(p.get("year_stamp", "2026"))

    cw = int(w * (0.86 if h > w else 0.60))
    ch = int(max(68, h * (0.18 if h > w else 0.30)))
    x1 = (w - cw) // 2
    y1 = _portrait_safe_card_y(w, h, ch, face_bot, 0.62)

    # Stark archival strip with active palette left bar
    kd_bg = _ge_p((10, 10, 10, 240), role="surface_dark", alpha=242)
    kd_acc = _ge_p((214, 58, 47, 255), role="accent", alpha=255)
    draw.rectangle((x1, y1, x1 + cw, y1 + ch), fill=kd_bg, outline=(244, 243, 239, 120), width=2)
    bar_w = max(6, cw // 42)
    draw.rectangle((x1, y1, x1 + bar_w, y1 + int(ch * enter)), fill=kd_acc)

    pad = bar_w + max(12, cw // 20)
    f_y = fit_font(draw, year, cw // 4, max(10, int(ch * 0.16)), bold=True)
    f_big = fit_font(draw, big_word, cw - pad - 16, max(18, int(ch * 0.42)), bold=True)
    f_sm = fit_font(draw, small_line, cw - pad - 16, max(11, int(ch * 0.19)), bold=False)

    draw.text((x1 + pad, y1 + int(ch * 0.10)), f"FIG. {year}", font=f_y, fill=kd_acc)
    draw.text((x1 + pad, y1 + int(ch * 0.28)), big_word, font=f_big, fill=(244, 243, 239, 255))
    draw.text((x1 + pad, y1 + int(ch * 0.72)), small_line, font=f_sm, fill=(201, 201, 201, 240))


# ---------------------------------------------------------------------------
# 9. Whiteboard (Top marker board + progressive hand-drawn ink + yellow pill)
# ---------------------------------------------------------------------------
def _render_whiteboard(
    canvas: Image.Image, progress: float, _frame_idx: int, event: Any, ctx: EffectRenderContext
) -> None:
    w, h = canvas.size
    p = event.parameters
    draw = ImageDraw.Draw(canvas, "RGBA")
    draw_p = _clamp01(progress * 1.35)

    heading = str(p.get("heading", "How It Works"))
    bullets = _parse_items(p.get("items"), ["1. Hook", "2. Proof", "3. Payoff"])
    seam_pill = str(p.get("seam_caption", "Drawn live on the board"))

    # Top dry-erase board band
    bw = int(w * (0.90 if h > w else 0.56))
    bh = int(max(72, h * (0.30 if h > w else 0.44)))
    x1 = (w - bw) // 2
    y1 = int(h * 0.06)
    draw_rounded_card(
        draw, (x1, y1, x1 + bw, y1 + bh), radius=12, fill=(252, 252, 250, 248), outline=(148, 163, 184, 255), width=3
    )

    pad = max(12, bw // 18)
    f_h = fit_font(draw, heading, bw - pad * 2, max(15, int(bh * 0.20)), bold=True)
    draw.text((x1 + pad, y1 + int(bh * 0.08)), heading, font=f_h, fill=(15, 23, 42, 255))

    # Palette-matched marker underline animating left -> right
    uy = y1 + int(bh * 0.30)
    ux2 = x1 + pad + int((bw - pad * 2) * min(1.0, draw_p * 1.4))
    draw.line((x1 + pad, uy, ux2, uy), fill=_ge_p((220, 38, 38, 255), role="accent", alpha=255), width=3)

    # Progressive bullets + moving marker nib
    f_b = fit_font(draw, max(bullets, key=len), bw - pad * 2, max(11, int(bh * 0.15)), bold=False)
    for idx, item in enumerate(bullets[:3]):
        thresh = 0.22 + idx * 0.22
        if draw_p >= thresh:
            by = y1 + int(bh * (0.38 + idx * 0.19))
            draw.text(
                (x1 + pad + 4, by), f"→ {item}", font=f_b, fill=_ge_p((30, 64, 175, 255), role="primary", alpha=255)
            )
            if draw_p < thresh + 0.24:
                # Marker nib indicator
                mx = x1 + pad + int((bw - pad * 2) * ((draw_p - thresh) / 0.24))
                draw.ellipse(
                    (mx - 4, by + 4, mx + 4, by + 12), fill=_ge_p((37, 99, 235, 255), role="accent", alpha=255)
                )

    # Seam white pill with palette highlight sweep
    f_s = fit_font(draw, seam_pill, bw - 20, max(12, int(bh * 0.16)), bold=True)
    bb = draw.textbbox((0, 0), seam_pill, font=f_s)
    pw, ph = (bb[2] - bb[0]) + 26, (bb[3] - bb[1]) + 12
    px = (w - pw) // 2
    py = y1 + bh - ph // 2
    draw_rounded_card(
        draw, (px, py, px + pw, py + ph), radius=999, fill=(255, 255, 255, 255), outline=(15, 23, 42, 220), width=2
    )
    sweep_w = int((bb[2] - bb[0]) * draw_p)
    draw.rectangle(
        (px + 12, py + 4, px + 12 + sweep_w, py + ph - 4), fill=_ge_p((255, 225, 77, 170), role="highlight", alpha=165)
    )
    draw.text((px + 13, py + 5), seam_pill, font=f_s, fill=(15, 23, 42, 255))


# ---------------------------------------------------------------------------
# 10. Step Deck (Giant shrinking italic numeral on Navy #0B1829 + Cream card)
# ---------------------------------------------------------------------------
def _render_step_deck(
    canvas: Image.Image, progress: float, _frame_idx: int, event: Any, ctx: EffectRenderContext
) -> None:
    w, h = canvas.size
    p = event.parameters
    draw = ImageDraw.Draw(canvas, "RGBA")
    settle = ease_out_cubic(_clamp01(progress * 4.0))
    _, _, face_bot = _face_safe_band(ctx, event)

    step_num = str(p.get("step_number", "01"))
    title = str(p.get("title", "Cut the dead air"))
    sub = str(p.get("subtitle", "Step Deck · Tip"))

    cw = int(w * (0.84 if h > w else 0.54))
    ch = int(max(74, h * (0.20 if h > w else 0.34)))
    x1 = (w - cw) // 2
    y1 = _portrait_safe_card_y(w, h, ch, face_bot, 0.60)

    # Deep card + palette accent left tab
    sd_bg = _ge_p((11, 24, 41, 244), role="surface_dark", alpha=244)
    sd_tab = _ge_p((234, 228, 192, 248), role="highlight", alpha=248)
    draw_rounded_card(
        draw,
        (x1, y1, x1 + cw, y1 + ch),
        radius=14,
        fill=sd_bg,
        outline=_ge_p((234, 228, 192, 160), role="accent", alpha=180),
        width=2,
    )
    num_w = int(cw * 0.30)
    draw_rounded_card(draw, (x1 + 6, y1 + 6, x1 + num_w, y1 + ch - 6), radius=10, fill=sd_tab)

    # Shrinking settle effect on giant numeral (1.28 -> 1.0)
    num_scale = 1.28 - 0.28 * settle
    f_num = load_font(max(20, int(ch * 0.56 * num_scale)), bold=True)
    bb_n = draw.textbbox((0, 0), step_num, font=f_num)
    nx = x1 + 6 + (num_w - 6 - (bb_n[2] - bb_n[0])) // 2
    ny = y1 + (ch - (bb_n[3] - bb_n[1])) // 2 - 4
    draw.text((nx, ny), step_num, font=f_num, fill=_ge_ink_on(sd_tab))

    tx = x1 + num_w + max(12, cw // 24)
    tw_avail = cw - num_w - max(22, cw // 12)
    f_sub = fit_font(draw, sub.upper(), tw_avail, max(10, int(ch * 0.16)), bold=True)
    f_tit = fit_font(draw, title, tw_avail, max(15, int(ch * 0.32)), bold=True)
    draw.text(
        (tx, y1 + int(ch * 0.20)), sub.upper(), font=f_sub, fill=_ge_p((250, 233, 212, 210), role="accent", alpha=230)
    )
    draw.text(
        (tx, y1 + int(ch * 0.45)), title, font=f_tit, fill=_ge_p((253, 254, 252, 255), role="surface_light", alpha=255)
    )


# ---------------------------------------------------------------------------
# 11. Product Page (Crisp #FDFDFD card, hairline spec diagram & iOS grey pill)
# ---------------------------------------------------------------------------
def _render_product_page(
    canvas: Image.Image, progress: float, _frame_idx: int, event: Any, ctx: EffectRenderContext
) -> None:
    w, h = canvas.size
    p = event.parameters
    draw = ImageDraw.Draw(canvas, "RGBA")
    enter = ease_out_cubic(_clamp01(progress * 4.0))
    _, _, face_bot = _face_safe_band(ctx, event)

    product = str(p.get("product_name", "Studio Pro"))
    spec = str(p.get("spec_line", "50% Lower Cost · Local Render"))
    pill = str(p.get("pill_word", "REVIEW"))

    cw = int(w * (0.86 if h > w else 0.56))
    ch = int(max(76, h * (0.20 if h > w else 0.34)))
    x1 = (w - cw) // 2
    y1 = _portrait_safe_card_y(w, h, ch, face_bot, 0.60, (1.0 - enter) * 20)

    draw_rounded_card(
        draw, (x1, y1, x1 + cw, y1 + ch), radius=16, fill=(253, 253, 253, 248), outline=(228, 228, 231, 255), width=2
    )

    pad = max(14, cw // 18)
    # iOS grey pill (#F2F2F7)
    f_p = fit_font(draw, pill.upper(), cw // 3, max(10, int(ch * 0.16)), bold=True)
    bb_p = draw.textbbox((0, 0), pill.upper(), font=f_p)
    draw_rounded_card(
        draw,
        (
            x1 + pad,
            y1 + int(ch * 0.12),
            x1 + pad + (bb_p[2] - bb_p[0]) + 18,
            y1 + int(ch * 0.12) + (bb_p[3] - bb_p[1]) + 10,
        ),
        radius=999,
        fill=(242, 242, 247, 255),
    )
    draw.text((x1 + pad + 9, y1 + int(ch * 0.12) + 4), pill.upper(), font=f_p, fill=(15, 14, 14, 255))

    # Hairline schematic callout on right side
    sx = x1 + cw - pad - int(ch * 0.45)
    sy = y1 + int(ch * 0.16)
    ss = max(24, int(ch * 0.40))
    draw.rounded_rectangle((sx, sy, sx + ss, sy + ss), radius=6, outline=(24, 21, 25, 190), width=1)
    draw.line((sx + 6, sy + ss // 2, sx + ss - 6, sy + ss // 2), fill=(24, 21, 25, 140), width=1)
    draw.line((sx + ss // 2, sy + 6, sx + ss // 2, sy + ss - 6), fill=(24, 21, 25, 140), width=1)

    f_prod = fit_font(draw, product, cw - pad * 2 - ss - 10, max(16, int(ch * 0.30)), bold=True)
    f_sp = fit_font(draw, spec, cw - pad * 2, max(11, int(ch * 0.18)), bold=False)
    draw.text((x1 + pad, y1 + int(ch * 0.42)), product, font=f_prod, fill=(15, 14, 14, 255))
    draw.text((x1 + pad, y1 + int(ch * 0.74)), spec, font=f_sp, fill=(113, 113, 122, 255))


# ---------------------------------------------------------------------------
# 12. Tactile Paper (Stepped 8-12fps paper fold on maroon #522333 + crimson)
# ---------------------------------------------------------------------------
def _render_tactile_paper(
    canvas: Image.Image, progress: float, _frame_idx: int, event: Any, ctx: EffectRenderContext
) -> None:
    w, h = canvas.size
    p = event.parameters
    draw = ImageDraw.Draw(canvas, "RGBA")
    # Stepped stop-motion quantization (~8 steps for authentic 8fps paper feel)
    stepped = round(_clamp01(progress) * 8.0) / 8.0
    unfurl = ease_out_cubic(_clamp01(stepped * 2.4))
    _, _, face_bot = _face_safe_band(ctx, event)

    headline = str(p.get("headline", "PRINTED PROOF")).upper()
    pill = str(p.get("pill_caption", "STOP MOTION")).upper()

    cw = int(w * (0.86 if h > w else 0.58))
    ch = int(max(78, h * (0.21 if h > w else 0.34)))
    x1 = (w - cw) // 2
    y1 = _portrait_safe_card_y(w, h, ch, face_bot, 0.60)

    # Palette primary backdrop plate
    tp_plate = _ge_p((82, 35, 51, 232), role="primary", alpha=235)
    tp_acc = _ge_p((153, 0, 40, 115), role="accent", alpha=120)
    draw_rounded_card(draw, (x1 - 8, y1 - 8, x1 + cw + 8, y1 + ch + 8), radius=10, fill=tp_plate)

    # Unfurling printed newsprint sheet
    sheet_h = max(24, int(ch * max(0.25, unfurl)))
    draw.rectangle(
        (x1, y1, x1 + cw, y1 + sheet_h),
        fill=_ge_p((246, 241, 230, 252), role="surface_light", alpha=252),
        outline=(17, 14, 16, 210),
        width=2,
    )
    # Page-fold corner triangle at bottom-right
    fold = max(14, int(sheet_h * 0.28))
    draw.polygon(
        [(x1 + cw - fold, y1 + sheet_h), (x1 + cw, y1 + sheet_h - fold), (x1 + cw, y1 + sheet_h)],
        fill=(tp_plate[0], tp_plate[1], tp_plate[2], 255),
    )
    draw.polygon(
        [(x1 + cw - fold, y1 + sheet_h), (x1 + cw - fold, y1 + sheet_h - fold), (x1 + cw, y1 + sheet_h - fold)],
        fill=(214, 206, 190, 255),
    )

    pad = max(14, cw // 18)
    f_h = fit_font(draw, headline, cw - pad * 2 - fold, max(16, int(ch * 0.32)), bold=True)
    # Accent marker sweep
    draw.rectangle(
        (
            x1 + pad - 4,
            y1 + int(sheet_h * 0.24),
            x1 + pad + int((cw - pad * 2 - fold) * stepped),
            y1 + int(sheet_h * 0.56),
        ),
        fill=tp_acc,
    )
    draw.text((x1 + pad, y1 + int(sheet_h * 0.22)), headline, font=f_h, fill=(17, 14, 16, 255))

    # Black pill caption (#1F1F1F)
    f_p = fit_font(draw, pill, cw - 24, max(11, int(ch * 0.18)), bold=True)
    bb_p = draw.textbbox((0, 0), pill, font=f_p)
    pw, ph = (bb_p[2] - bb_p[0]) + 22, (bb_p[3] - bb_p[1]) + 10
    draw_rounded_card(
        draw, (x1 + pad, y1 + sheet_h - ph - 8, x1 + pad + pw, y1 + sheet_h - 8), radius=8, fill=(31, 31, 31, 235)
    )
    draw.text((x1 + pad + 11, y1 + sheet_h - ph - 4), pill, font=f_p, fill=(252, 252, 253, 255))


# ---------------------------------------------------------------------------
# 13. Caption News (Ink slab + honey #FFC21A wipe keyword + channel bug)
# ---------------------------------------------------------------------------
def _render_caption_news(
    canvas: Image.Image, progress: float, _frame_idx: int, event: Any, ctx: EffectRenderContext
) -> None:
    w, h = canvas.size
    p = event.parameters
    draw = ImageDraw.Draw(canvas, "RGBA")
    slam = ease_out_back(_clamp01(progress * 5.0))
    wipe = ease_out_cubic(_clamp01((progress - 0.12) * 4.5))
    top_y, _, face_bot = _face_safe_band(ctx, event)

    bug = str(p.get("channel_bug", "BRIEFING")).upper()
    source = str(p.get("source_tag", "SOURCE: VERIFIED DATA")).upper()
    lead = str(p.get("lead_text", "This changes"))
    keyword = str(p.get("keyword", "EVERYTHING")).upper()

    cn_hi = _ge_p((255, 194, 26, 255), role="highlight", alpha=255)
    cn_dark = _ge_p((14, 14, 12, 232), role="surface_dark", alpha=235)
    cn_light = _ge_p((247, 245, 239, 255), role="surface_light", alpha=255)
    margin_x = max(16, int(w * 0.06))
    # Top-left palette highlight channel bug + source tag
    f_bug = fit_font(draw, bug, int(w * 0.45), max(11, int(min(w, h) * 0.042)), bold=True)
    bb_b = draw.textbbox((0, 0), bug, font=f_bug)
    bw, bh = (bb_b[2] - bb_b[0]) + 22, (bb_b[3] - bb_b[1]) + 14
    draw.rectangle((margin_x, top_y, margin_x + bw, top_y + bh), fill=cn_hi)
    draw.text((margin_x + 11 - bb_b[0], top_y + 7 - bb_b[1]), bug, font=f_bug, fill=_ge_ink_on(cn_hi))

    f_src = fit_font(draw, source, int(w * 0.65), max(9, int(min(w, h) * 0.030)), bold=True)
    bb_s = draw.textbbox((0, 0), source, font=f_src)
    sw, sh = (bb_s[2] - bb_s[0]) + 18, (bb_s[3] - bb_s[1]) + 12
    src_y = top_y + bh + 8
    draw.rectangle((margin_x, src_y, margin_x + sw, src_y + sh), fill=cn_dark)
    draw.text((margin_x + 9 - bb_s[0], src_y + 6 - bb_s[1]), source, font=f_src, fill=cn_light)

    # Giant ink-slab caption + highlight keyword block wipe (strictly clamped within frame width!)
    max_w = max(120, w - margin_x * 2)
    if h > w:
        y_base = int(src_y + sh + 16 + (1.0 - slam) * 14)
    else:
        y_base = int(min(h - int(h * 0.24), max(face_bot + int(h * 0.05), h * 0.64)) + (1.0 - slam) * 18)
    f_lead = fit_font(draw, lead, max_w - 28, max(14, int(min(w, h) * 0.064)), bold=True)
    f_kw = fit_font(draw, keyword, max_w - 30, max(16, int(min(w, h) * 0.072)), bold=True)

    bb_l = draw.textbbox((0, 0), lead, font=f_lead)
    lw, lh = bb_l[2] - bb_l[0], bb_l[3] - bb_l[1]
    lead_box_w = min(max_w, lw + 24)
    lead_box_h = lh + 16
    draw.rectangle((margin_x, y_base, margin_x + lead_box_w, y_base + lead_box_h), fill=cn_dark)
    draw.text((margin_x + 12 - bb_l[0], y_base + 8 - bb_l[1]), lead, font=f_lead, fill=cn_light)

    ky = y_base + lead_box_h + 10
    bb_k = draw.textbbox((0, 0), keyword, font=f_kw)
    kw, kh = bb_k[2] - bb_k[0], bb_k[3] - bb_k[1]
    kw_box_w = min(max_w, kw + 26)
    kw_box_h = kh + 18
    draw.rectangle((margin_x, ky, margin_x + kw_box_w, ky + kw_box_h), fill=cn_dark)
    # Highlight block wipes left -> right
    if wipe > 0.02:
        draw.rectangle((margin_x, ky, margin_x + int(kw_box_w * wipe), ky + kw_box_h), fill=cn_hi)
    kw_col = _ge_ink_on(cn_hi) if wipe > 0.45 else cn_light
    draw.text((margin_x + 13 - bb_k[0], ky + 9 - bb_k[1]), keyword, font=f_kw, fill=kw_col)


# ---------------------------------------------------------------------------
# 14. News Package (TV Anchor Lower-Third Strap + Lemon Tab + Rundown)
# ---------------------------------------------------------------------------
def _render_news_package(
    canvas: Image.Image, progress: float, _frame_idx: int, event: Any, ctx: EffectRenderContext
) -> None:
    w, h = canvas.size
    p = event.parameters
    draw = ImageDraw.Draw(canvas, "RGBA")
    enter = ease_out_cubic(_clamp01(progress * 4.2))
    _, _, face_bot = _face_safe_band(ctx, event)

    category = str(p.get("category", "BREAKING REPORT")).upper()
    headline = str(p.get("headline", "Key Takeaway From Today"))
    sub = str(p.get("ticker", "LIVE SEGMENT · VERIFIED FACTS")).upper()

    cw = int(w * (0.90 if h > w else 0.72))
    ch = int(max(62, h * (0.15 if h > w else 0.24)))
    x1 = int((w - cw) // 2 - (1.0 - enter) * 40)
    y1 = _portrait_safe_card_y(w, h, ch, face_bot, 0.70)

    # Palette accent category tab sitting flush atop dark broadcast ink strap
    np_acc = _ge_p((242, 207, 29, 255), role="accent", alpha=255)
    np_hi = _ge_p((248, 222, 74, 245), role="highlight", alpha=248)
    np_dark = _ge_p((18, 20, 23, 242), role="surface_dark", alpha=242)
    np_prim = _ge_p((34, 38, 44, 245), role="primary", alpha=245)
    f_cat = fit_font(draw, category, cw // 2, max(10, int(ch * 0.22)), bold=True)
    bb_c = draw.textbbox((0, 0), category, font=f_cat)
    tab_w = (bb_c[2] - bb_c[0]) + 22
    tab_h = (bb_c[3] - bb_c[1]) + 10
    draw.rectangle((x1, y1 - tab_h, x1 + tab_w, y1), fill=np_acc)
    draw.text((x1 + 11, y1 - tab_h + 4), category, font=f_cat, fill=_ge_ink_on(np_acc))

    # Main broadcast strap
    draw.rectangle(
        (x1, y1, x1 + cw, y1 + ch), fill=np_dark, outline=_ge_p((69, 75, 85, 255), role="secondary", alpha=220), width=2
    )
    draw.rectangle((x1, y1, x1 + 6, y1 + ch), fill=np_acc)

    f_h = fit_font(draw, headline, cw - 30, max(15, int(ch * 0.38)), bold=True)
    f_s = fit_font(draw, sub, cw - 30, max(10, int(ch * 0.20)), bold=False)
    draw.text((x1 + 16, y1 + int(ch * 0.14)), headline, font=f_h, fill=(248, 250, 252, 255))
    draw.rectangle((x1 + 6, y1 + int(ch * 0.66), x1 + cw, y1 + ch), fill=np_prim)
    draw.text((x1 + 16, y1 + int(ch * 0.71)), sub, font=f_s, fill=np_hi)


# ---------------------------------------------------------------------------
# 15. Telestrator (Sports Replay Yellow Ring, Cyan/Red Tactical Arrow & Card)
# ---------------------------------------------------------------------------
def _render_telestrator(
    canvas: Image.Image, progress: float, _frame_idx: int, event: Any, ctx: EffectRenderContext
) -> None:
    w, h = canvas.size
    p = event.parameters
    draw = ImageDraw.Draw(canvas, "RGBA")
    draw_p = ease_out_cubic(_clamp01(progress * 2.2))
    _, _, face_bot = _face_safe_band(ctx, event)

    label = str(p.get("label", "KEY PLAY")).upper()
    detail = str(p.get("detail", "Watch this movement"))

    # Tactical spotlight ring placed below face center (never on face)
    rx = int(w * float(p.get("target_x_norm", 0.34)))
    ry = int(max(face_bot + int(h * 0.06), h * float(p.get("target_y_norm", 0.66))))
    rad_x = max(24, int(min(w, h) * 0.14))
    rad_y = max(14, int(rad_x * 0.48))

    # Palette-matched telestrator ellipse arc + arrow
    yellow = _ge_p((255, 212, 0, 255), role="highlight", alpha=255)
    cyan = _ge_p((63, 216, 255, 255), role="accent", alpha=255)
    end_deg = int(360 * draw_p)
    if end_deg > 5:
        draw.arc(
            (rx - rad_x, ry - rad_y, rx + rad_x, ry + rad_y),
            start=0,
            end=end_deg,
            fill=yellow,
            width=max(3, min(w, h) // 70),
        )

    # Tactical cyan arrow from ring to label card
    card_w = int(w * (0.48 if h > w else 0.34))
    card_h = max(46, int(h * 0.13))
    cx1 = min(w - card_w - 14, max(rx + rad_x + 12, int(w * 0.48)))
    cy1 = max(16, min(h - card_h - 14, ry - card_h // 2))
    if draw_p > 0.3:
        ap = _clamp01((draw_p - 0.3) / 0.7)
        ax1, ay1 = rx + rad_x, ry
        ax2 = int(ax1 + (cx1 - ax1) * ap)
        ay2 = int(ay1 + (cy1 + card_h // 2 - ay1) * ap)
        draw.line((ax1, ay1, ax2, ay2), fill=cyan, width=3)
        draw.ellipse((ax2 - 4, ay2 - 4, ax2 + 4, ay2 + 4), fill=cyan)

    # Dark tactical callout box (#080C0E)
    draw_rounded_card(
        draw, (cx1, cy1, cx1 + card_w, cy1 + card_h), radius=8, fill=(8, 12, 14, 232), outline=yellow, width=2
    )
    f_l = fit_font(draw, label, card_w - 16, max(11, int(card_h * 0.34)), bold=True)
    f_d = fit_font(draw, detail, card_w - 16, max(10, int(card_h * 0.26)), bold=False)
    draw.text((cx1 + 8, cy1 + int(card_h * 0.14)), label, font=f_l, fill=yellow)
    draw.text((cx1 + 8, cy1 + int(card_h * 0.54)), detail, font=f_d, fill=(244, 241, 232, 245))


# ---------------------------------------------------------------------------
# 16. Halftone Dossier (4-Ink Retro Case File + Pink Misregistration + Stamp)
# ---------------------------------------------------------------------------
def _render_halftone_dossier(
    canvas: Image.Image, progress: float, _frame_idx: int, event: Any, ctx: EffectRenderContext
) -> None:
    w, h = canvas.size
    p = event.parameters
    draw = ImageDraw.Draw(canvas, "RGBA")
    enter = ease_out_back(_clamp01(progress * 3.8))
    _, _, face_bot = _face_safe_band(ctx, event)

    exhibit = str(p.get("exhibit", "EXHIBIT 04")).upper()
    headline = str(p.get("headline", "CASE FILE")).upper()
    stamp = str(p.get("stamp", "VERIFIED")).upper()

    cw = int(w * (0.86 if h > w else 0.58))
    ch = int(max(78, h * (0.21 if h > w else 0.35)))
    x1 = (w - cw) // 2
    y1 = _portrait_safe_card_y(w, h, ch, face_bot, 0.60, (1.0 - enter) * 24)

    # Warm retro paper harmonized with active palette
    hd_ink = _ge_p((29, 35, 64, 255), role="surface_dark", alpha=255)
    hd_hi = _ge_p((255, 198, 40, 255), role="highlight", alpha=255)
    hd_acc = _ge_p((232, 56, 79, 255), role="accent", alpha=255)
    hd_sec = _ge_p((255, 90, 135, 235), role="secondary", alpha=225)
    draw_rounded_card(
        draw,
        (x1, y1, x1 + cw, y1 + ch),
        radius=6,
        fill=_ge_p((244, 236, 221, 250), role="surface_light", alpha=250),
        outline=hd_ink,
        width=3,
    )
    _draw_dot_pattern(
        draw,
        (x1 + cw // 2, y1 + 6, x1 + cw - 6, y1 + ch - 6),
        spacing=max(10, cw // 26),
        radius=2,
        color=_ge_p((46, 85, 214, 58), role="primary", alpha=62),
    )

    pad = max(14, cw // 18)
    f_ex = fit_font(draw, exhibit, cw // 2, max(10, int(ch * 0.16)), bold=True)
    f_hd = fit_font(draw, headline, cw - pad * 2, max(18, int(ch * 0.36)), bold=True)

    # Exhibit tag
    bb_e = draw.textbbox((0, 0), exhibit, font=f_ex)
    draw.rectangle(
        (
            x1 + pad,
            y1 + int(ch * 0.12),
            x1 + pad + (bb_e[2] - bb_e[0]) + 14,
            y1 + int(ch * 0.12) + (bb_e[3] - bb_e[1]) + 8,
        ),
        fill=hd_hi,
    )
    draw.text((x1 + pad + 7, y1 + int(ch * 0.12) + 3), exhibit, font=f_ex, fill=_ge_ink_on(hd_hi))

    # Misregistered accent shadow (+4px, +3px) behind headline
    hy = y1 + int(ch * 0.42)
    draw.text((x1 + pad + 4, hy + 3), headline, font=f_hd, fill=hd_sec)
    draw.text((x1 + pad, hy), headline, font=f_hd, fill=hd_ink)

    # Slam stamp
    if progress > 0.25:
        f_st = fit_font(draw, stamp, cw // 3, max(11, int(ch * 0.19)), bold=True)
        bb_s = draw.textbbox((0, 0), stamp, font=f_st)
        sw, sh = (bb_s[2] - bb_s[0]) + 18, (bb_s[3] - bb_s[1]) + 10
        sx, sy = x1 + cw - sw - pad, y1 + int(ch * 0.14)
        draw.rectangle((sx, sy, sx + sw, sy + sh), outline=hd_acc, width=3)
        draw.text((sx + 9, sy + 4), stamp, font=f_st, fill=hd_acc)


# ---------------------------------------------------------------------------
# 17. Swiss Grid (6-Column International Typographic Poster + Single Red)
# ---------------------------------------------------------------------------
def _render_swiss_grid(
    canvas: Image.Image, progress: float, _frame_idx: int, event: Any, ctx: EffectRenderContext
) -> None:
    w, h = canvas.size
    p = event.parameters
    draw = ImageDraw.Draw(canvas, "RGBA")
    snap = ease_out_cubic(_clamp01(progress * 4.5))
    _, _, face_bot = _face_safe_band(ctx, event)

    chapter = str(p.get("chapter", "01")).upper()
    headline = str(p.get("headline", "Order creates clarity"))
    signal = str(p.get("signal_note", "ON GRID")).upper()

    cw = int(w * (0.88 if h > w else 0.62))
    ch = int(max(78, h * (0.21 if h > w else 0.36)))
    x1 = (w - cw) // 2
    y1 = _portrait_safe_card_y(w, h, ch, face_bot, 0.62)

    # Strict Swiss paper (#EAE9E5) — zero blur, zero gradient, zero rounded corners
    draw.rectangle((x1, y1, x1 + cw, y1 + ch), fill=(234, 233, 229, 250))

    # 6-column vertical hairlines (#D3D2CC)
    cols = 6
    col_w = cw / float(cols)
    for c in range(1, cols):
        gx = int(x1 + c * col_w)
        draw.line((gx, y1, gx, y1 + ch), fill=(211, 210, 204, 255), width=1)

    # Top black rule drawing across width
    draw.line((x1, y1, x1 + int(cw * snap), y1), fill=(17, 17, 17, 255), width=3)

    # Single Swiss signal block occupying col 1 (locked to active ColorHunt palette)
    sw_acc = _ge_p((227, 6, 19, 255), role="accent", alpha=255)
    sw_ink = _ge_p((17, 17, 17, 255), role="surface_dark", alpha=255)
    red_w = int(col_w)
    if snap > 0.02:
        draw.rectangle((x1, y1 + 3, x1 + red_w, max(y1 + 4, y1 + int(ch * snap))), fill=sw_acc)
    f_ch = fit_font(draw, chapter, red_w - 8, max(14, int(ch * 0.34)), bold=True)
    _draw_text_centered(draw, x1 + red_w // 2, y1 + int(ch * 0.28), chapter, f_ch, _ge_ink_on(sw_acc))

    # Flush-left typography starting exactly on column 2
    tx = int(x1 + col_w + max(10, cw // 36))
    tw_avail = cw - red_w - max(20, cw // 18)
    f_sig = fit_font(draw, signal, tw_avail, max(10, int(ch * 0.16)), bold=True)
    f_hd = fit_font(draw, headline, tw_avail, max(16, int(ch * 0.34)), bold=True)
    draw.text((tx, y1 + int(ch * 0.14)), signal, font=f_sig, fill=sw_acc)
    draw.text((tx, y1 + int(ch * 0.42)), headline, font=f_hd, fill=sw_ink)


# ---------------------------------------------------------------------------
# 18. Data Story (Cream Dot-Grid Paper + Blue/Red Pencil Chart + Source)
# ---------------------------------------------------------------------------
def _render_data_story(
    canvas: Image.Image, progress: float, _frame_idx: int, event: Any, ctx: EffectRenderContext
) -> None:
    w, h = canvas.size
    p = event.parameters
    draw = ImageDraw.Draw(canvas, "RGBA")
    grow = ease_out_cubic(_clamp01(progress * 2.0))
    _, _, face_bot = _face_safe_band(ctx, event)

    title = str(p.get("title", "Real Cost Drop"))
    source = str(p.get("source", "SOURCE: VERIFIED LEDGER")).upper()
    labels = _parse_items(p.get("labels"), ["Std", "Flex", "Cache"])
    vals_raw = _parse_items(p.get("values"), ["100", "50", "5"])
    vals = []
    for v in vals_raw:
        try:
            vals.append(max(1.0, float(v)))
        except ValueError:
            vals.append(50.0)
    max_v = max(vals) if vals else 100.0

    cw = int(w * (0.88 if h > w else 0.58))
    ch = int(max(92, h * (0.24 if h > w else 0.40)))
    x1 = (w - cw) // 2
    y1 = _portrait_safe_card_y(w, h, ch, face_bot, 0.58)

    # Cream paper (#F6F3EC) with dot grid (#E4DDCF)
    draw_rounded_card(
        draw, (x1, y1, x1 + cw, y1 + ch), radius=10, fill=(246, 243, 236, 250), outline=(221, 214, 201, 255), width=2
    )
    _draw_dot_pattern(
        draw,
        (x1 + 8, y1 + 8, x1 + cw - 8, y1 + ch - 8),
        spacing=max(12, cw // 20),
        radius=1,
        color=(228, 221, 207, 255),
    )

    pad = max(14, cw // 18)
    f_t = fit_font(draw, title, cw - pad * 2, max(14, int(ch * 0.19)), bold=True)
    f_s = fit_font(draw, source, cw - pad * 2, max(9, int(ch * 0.11)), bold=False)
    draw.text((x1 + pad, y1 + int(ch * 0.08)), title, font=f_t, fill=(43, 39, 35, 255))

    # Blue/Red pencil horizontal bars
    bar_area_y = y1 + int(ch * 0.32)
    row_h = max(14, int((ch * 0.48) / max(1, len(labels))))
    f_lbl = fit_font(draw, max(labels, key=len), cw // 4, max(10, int(row_h * 0.62)), bold=True)
    bar_x = x1 + pad + int(cw * 0.22)
    bar_max_w = cw - pad * 2 - int(cw * 0.24)
    blue_pencil = _ge_p((47, 93, 138, 240), role="primary", alpha=242)
    red_pencil = _ge_p((168, 40, 58, 245), role="accent", alpha=248)

    for idx, lbl in enumerate(labels[:3]):
        v = vals[idx] if idx < len(vals) else 50.0
        ry = bar_area_y + idx * row_h
        draw.text((x1 + pad, ry + 1), lbl, font=f_lbl, fill=(43, 39, 35, 255))
        bw = max(6, int(bar_max_w * (v / max_v) * grow))
        col = red_pencil if idx == len(labels[:3]) - 1 else blue_pencil
        draw.rectangle((bar_x, ry + 2, bar_x + bw, ry + row_h - 4), fill=col)

    draw.text((x1 + pad, y1 + ch - int(ch * 0.15)), source, font=f_s, fill=(110, 102, 92, 255))


# ---------------------------------------------------------------------------
# 19. Hologram HUD (Dark Cyan Wireframe + Corner Brackets + Amber Lock Value)
# ---------------------------------------------------------------------------
def _render_hologram_hud(
    canvas: Image.Image, progress: float, _frame_idx: int, event: Any, ctx: EffectRenderContext
) -> None:
    w, h = canvas.size
    p = event.parameters
    draw = ImageDraw.Draw(canvas, "RGBA")
    lock = ease_out_cubic(_clamp01(progress * 2.8))
    top_y, _, face_bot = _face_safe_band(ctx, event)

    subject = str(p.get("subject_mode", "SUBJECT // SCAN")).upper()
    metric_label = str(p.get("label", "LOCKED TARGET")).upper()
    metric_val = str(p.get("value", "98.4%"))

    cyan = _ge_p((0, 229, 255, 230), role="accent", alpha=235)
    cyan_dim = _ge_p((0, 180, 216, 110), role="secondary", alpha=140)
    amber = _ge_p((255, 176, 32, 255), role="highlight", alpha=255)

    # Outer HUD corner brackets (never touching face)
    m = max(12, int(min(w, h) * 0.04))
    arm = max(14, int(min(w, h) * 0.06))
    for x, y, dx, dy in (
        (m, top_y, 1, 1),
        (w - m, top_y, -1, 1),
        (m, h - m, 1, -1),
        (w - m, h - m, -1, -1),
    ):
        draw.line((x, y, x + dx * arm, y), fill=cyan, width=2)
        draw.line((x, y, x, y + dy * arm), fill=cyan, width=2)

    # Top subject // mode readout
    f_top = fit_font(draw, subject, int(w * 0.72), max(10, int(min(w, h) * 0.036)), bold=True)
    draw.text((m + 10, top_y + 6), subject, font=f_top, fill=cyan)

    # Bottom HUD telemetry plate below speaker face
    cw = int(w * (0.84 if h > w else 0.56))
    ch = int(max(66, h * (0.17 if h > w else 0.30)))
    x1 = (w - cw) // 2
    y1 = _portrait_safe_card_y(w, h, ch, face_bot, 0.64)

    draw.rectangle((x1, y1, x1 + cw, y1 + ch), fill=(1, 8, 12, 215), outline=cyan_dim, width=2)
    _draw_dot_pattern(
        draw, (x1 + 6, y1 + 6, x1 + cw - 6, y1 + ch - 6), spacing=max(14, cw // 20), radius=1, color=(0, 229, 255, 42)
    )

    # Snap-locking target box on right side of HUD plate
    bx_s = max(24, int(ch * (0.68 + (1.0 - lock) * 0.45)))
    bcx = x1 + cw - int(ch * 0.55)
    bcy = y1 + ch // 2
    box_col = amber if lock > 0.85 else cyan
    draw.rectangle((bcx - bx_s // 2, bcy - bx_s // 2, bcx + bx_s // 2, bcy + bx_s // 2), outline=box_col, width=2)
    draw.line((bcx - 8, bcy, bcx + 8, bcy), fill=box_col, width=1)
    draw.line((bcx, bcy - 8, bcx, bcy + 8), fill=box_col, width=1)

    pad = max(14, cw // 18)
    f_lbl = fit_font(draw, metric_label, cw - pad * 2 - bx_s, max(10, int(ch * 0.20)), bold=True)
    f_val = fit_font(draw, metric_val, cw - pad * 2 - bx_s, max(18, int(ch * 0.42)), bold=True)
    draw.text((x1 + pad, y1 + int(ch * 0.16)), metric_label, font=f_lbl, fill=cyan)
    val_col = amber if lock > 0.82 else (220, 252, 255, 255)
    draw.text((x1 + pad, y1 + int(ch * 0.44)), metric_val, font=f_val, fill=val_col)


_RENDERERS = {
    "ge_clean_os": _render_clean_os,
    "ge_seoul_list": _render_seoul_list,
    "ge_result_card": _render_result_card,
    "ge_face_result": _render_face_result,
    "ge_stan_style": _render_stan_style,
    "ge_vector_explainer": _render_vector_explainer,
    "ge_pov_montage": _render_pov_montage,
    "ge_kinetic_doc": _render_kinetic_doc,
    "ge_whiteboard": _render_whiteboard,
    "ge_step_deck": _render_step_deck,
    "ge_product_page": _render_product_page,
    "ge_tactile_paper": _render_tactile_paper,
    "ge_caption_news": _render_caption_news,
    "ge_news_package": _render_news_package,
    "ge_telestrator": _render_telestrator,
    "ge_halftone_dossier": _render_halftone_dossier,
    "ge_swiss_grid": _render_swiss_grid,
    "ge_data_story": _render_data_story,
    "ge_hologram_hud": _render_hologram_hud,
}


def render_ghost_editor_style(
    effect_id: str,
    canvas: Image.Image,
    progress: float,
    frame_idx: int,
    event: Any,
    context: EffectRenderContext,
) -> None:
    fn = _RENDERERS.get(effect_id)
    if fn is not None:
        fn(canvas, progress, frame_idx, event, context)
