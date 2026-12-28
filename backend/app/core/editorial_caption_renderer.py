"""Stylish Multi-Font & Colorful Important-Word Highlighting Caption & Lower-Third Renderers.

Supports 5 editable caption preset styles:
1. `glass_editorial`: Frosted blurred glass + Script lead-in + Glowing Colored Hero Word + Light Sans trail.
2. `colorful_pop_pills`: Multi-color vibrant rounded highlight badges on important words & numbers.
3. `serif_starburst`: Bold Sans + Warm Coral/Gold Italic Serif hero keyword + animated 8-spoke starburst `✳`.
4. `neon_glow`: Floating condensed display words with intense colorful neon outer bloom on important words.
5. `classic_pill`: Clean frosted karaoke pill with active word highlight.
"""

from __future__ import annotations

import colorsys
import math
from typing import Any

from PIL import Image, ImageDraw, ImageFilter

from app.core.caption_curator import clean_english_word_spelling, sanitize_onscreen_text
from app.core.design_tokens import (
    PALETTE_ROTATION_ORDER,
    pick_hero_and_secondary_indices,
    resolve_palette,
)
from app.core.render_primitives import (
    EffectRenderContext,
    draw_frosted_glass_pill,
    draw_gradient_glow_text,
    ease_out_back,
    fit_styled_font,
    hex_to_rgba,
    load_styled_font,
)
from app.core.video_theme_extractor import text_color_on_rgb
from app.core.video_theme_packs import (
    VideoThemePack,
    detect_video_theme_pack,
    get_theme_pack,
    pick_important_word_indices,
)


def _draw_starburst_8(
    draw: ImageDraw.ImageDraw,
    cx: int,
    cy: int,
    radius: int,
    color_rgba: tuple[int, int, int, int],
    angle_offset_rad: float = 0.0,
) -> None:
    """Draw a crisp 8-spoke editorial starburst (`✳`) like the viral Claude Animation Styles header."""
    inner_r = max(2, int(radius * 0.24))
    width = max(2, int(radius * 0.20))
    for i in range(8):
        ang = angle_offset_rad + i * (math.pi / 4.0)
        x0 = cx + int(math.cos(ang) * inner_r)
        y0 = cy + int(math.sin(ang) * inner_r)
        x1 = cx + int(math.cos(ang) * radius)
        y1 = cy + int(math.sin(ang) * radius)
        draw.line((x0, y0, x1, y1), fill=color_rgba, width=width)
    draw.ellipse((cx - inner_r, cy - inner_r, cx + inner_r, cy + inner_r), fill=color_rgba)


def _format_hero_case(word: str) -> str:
    s = word.strip()
    if not s:
        return ""
    if any(ch.isdigit() for ch in s) or len(s) <= 3:
        return s.upper()
    return s[0].upper() + s[1:].lower() if s.isupper() else s[0].upper() + s[1:]


def _extract_words_for_frame(
    progress: float,
    event: Any,
    context: EffectRenderContext,
    *,
    max_words_portrait: int = 3,
    max_words_landscape: int = 4,
) -> list[dict[str, Any]]:
    t_sec = event.start_sec + progress * (event.end_sec - event.start_sec)
    is_portrait = context.height > context.width
    ev_mode = str((event.parameters or {}).get("subtitle_mode") or getattr(context, "subtitle_mode", "english_clause"))
    words = context.words_at(t_sec, window_sec=1.15 if is_portrait else 1.5, subtitle_mode=ev_mode)
    cap = max_words_portrait if is_portrait else max_words_landscape
    if words:
        return words[:cap]

    fallback = str(
        event.parameters.get("fallback_phrase") or event.parameters.get("phrase") or event.parameters.get("text") or ""
    ).strip()
    if not fallback:
        return []
    raw_toks = [clean_english_word_spelling(t) for t in fallback.split() if t.strip()]
    tokens = [t for t in raw_toks if t and all(ord(c) < 128 or c in "₹×—–’‘“”•" for c in t)][:cap]
    if not tokens:
        cleaned = sanitize_onscreen_text(fallback, max_words=cap)
        tokens = [tok for tok in cleaned.split() if tok][:cap]
    if not tokens:
        return []
    active_i = min(len(tokens) - 1, int(progress * len(tokens)))
    return [{"text": tok, "active": idx == active_i} for idx, tok in enumerate(tokens)]


def _resolve_caption_theme(params: dict[str, Any], context: EffectRenderContext) -> VideoThemePack:
    from dataclasses import replace

    from app.core.color_palettes import get_active_studio_palette

    explicit_tid = str(params.get("theme_id") or "").strip().lower()
    if explicit_tid and explicit_tid != "auto":
        pack = get_theme_pack(explicit_tid)
    else:
        cached = context.cache.get("_detected_video_theme_pack")
        if isinstance(cached, VideoThemePack):
            pack = cached
        else:
            tr_text = ""
            if context.stitched_transcript and context.stitched_transcript.clips:
                parts = []
                for cl in context.stitched_transcript.clips:
                    if cl.english_translation:
                        parts.append(cl.english_translation)
                    elif cl.words:
                        parts.append(" ".join(w.text for w in cl.words[:160]))
                tr_text = " ".join(parts)
            pack = detect_video_theme_pack(tr_text)
            context.cache["_detected_video_theme_pack"] = pack

    active_pal = get_active_studio_palette()
    if active_pal is not None:
        return replace(
            pack,
            highlight_color_hex=active_pal.highlight_hex,
            glow_color_hex=active_pal.accent_hex,
            hook_banner_accent_hex=active_pal.accent_hex,
        )
    return pack


def _draw_bottom_cinema_scrim(
    canvas: Image.Image, w: int, h: int, *, top_ratio: float = 0.62, max_alpha: int = 165
) -> None:
    """Paint a smooth, box-free bottom cinema gradient scrim so subtitles pop cleanly on ANY footage."""
    y_start = max(0, int(h * top_ratio))
    band_h = max(1, h - y_start)
    grad = Image.new("RGBA", (1, band_h), (0, 0, 0, 0))
    px = grad.load()
    for y in range(band_h):
        frac = y / float(max(1, band_h - 1))
        # Smooth ease-in curve (invisible near top, crisp dark anchor at bottom)
        a = int(max_alpha * (frac**1.45))
        px[0, y] = (4, 6, 12, a)
    scrim = grad.resize((w, band_h), Image.Resampling.BILINEAR)
    canvas.alpha_composite(scrim, dest=(0, y_start))


def _draw_text_with_shadow_and_glow(
    canvas: Image.Image,
    pos: tuple[int, int],
    text: str,
    font: Any,
    fill_rgba: tuple[int, int, int, int],
    *,
    glow_rgba: tuple[int, int, int, int] | None = None,
    stroke_px: int = 3,
    anchor: str | None = None,
) -> None:
    """Draw agency-grade cinema typography: soft Gaussian drop shadow + anti-aliased stroke + optional bloom."""
    x, y = pos
    kw_anchor = {"anchor": anchor} if anchor else {}

    # 1. Rich soft blurred dark halo + drop shadow (keeps cursive/italic colored lines razor-sharp on dark interiors!)
    fx_layer = Image.new("RGBA", canvas.size, (0, 0, 0, 0))
    fd = ImageDraw.Draw(fx_layer, "RGBA")
    shadow_a = min(240, int(fill_rgba[3] * 0.94))
    sh_off = max(2, stroke_px + 1)
    # Centered dark halo so thin script strokes never sink into dark dashboard/shadow footage
    fd.text(
        (x, y),
        text,
        font=font,
        fill=(0, 0, 0, min(210, shadow_a)),
        stroke_width=max(2, stroke_px + 2),
        stroke_fill=(0, 0, 0, min(210, shadow_a)),
        **kw_anchor,
    )
    fd.text(
        (x + sh_off, y + sh_off + 2),
        text,
        font=font,
        fill=(0, 0, 0, shadow_a),
        stroke_width=max(2, stroke_px + 1),
        stroke_fill=(0, 0, 0, shadow_a),
        **kw_anchor,
    )
    if glow_rgba is not None and glow_rgba[3] > 0:
        g_col = (glow_rgba[0], glow_rgba[1], glow_rgba[2], min(135, glow_rgba[3]))
        fd.text((x, y), text, font=font, fill=g_col, **kw_anchor)
    fx_layer = fx_layer.filter(ImageFilter.GaussianBlur(radius=max(2.6, stroke_px * 1.9)))
    canvas.alpha_composite(fx_layer)

    # 2. Razor-sharp anti-aliased foreground text with crisp dark stroke
    dr = ImageDraw.Draw(canvas, "RGBA")
    outline_a = min(245, int(fill_rgba[3] * 0.96))
    dr.text(
        (x, y),
        text,
        font=font,
        fill=fill_rgba,
        stroke_width=max(2, stroke_px),
        stroke_fill=(6, 8, 14, outline_a),
        **kw_anchor,
    )


def _split_caption_two_balanced_lines(words: list[dict[str, Any]]) -> list[list[dict[str, Any]]]:
    """Split a 3–7 word caption page into 2 visually balanced lines (matching viral 2-line reel lockups)."""
    n = len(words)
    if n <= 2:
        return [words]
    # Balance by character length rather than blindly n//2 so Line 1 & Line 2 look harmonious!
    total_chars = sum(len(str(w.get("text") or "")) + 1 for w in words)
    best_split = max(1, (n + 1) // 2)
    best_diff = 10**9
    acc = 0
    for i in range(1, n):
        acc += len(str(words[i - 1].get("text") or "")) + 1
        diff = abs((total_chars - acc) - acc)
        if diff < best_diff:
            best_diff = diff
            best_split = i
    return [words[:best_split], words[best_split:]]


def _resolve_face_safe_subtitle_y(
    base_y_norm: float,
    *,
    is_portrait: bool,
    context: EffectRenderContext,
    t_sec: float | None,
    half_block_norm: float = 0.068,
) -> float:
    """Keep subtitles cleanly below the speaker's chin so text NEVER covers the face or mouth."""
    y_out = min(0.84, max(0.73, base_y_norm)) if is_portrait else min(0.90, max(0.80, base_y_norm))
    if t_sec is None or not hasattr(context, "telemetry_at"):
        return y_out
    try:
        tel = context.telemetry_at(float(t_sec))
        fb = getattr(tel, "face_box_norm", None) if tel is not None else None
        if fb and len(fb) == 4:
            chin_norm = float(fb[1]) + float(fb[3])
            clearance = 0.038 if is_portrait else 0.028
            min_safe_y = chin_norm + clearance + half_block_norm
            max_y = 0.86 if is_portrait else 0.90
            if min_safe_y > y_out:
                y_out = min(max_y, min_safe_y)
    except Exception:  # noqa: BLE001
        pass
    return y_out


def _ensure_vibrant_subtitle_accent(
    highlight_hex: str,
    accent_hex: str | None = None,
    fallback_hex: str = "#FFE01B",
) -> str:
    """Guarantee bottom subtitle line has unmistakable chromatic contrast vs pure white (#FFFFFF) top line."""

    def _hex_to_rgb01(hx: str) -> tuple[float, float, float]:
        rgba = hex_to_rgba(hx, 255)
        return rgba[0] / 255.0, rgba[1] / 255.0, rgba[2] / 255.0

    def _is_too_close_to_white(hx: str) -> bool:
        r, g, b = _hex_to_rgb01(hx)
        _, s, v = colorsys.rgb_to_hsv(r, g, b)
        dist_w = math.sqrt((1.0 - r) ** 2 + (1.0 - g) ** 2 + (1.0 - b) ** 2)
        return s < 0.30 or dist_w < 0.36 or v < 0.25

    chosen = highlight_hex
    if _is_too_close_to_white(chosen):
        if accent_hex and not _is_too_close_to_white(accent_hex):
            chosen = accent_hex
        else:
            chosen = fallback_hex if not _is_too_close_to_white(fallback_hex) else "#FFE01B"

    # Lift luminance cleanly so warm amber/orange/cyan/gold script lines stay luminous on dark car interiors
    r, g, b = _hex_to_rgb01(chosen)
    h_val, s_val, v_val = colorsys.rgb_to_hsv(r, g, b)
    s_val = max(0.56, min(0.92, s_val))
    v_val = max(0.97, v_val)
    rr, gg, bb = colorsys.hsv_to_rgb(h_val, s_val, v_val)
    # Ensure minimum perceptual luma (Rec.709) >= 0.64 so deep oranges/reds never look muddy in dark shadows
    luma = 0.2126 * rr + 0.7152 * gg + 0.0722 * bb
    if luma < 0.64:
        mix = min(0.45, (0.64 - luma) / max(0.12, 1.0 - luma))
        rr = rr + (1.0 - rr) * mix
        gg = gg + (1.0 - gg) * mix
        bb = bb + (1.0 - bb) * mix
    return f"#{int(round(rr * 255)):02X}{int(round(gg * 255)):02X}{int(round(bb * 255)):02X}"


def _render_cinematic_mixed_subtitles(
    canvas: Image.Image,
    words: list[dict[str, Any]],
    preset: str,
    params: dict[str, Any],
    event: Any,
    context: EffectRenderContext,
    t_sec: float | None = None,
) -> None:
    """Render agency-grade box-free cinema subtitles matching reference Dual-Font Serif+Script & White+Gold styles."""
    w, h = context.width, context.height
    is_portrait = h > w
    base_dim = min(w, h)
    font_scale = float(params.get("font_scale", 1.0))

    theme = _resolve_caption_theme(params, context)
    from app.core.color_palettes import get_active_studio_palette

    _active_pal = get_active_studio_palette()
    primary_role = str(params.get("primary_font_role") or theme.primary_font_role)
    highlight_role = str(params.get("highlight_font_role") or theme.highlight_font_role)
    primary_hex = str(params.get("text_color") or theme.primary_color_hex)
    if _active_pal is not None:
        highlight_hex = _active_pal.highlight_hex
        glow_hex = _active_pal.accent_hex
    else:
        highlight_hex = str(params.get("highlight_color") or theme.highlight_color_hex)
        glow_hex = str(params.get("glow_color") or theme.glow_color_hex)

    # Guarantee Upper Line = Crisp White (#FFFFFF) and Bottom Line = Vibrant Distinct Theme Accent Color!
    if preset == "cinematic_dual_font":
        primary_role = "serif_bold"
        highlight_role = "script_calligraphic"
        primary_hex = "#FFFFFF"
        highlight_hex = _ensure_vibrant_subtitle_accent(
            highlight_hex,
            accent_hex=_active_pal.accent_hex if _active_pal is not None else glow_hex,
            fallback_hex=theme.highlight_color_hex,
        )
    elif preset == "cinematic_two_line":
        primary_role = "sans_geometric_bold"
        highlight_role = "sans_heavy"
        primary_hex = "#FFFFFF"
        highlight_hex = _ensure_vibrant_subtitle_accent(
            highlight_hex,
            accent_hex=_active_pal.accent_hex if _active_pal is not None else glow_hex,
            fallback_hex=theme.highlight_color_hex,
        )

    primary_rgba = hex_to_rgba(primary_hex, 255)
    highlight_rgba = hex_to_rgba(highlight_hex, 255)
    glow_rgba = hex_to_rgba(glow_hex, 125)

    # Smooth box-free bottom dark gradient scrim (transparent -> dark bottom anchor)
    _draw_bottom_cinema_scrim(canvas, w, h, top_ratio=0.61 if is_portrait else 0.70, max_alpha=178)
    draw = ImageDraw.Draw(canvas, "RGBA")

    max_line_w = int(w * (0.88 if is_portrait else 0.72))
    raw_y_sub = float(event.position.y_norm if event.position else (0.78 if is_portrait else 0.86))
    y_sub_norm = _resolve_face_safe_subtitle_y(
        raw_y_sub,
        is_portrait=is_portrait,
        context=context,
        t_sec=t_sec,
        half_block_norm=0.068 if is_portrait else 0.055,
    )
    stroke_px = max(2, int(round(base_dim * 0.0036)))

    lines_words = _split_caption_two_balanced_lines(words)

    # ------------------------------------------------------------------
    # MODE A & B: UNIFIED 2-LINE CONTRAST (`cinematic_dual_font` & `cinematic_two_line`)
    # Renders each line cleanly as a unified typographic lockup — ZERO jumpy words,
    # ZERO random gold patches inside Line 1, exact reference poster aesthetics!
    # ------------------------------------------------------------------
    if preset in ("cinematic_two_line", "cinematic_dual_font"):
        is_dual_script = preset == "cinematic_dual_font"
        l1_target = int(base_dim * (0.068 if is_portrait else 0.056) * font_scale)
        l2_mult = 1.32 if is_dual_script else 1.16
        l2_target = int(l1_target * l2_mult)

        rendered_specs: list[dict[str, Any]] = []
        for idx_ln, ln_words in enumerate(lines_words):
            line_txt = " ".join(
                str(wd.get("text") or "").strip() for wd in ln_words if str(wd.get("text") or "").strip()
            )
            if not line_txt:
                continue
            is_line2 = idx_ln == 1 or len(lines_words) == 1
            role = highlight_role if is_line2 else primary_role
            target_sz = l2_target if is_line2 else l1_target
            color = highlight_rgba if is_line2 else primary_rgba
            # Subtle matching bloom on colored bottom accent line (Gold/Cyan/Teal) so it pops cinematically!
            line_glow = glow_rgba if is_line2 else None
            font = fit_styled_font(draw, line_txt, max_line_w, target_sz, role=role, min_size=26)
            bb = draw.textbbox((0, 0), line_txt, font=font, stroke_width=stroke_px)
            rendered_specs.append(
                {
                    "text": line_txt,
                    "font": font,
                    "tw": max(1, bb[2] - bb[0]),
                    "th": max(1, bb[3] - bb[1]),
                    "bb": bb,
                    "color": color,
                    "glow": line_glow,
                    "stroke": max(3, stroke_px),
                }
            )

        if not rendered_specs:
            return

        # Tight poster-style line gap (matches Images 1–8!)
        line_gap = max(4, int(l1_target * (0.08 if is_dual_script else 0.16)))
        total_h = sum(sp["th"] for sp in rendered_specs) + line_gap * max(0, len(rendered_specs) - 1)
        cur_y = max(24, min(h - total_h - 28, int(h * y_sub_norm - total_h / 2)))

        for sp in rendered_specs:
            bb = sp["bb"]
            tx = (w - sp["tw"]) // 2 - bb[0]
            ty = cur_y - bb[1]
            _draw_text_with_shadow_and_glow(
                canvas,
                (tx, ty),
                sp["text"],
                sp["font"],
                sp["color"],
                glow_rgba=sp["glow"],
                stroke_px=sp["stroke"],
            )
            cur_y += sp["th"] + line_gap
        return

    # ------------------------------------------------------------------
    # MODE C: INLINE MIXED-FONT + MIXED-COLOR HERO WORD HIGHLIGHTING (`cinematic_word_highlight`)
    # Uses exact typographic baseline (`anchor="ls"`) so descenders (`y`, `g`, `p`) NEVER bounce!
    # ------------------------------------------------------------------
    important_idxs = pick_important_word_indices(words)
    base_sz = int(base_dim * (0.064 if is_portrait else 0.052) * font_scale)
    hi_role_inline = (
        "script_calligraphic"
        if theme.theme_id in ("travel_lifestyle", "health_trust", "viral_storytelling")
        else highlight_role
    )
    hi_mult = 1.28 if hi_role_inline in ("script_calligraphic", "handwriting") else 1.15
    hi_sz = int(base_sz * hi_mult)

    indexed_lines: list[list[tuple[int, dict[str, Any]]]] = []
    cursor_i = 0
    for ln_w in lines_words:
        indexed_lines.append([(cursor_i + k, wd) for k, wd in enumerate(ln_w)])
        cursor_i += len(ln_w)

    styled_rows: list[list[dict[str, Any]]] = []
    for ln in indexed_lines:
        scale_down = 1.0
        for _ in range(6):
            row_items: list[dict[str, Any]] = []
            total_w = 0
            sp_w = max(12, int(base_sz * 0.28 * scale_down))
            for orig_idx, wd in ln:
                txt = str(wd.get("text") or "").strip()
                if not txt:
                    continue
                use_hi = orig_idx in important_idxs or bool(wd.get("active"))
                role = hi_role_inline if use_hi else primary_role
                sz = int((hi_sz if use_hi else base_sz) * scale_down)
                font = load_styled_font(max(22, sz), role=role, text=txt)
                adv = max(1, int(round(draw.textlength(txt, font=font))))
                ascent, descent = font.getmetrics() if hasattr(font, "getmetrics") else (sz, int(sz * 0.25))
                row_items.append(
                    {
                        "text": txt,
                        "font": font,
                        "adv": adv,
                        "ascent": ascent,
                        "descent": descent,
                        "color": highlight_rgba if use_hi else primary_rgba,
                        "glow": glow_rgba if use_hi else None,
                        "sp": sp_w,
                    }
                )
                total_w += adv + (sp_w if len(row_items) > 1 else 0)
            if total_w <= max_line_w or scale_down <= 0.62:
                styled_rows.append(row_items)
                break
            scale_down *= 0.88

    if not styled_rows:
        return

    row_metrics = [
        (max((it["ascent"] for it in r), default=base_sz), max((it["descent"] for it in r), default=12))
        for r in styled_rows
    ]
    line_gap = max(10, int(base_sz * 0.20))
    total_h = sum(a + d for a, d in row_metrics) + line_gap * max(0, len(styled_rows) - 1)
    cur_y = max(24, min(h - total_h - 28, int(h * y_sub_norm - total_h / 2)))

    for row, (max_asc, max_desc) in zip(styled_rows, row_metrics, strict=False):
        if not row:
            continue
        sp = row[0]["sp"]
        row_w = sum(it["adv"] for it in row) + sp * max(0, len(row) - 1)
        cur_x = (w - row_w) // 2
        baseline_y = cur_y + max_asc
        for it in row:
            _draw_text_with_shadow_and_glow(
                canvas,
                (cur_x, baseline_y),
                it["text"],
                it["font"],
                it["color"],
                glow_rgba=it["glow"],
                stroke_px=stroke_px,
                anchor="ls",
            )
            cur_x += it["adv"] + sp
        cur_y += max_asc + max_desc + line_gap


def render_stylish_captions_rgba(
    canvas: Image.Image,
    progress: float,
    frame_idx: int,
    event: Any,
    context: EffectRenderContext,
    *,
    default_preset: str = "cinematic_two_line",
) -> None:
    """Render readable 3-7 word English subtitles with theme-matched mixed fonts, accent colors & word highlights."""
    params = event.parameters or {}
    preset = str(params.get("preset_style") or default_preset).strip().lower()
    is_portrait = context.height > context.width
    max_p = (
        7
        if preset in ("broadcast_karaoke", "cinematic_two_line", "cinematic_dual_font", "cinematic_word_highlight")
        else (3 if preset == "glass_editorial" else 5)
    )
    words = _extract_words_for_frame(progress, event, context, max_words_portrait=max_p, max_words_landscape=7)
    if not words:
        return

    t_sec = event.start_sec + progress * (event.end_sec - event.start_sec)
    if preset in ("cinematic_two_line", "cinematic_dual_font", "cinematic_word_highlight"):
        _render_cinematic_mixed_subtitles(canvas, words, preset, params, event, context, t_sec=t_sec)
        return

    draw = ImageDraw.Draw(canvas, "RGBA")
    w, h = context.width, context.height
    base_dim = min(w, h)
    font_scale = float(params.get("font_scale", 1.0))

    scene_pal = context.scene_palette_at(t_sec)
    opacity = 1.0

    hero_idx, secondary_idx = pick_hero_and_secondary_indices(words)
    hero_raw = str(words[hero_idx]["text"])
    palette_name = str(params.get("palette", "scene_adaptive"))
    explicit_hex = str(params.get("highlight_color", "")).strip()
    custom_hex = explicit_hex if (palette_name == "custom" and explicit_hex.startswith("#")) else None
    pal = resolve_palette(
        palette_name,
        phrase_seed=hero_raw.lower(),
        custom_hex=custom_hex,
        scene_palette=scene_pal,
    )

    # ------------------------------------------------------------------
    # STYLE 0 (DEFAULT): PROFESSIONAL BROADCAST 3-7 WORD KARAOKE SUBTITLES
    # Stationary 1-2 centered lines, crisp geometric sans, active pronounced word pill!
    # ------------------------------------------------------------------
    if preset == "broadcast_karaoke":
        target_sz = int(base_dim * (0.048 if is_portrait else 0.042) * font_scale)
        f_sub = fit_styled_font(
            draw, "Sample Seven Word Subtitle Line", int(w * 0.86), target_sz, role="sans_bold", min_size=24
        )
        sp_w = max(8, int(draw.textlength(" ", font=f_sub)) + 4)
        max_line_w = int(w * (0.84 if is_portrait else 0.72))

        lines: list[list[dict[str, Any]]] = []
        cur_ln: list[dict[str, Any]] = []
        cur_w = 0
        for wd in words:
            tok_w = int(draw.textlength(str(wd["text"]), font=f_sub))
            if cur_ln and cur_w + sp_w + tok_w > max_line_w:
                lines.append(cur_ln)
                cur_ln = [wd]
                cur_w = tok_w
            else:
                cur_w = (cur_w + sp_w + tok_w) if cur_ln else tok_w
                cur_ln.append(wd)
        if cur_ln:
            lines.append(cur_ln)

        bb_ref = draw.textbbox((0, 0), "Ay", font=f_sub)
        line_h = max(target_sz, bb_ref[3] - bb_ref[1])
        line_gap = max(10, int(line_h * 0.28))
        line_widths = [
            sum(int(draw.textlength(str(wd["text"]), font=f_sub)) for wd in ln) + sp_w * max(0, len(ln) - 1)
            for ln in lines
        ]
        block_w = max(line_widths) if line_widths else 120
        block_h = len(lines) * line_h + max(0, len(lines) - 1) * line_gap

        pad_x = max(24, int(base_dim * 0.032))
        pad_y = max(16, int(base_dim * 0.020))
        raw_y_bar = float(event.position.y_norm if event.position else (0.76 if is_portrait else 0.86))
        y_sub_norm = _resolve_face_safe_subtitle_y(
            raw_y_bar,
            is_portrait=is_portrait,
            context=context,
            t_sec=t_sec,
            half_block_norm=float(block_h + pad_y * 2) / float(max(1, h * 2)),
        )
        cy_bar = int(h * y_sub_norm)
        bx1 = max(16, (w - block_w) // 2 - pad_x)
        bx2 = min(w - 16, (w + block_w) // 2 + pad_x)
        by1 = max(16, cy_bar - block_h // 2 - pad_y)
        by2 = min(h - 16, cy_bar + block_h // 2 + pad_y)

        # High-contrast deep slate frosted pill so white text pops cleanly over grey suits/tablecloths
        draw_frosted_glass_pill(
            canvas,
            (bx1, by1, bx2, by2),
            base_frame_bgr=context.current_frame_bgr,
            tint_rgba=(10, 14, 22, 232),
            border_rgba=(255, 255, 255, 135),
            radius=20,
            blur_sigma=10.0,
            glow_rgb=None,
            opacity=1.0,
        )
        draw = ImageDraw.Draw(canvas, "RGBA")

        pill_rgb = pal["bottom_rgb"]
        active_ink = text_color_on_rgb(pill_rgb)
        cur_y = by1 + pad_y
        for ln, lw in zip(lines, line_widths, strict=False):
            cur_x = (w - lw) // 2
            for wd in ln:
                txt = str(wd["text"])
                tw_i = int(draw.textlength(txt, font=f_sub))
                ty_draw = cur_y - bb_ref[1]
                if wd.get("active"):
                    draw.rounded_rectangle(
                        (cur_x - 8, cur_y - 4, cur_x + tw_i + 8, cur_y + line_h + 5),
                        radius=10,
                        fill=(pill_rgb[0], pill_rgb[1], pill_rgb[2], 248),
                    )
                    draw.text((cur_x, ty_draw), txt, font=f_sub, fill=active_ink)
                else:
                    for ox, oy in ((-2, 0), (2, 0), (0, -2), (0, 2), (2, 3)):
                        draw.text((cur_x + ox, ty_draw + oy), txt, font=f_sub, fill=(0, 0, 0, 220))
                    draw.text((cur_x, ty_draw), txt, font=f_sub, fill=(255, 255, 255, 255))
                cur_x += tw_i + sp_w
            cur_y += line_h + line_gap
        return

    dur = max(0.2, event.end_sec - event.start_sec)
    t_rel = progress * dur
    enter = min(1.0, t_rel / 0.16)
    raw_y_ed = float(event.position.y_norm if event.position else (0.75 if is_portrait else 0.84))
    y_norm = _resolve_face_safe_subtitle_y(
        raw_y_ed,
        is_portrait=is_portrait,
        context=context,
        t_sec=t_sec,
        half_block_norm=0.065 if is_portrait else 0.055,
    )
    center_y = int(h * y_norm + (1.0 - ease_out_back(enter)) * 18)

    # ------------------------------------------------------------------
    # STYLE 1: GLASS EDITORIAL 3-FONT (Image 3 "That Matters here")
    # ------------------------------------------------------------------
    if preset == "glass_editorial":
        lead_text = " ".join(str(wd["text"]).capitalize() for wd in words[:hero_idx]).strip()
        hero_text = _format_hero_case(hero_raw)
        trail_text = " ".join(str(wd["text"]).lower() for wd in words[hero_idx + 1 :]).strip()

        hero_target = int(base_dim * (0.112 if is_portrait else 0.092) * font_scale)
        f_hero = fit_styled_font(
            draw,
            hero_text,
            int(w * (0.72 if is_portrait else 0.44)),
            hero_target,
            role="display_condensed",
            min_size=34,
        )
        hb = draw.textbbox((0, 0), hero_text, font=f_hero)
        hw, hh = hb[2] - hb[0], hb[3] - hb[1]

        lw = lh = 0
        f_lead = None
        if lead_text:
            lead_target = max(24, int(hh * 0.56))
            f_lead = fit_styled_font(
                draw, lead_text, int(w * 0.54), lead_target, role="script_calligraphic", min_size=22
            )
            lb = draw.textbbox((0, 0), lead_text, font=f_lead)
            lw, lh = lb[2] - lb[0], lb[3] - lb[1]

        tw_r = th_r = 0
        f_trail = None
        if trail_text:
            trail_target = max(20, int(hh * 0.40))
            f_trail = fit_styled_font(draw, trail_text, int(w * 0.52), trail_target, role="sans_light", min_size=18)
            tb = draw.textbbox((0, 0), trail_text, font=f_trail)
            tw_r, th_r = tb[2] - tb[0], tb[3] - tb[1]

        min_pill_w = int(w * (0.84 if is_portrait else 0.46))
        needed_w = hw + int(lw * 0.45) + int(tw_r * 0.45) + int(base_dim * 0.12)
        pill_w = min(w - 36, max(min_pill_w, needed_w))
        pill_h = max(int(base_dim * (0.155 if is_portrait else 0.135)), hh + int(base_dim * 0.068))
        if trail_text:
            pill_h += int(th_r * 0.35)

        px1 = (w - pill_w) // 2
        py1 = max(24, min(h - pill_h - 32, center_y - pill_h // 2))
        px2, py2 = px1 + pill_w, py1 + pill_h

        draw_frosted_glass_pill(
            canvas,
            (px1, py1, px2, py2),
            base_frame_bgr=context.current_frame_bgr,
            tint_rgba=(38, 38, 44, int(float(params.get("glass_alpha", 168)))),
            border_rgba=(255, 255, 255, 205),
            radius=max(24, int(pill_h * 0.26)),
            blur_sigma=14.0,
            glow_rgb=pal["glow_rgb"],
            glow_center_rel=(0.5, 0.52),
            opacity=opacity,
        )

        # Re-bind draw after alpha_composite
        draw = ImageDraw.Draw(canvas, "RGBA")
        hero_x = (w - hw) // 2
        hero_y = py1 + (pill_h - hh) // 2 - (int(th_r * 0.16) if trail_text else 0) - hb[1]

        # 1. Giant Glowing Colored Condensed Display Hero Word
        draw_gradient_glow_text(
            canvas,
            (hero_x, hero_y + hb[1]),
            hero_text,
            font=f_hero,
            top_rgb=pal["top_rgb"],
            bottom_rgb=pal["bottom_rgb"],
            glow_rgb=pal["glow_rgb"],
            glow_sigma=13.5,
            shadow_offset=(3, 5),
            opacity=opacity,
        )
        draw = ImageDraw.Draw(canvas, "RGBA")

        # 2. Flowing Calligraphic Script Lead-In straddling the top-left of the glass pill
        if lead_text and f_lead is not None:
            lb = draw.textbbox((0, 0), lead_text, font=f_lead)
            lx = max(px1 + 26, hero_x - int(lw * 0.42))
            ly = py1 - int(lh * 0.28) - lb[1]
            sh_a = int(215 * opacity)
            fg_a = int(255 * opacity)
            draw.text((lx + 2, ly + 3), lead_text, font=f_lead, fill=(0, 0, 0, sh_a))
            draw.text((lx, ly), lead_text, font=f_lead, fill=(255, 255, 255, fg_a))

        # 3. Clean Thin/Light Sans Trailing Word tucked at bottom-right under Hero Word
        if trail_text and f_trail is not None:
            tb = draw.textbbox((0, 0), trail_text, font=f_trail)
            tx = min(px2 - tw_r - 28, hero_x + hw - int(tw_r * 0.62))
            tx = max(px1 + 28, tx)
            ty = min(py2 - th_r - 10, hero_y + hb[3] - int(th_r * 0.20)) - tb[1]
            sh_a = int(215 * opacity)
            fg_a = int(252 * opacity)
            draw.text((tx + 2, ty + 2), trail_text, font=f_trail, fill=(0, 0, 0, sh_a))
            draw.text((tx, ty), trail_text, font=f_trail, fill=(255, 255, 255, fg_a))
        return

    # ------------------------------------------------------------------
    # STYLE 2: COLORFUL POP PILLS (Multi-color vibrant badges on key words)
    # ------------------------------------------------------------------
    if preset == "colorful_pop_pills":
        f_size = int(base_dim * (0.058 if is_portrait else 0.046) * font_scale)
        sample = " ".join(str(wd["text"]).upper() for wd in words)
        f_main = fit_styled_font(draw, sample, int(w * 0.84), f_size, role="sans_bold", min_size=24)
        sp_w = int(draw.textlength(" ", font=f_main)) + 8
        toks = [str(wd["text"]).upper() for wd in words]
        widths = [int(draw.textlength(t, font=f_main)) for t in toks]
        total_w = sum(widths) + sp_w * max(0, len(toks) - 1)
        bb0 = draw.textbbox((0, 0), sample, font=f_main)
        th = max(f_size, bb0[3] - bb0[1])

        pad_x, pad_y = 26, 18
        px1 = max(16, (w - total_w) // 2 - pad_x)
        px2 = min(w - 16, (w + total_w) // 2 + pad_x)
        py1 = max(16, center_y - th // 2 - pad_y)
        py2 = min(h - 16, center_y + th // 2 + pad_y)

        draw_frosted_glass_pill(
            canvas,
            (px1, py1, px2, py2),
            base_frame_bgr=context.current_frame_bgr,
            tint_rgba=(18, 20, 28, 175),
            border_rgba=(255, 255, 255, 165),
            radius=24,
            blur_sigma=12.0,
            glow_rgb=pal["glow_rgb"],
            opacity=opacity,
        )
        draw = ImageDraw.Draw(canvas, "RGBA")

        sec_pal = resolve_palette(
            PALETTE_ROTATION_ORDER[(PALETTE_ROTATION_ORDER.index("golden_glow") + 2) % len(PALETTE_ROTATION_ORDER)],
            phrase_seed=sample,
        )
        if secondary_idx is not None:
            sec_pal = resolve_palette("auto_rainbow", phrase_seed=toks[secondary_idx] + "_alt")

        cx = (w - total_w) // 2
        cy = py1 + pad_y - bb0[1]
        for idx, (tok, tw_i) in enumerate(zip(toks, widths, strict=False)):
            is_hero = idx == hero_idx
            is_sec = idx == secondary_idx or (bool(words[idx].get("active")) and not is_hero)
            if is_hero or is_sec:
                p_use = pal if is_hero else sec_pal
                bg = p_use["bottom_rgb"]
                pill_box = (cx - 10, py1 + pad_y - 6, cx + tw_i + 10, py1 + pad_y + th + 6)
                draw.rounded_rectangle(pill_box, radius=12, fill=(bg[0], bg[1], bg[2], int(245 * opacity)))
                txt_col = (12, 14, 22, int(255 * opacity)) if sum(bg) > 420 else (255, 255, 255, int(255 * opacity))
                draw.text((cx, cy), tok, font=f_main, fill=txt_col)
            else:
                draw.text((cx + 2, cy + 3), tok, font=f_main, fill=(0, 0, 0, int(210 * opacity)))
                draw.text((cx, cy), tok, font=f_main, fill=(255, 255, 255, int(255 * opacity)))
            cx += tw_i + sp_w
        return

    # ------------------------------------------------------------------
    # STYLE 3: SERIF STARBURST EDITORIAL (Image 1 "10 Claude ✳ Animation")
    # ------------------------------------------------------------------
    if preset == "serif_starburst":
        f_size = int(base_dim * (0.068 if is_portrait else 0.054) * font_scale)
        sample = " ".join(str(wd["text"]) for wd in words)
        f_sans = fit_styled_font(draw, sample, int(w * 0.80), f_size, role="sans_bold", min_size=26)
        f_serif = fit_styled_font(draw, hero_raw, int(w * 0.70), int(f_size * 1.12), role="serif_italic", min_size=28)

        pieces: list[tuple[str, Any, bool]] = []
        total_w = 0
        gap = max(12, int(f_size * 0.26))
        star_r = max(12, int(f_size * 0.30))
        for idx, wd in enumerate(words):
            is_h = idx == hero_idx
            txt = _format_hero_case(str(wd["text"])) if is_h else str(wd["text"])
            f_use = f_serif if is_h else f_sans
            bb = draw.textbbox((0, 0), txt, font=f_use)
            pw = bb[2] - bb[0]
            if is_h:
                pw += star_r * 2 + 10
            pieces.append((txt, f_use, is_h))
            total_w += pw
        total_w += gap * max(0, len(pieces) - 1)

        pad_x, pad_y = 28, 20
        px1 = max(16, (w - total_w) // 2 - pad_x)
        px2 = min(w - 16, (w + total_w) // 2 + pad_x)
        py1 = max(16, center_y - int(f_size * 0.65) - pad_y)
        py2 = min(h - 16, center_y + int(f_size * 0.65) + pad_y)
        draw_frosted_glass_pill(
            canvas,
            (px1, py1, px2, py2),
            base_frame_bgr=context.current_frame_bgr,
            tint_rgba=(16, 16, 22, 178),
            border_rgba=(255, 255, 255, 150),
            radius=28,
            blur_sigma=12.0,
            glow_rgb=pal["glow_rgb"],
            opacity=opacity,
        )
        draw = ImageDraw.Draw(canvas, "RGBA")
        cx = (w - total_w) // 2
        for txt, f_use, is_h in pieces:
            bb = draw.textbbox((0, 0), txt, font=f_use)
            tw_i, th_i = bb[2] - bb[0], bb[3] - bb[1]
            ty = center_y - th_i // 2 - bb[1]
            if is_h:
                draw_gradient_glow_text(
                    canvas,
                    (cx, ty + bb[1]),
                    txt,
                    font=f_use,
                    top_rgb=pal["top_rgb"],
                    bottom_rgb=pal["bottom_rgb"],
                    glow_rgb=pal["glow_rgb"],
                    glow_sigma=10.0,
                    opacity=opacity,
                )
                draw = ImageDraw.Draw(canvas, "RGBA")
                sx = cx + tw_i + star_r + 6
                sy = center_y - int(th_i * 0.18)
                col_s = (*pal["bottom_rgb"], int(250 * opacity))
                _draw_starburst_8(draw, sx, sy, star_r, col_s, angle_offset_rad=progress * math.pi * 0.75)
                cx += tw_i + star_r * 2 + 10 + gap
            else:
                draw.text((cx + 2, ty + 3), txt, font=f_use, fill=(0, 0, 0, int(220 * opacity)))
                draw.text((cx, ty), txt, font=f_use, fill=(255, 255, 255, int(255 * opacity)))
                cx += tw_i + gap
        return

    # ------------------------------------------------------------------
    # STYLE 4 & 5: NEON GLOW / CLASSIC PILL
    # ------------------------------------------------------------------
    f_size = int(base_dim * (0.068 if preset == "neon_glow" else 0.056) * font_scale)
    sample = " ".join(str(wd["text"]).upper() for wd in words)
    role = "display_condensed" if preset == "neon_glow" else "sans_bold"
    f_main = fit_styled_font(draw, sample, int(w * 0.84), f_size, role=role, min_size=26)
    sp_w = int(draw.textlength(" ", font=f_main)) + 6
    toks = [str(wd["text"]).upper() for wd in words]
    widths = [int(draw.textlength(t, font=f_main)) for t in toks]
    total_w = sum(widths) + sp_w * max(0, len(toks) - 1)
    bb0 = draw.textbbox((0, 0), sample, font=f_main)
    th = max(f_size, bb0[3] - bb0[1])

    if preset != "neon_glow":
        pad_x, pad_y = 24, 16
        draw_frosted_glass_pill(
            canvas,
            (
                (w - total_w) // 2 - pad_x,
                center_y - th // 2 - pad_y,
                (w + total_w) // 2 + pad_x,
                center_y + th // 2 + pad_y,
            ),
            base_frame_bgr=context.current_frame_bgr,
            tint_rgba=(14, 16, 24, 180),
            border_rgba=(255, 255, 255, 145),
            radius=22,
            blur_sigma=11.0,
            glow_rgb=pal["glow_rgb"],
            opacity=opacity,
        )
        draw = ImageDraw.Draw(canvas, "RGBA")

    cx = (w - total_w) // 2
    cy = center_y - th // 2 - bb0[1]
    normal_rgba = hex_to_rgba(str(params.get("text_color", "#ffffff")), int(255 * opacity))
    for idx, (tok, tw_i) in enumerate(zip(toks, widths, strict=False)):
        if idx == hero_idx or bool(words[idx].get("active")):
            draw_gradient_glow_text(
                canvas,
                (cx, cy + bb0[1]),
                tok,
                font=f_main,
                top_rgb=pal["top_rgb"],
                bottom_rgb=pal["bottom_rgb"],
                glow_rgb=pal["glow_rgb"],
                glow_sigma=13.0,
                opacity=opacity,
            )
            draw = ImageDraw.Draw(canvas, "RGBA")
        else:
            draw.text((cx + 3, cy + 4), tok, font=f_main, fill=(0, 0, 0, int(225 * opacity)))
            draw.text((cx, cy), tok, font=f_main, fill=normal_rgba)
        cx += tw_i + sp_w


def render_glass_lower_third_rgba(
    canvas: Image.Image,
    progress: float,
    frame_idx: int,
    event: Any,
    context: EffectRenderContext,
) -> None:
    """Render left-flush frosted glass speaker/topic badge (`RJ / Ramya` style from reference screenshot 4)."""
    params = event.parameters or {}
    label = sanitize_onscreen_text(str(params.get("label") or params.get("role") or "FEATURED"), max_words=3).upper()
    title = sanitize_onscreen_text(
        str(params.get("title") or params.get("name") or params.get("headline") or "Highlight"), max_words=4
    )
    if not title:
        title = "Highlight"

    palette_name = str(params.get("palette", "hot_magenta"))
    accent_hex = str(params.get("accent_color", "")).strip()
    pal = resolve_palette(
        palette_name,
        phrase_seed=title.lower(),
        custom_hex=accent_hex if accent_hex.startswith("#") else None,
    )

    dur = max(0.3, event.end_sec - event.start_sec)
    t_rel = progress * dur
    enter = ease_out_back(min(1.0, t_rel / 0.28))
    exit_p = min(1.0, max(0.0, (dur - t_rel) / 0.22)) if dur > 0.6 else 1.0

    w, h = context.width, context.height
    is_portrait = h > w
    base_dim = min(w, h)
    draw = ImageDraw.Draw(canvas, "RGBA")

    title_target = int(base_dim * (0.082 if is_portrait else 0.066))
    f_title = fit_styled_font(
        draw, title, int(w * (0.52 if is_portrait else 0.30)), title_target, role="display_condensed", min_size=28
    )
    tb = draw.textbbox((0, 0), title, font=f_title)
    tw, th = tb[2] - tb[0], tb[3] - tb[1]

    f_lbl = fit_styled_font(draw, label, int(w * 0.44), max(22, int(th * 0.48)), role="sans_bold", min_size=18)
    lb = draw.textbbox((0, 0), label, font=f_lbl)
    lw, lh = lb[2] - lb[0], lb[3] - lb[1]

    pad_l = int(base_dim * 0.075)
    pad_r = int(base_dim * 0.058)
    card_w = max(int(w * (0.36 if is_portrait else 0.24)), max(tw, lw) + pad_l + pad_r)
    card_h = lh + th + int(base_dim * 0.062)

    slide_offset = int((1.0 - enter) * (card_w + 20))
    x1 = 0
    x2 = max(24, card_w - slide_offset)
    y_norm = float(event.position.y_norm if event.position else (0.85 if is_portrait else 0.78))
    # On 9:16 Reels, keep lower-third clear of the 0.72-0.78 caption bar so they never touch
    if is_portrait and 0.66 <= y_norm <= 0.83:
        y_norm = 0.85
    y1 = max(24, min(h - card_h - 32, int(h * y_norm - card_h // 2)))
    y2 = y1 + card_h

    draw_frosted_glass_pill(
        canvas,
        (x1, y1, x2, y2),
        base_frame_bgr=context.current_frame_bgr,
        tint_rgba=(42, 42, 48, 168),
        border_rgba=(255, 255, 255, 192),
        radius=26,
        blur_sigma=13.5,
        glow_rgb=pal["glow_rgb"],
        glow_center_rel=(0.55, 0.65),
        flush_left=True,
        opacity=exit_p,
    )
    if x2 < pad_l + 30:
        return

    draw = ImageDraw.Draw(canvas, "RGBA")
    tx = pad_l - slide_offset
    ly = y1 + int(base_dim * 0.020) - lb[1]
    draw.text((tx + 2, ly + 2), label, font=f_lbl, fill=(0, 0, 0, int(210 * exit_p)))
    draw.text((tx, ly), label, font=f_lbl, fill=(255, 255, 255, int(255 * exit_p)))

    ty = y1 + int(base_dim * 0.024) + lh + 6
    draw_gradient_glow_text(
        canvas,
        (tx, ty),
        title,
        font=f_title,
        top_rgb=pal["top_rgb"],
        bottom_rgb=pal["bottom_rgb"],
        glow_rgb=pal["glow_rgb"],
        glow_sigma=11.5,
        shadow_offset=(3, 4),
        opacity=exit_p,
    )
