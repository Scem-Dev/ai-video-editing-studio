"""B-Roll Overlay: renders AI-generated Ken Burns B-roll or stock clips with grand rounded glass framing & alignment."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

from app.core.caption_curator import sanitize_onscreen_text
from app.core.render_primitives import (
    EffectRenderContext,
    StreamingClipReader,
    alpha_composite_bgr_over_rgba,
    composite_foreground_over,
    draw_rounded_card,
    ease_out_back,
    fit_font,
    hex_to_rgba,
)
from app.services.broll_engine import resolve_broll_clip


def _resize_cover(frame_bgr: np.ndarray, target_w: int, target_h: int) -> np.ndarray:
    """Aspect-preserving center-crop resize so vertical/horizontal B-roll never stretches."""
    sh, sw = frame_bgr.shape[:2]
    if sw == target_w and sh == target_h:
        return frame_bgr
    scale = max(target_w / float(max(1, sw)), target_h / float(max(1, sh)))
    nw = max(target_w, int(round(sw * scale)))
    nh = max(target_h, int(round(sh * scale)))
    resized = cv2.resize(frame_bgr, (nw, nh), interpolation=cv2.INTER_LINEAR)
    x0 = (nw - target_w) // 2
    y0 = (nh - target_h) // 2
    return resized[y0 : y0 + target_h, x0 : x0 + target_w]


def _get_broll_reader(event, context: EffectRenderContext) -> StreamingClipReader | None:
    cache_key = f"broll_reader_{event.event_id}"
    if cache_key in context.cache:
        return context.cache[cache_key]

    params = event.parameters
    resolved = params.get("resolved_path")
    clip_path = Path(resolved) if resolved and Path(resolved).is_file() else None
    if clip_path is None:
        asset = resolve_broll_clip(
            str(params.get("search_keywords", "studio")),
            ai_prompt=str(params.get("ai_prompt") or "") or None,
            min_duration_sec=max(1.0, event.end_sec - event.start_sec),
            width=context.width,
            height=context.height,
        )
        clip_path = asset.path if asset else None

    layout = str(params.get("layout", "fullscreen"))
    target_w = context.width
    target_h = context.height
    if layout == "top_card":
        target_w = int(context.width * (0.88 if context.height > context.width else 0.44))
        target_h = int(context.height * (0.38 if context.height > context.width else 0.46))

    reader = StreamingClipReader(clip_path, target_w, target_h) if (clip_path and clip_path.is_file()) else None
    if reader is not None and not reader.is_valid():
        reader.close()
        reader = None
    context.cache[cache_key] = reader
    return reader


def apply_frame(frame_bgr: np.ndarray, progress: float, frame_idx: int, event, context: EffectRenderContext):
    reader = _get_broll_reader(event, context)
    if reader is None:
        return frame_bgr
    dur = max(0.1, event.end_sec - event.start_sec)
    local_idx = int(progress * dur * context.fps)
    broll_frame = reader.read_at(local_idx)
    if broll_frame is None:
        return frame_bgr

    fade_frac = min(0.14, min(0.18, float(event.parameters.get("fade_sec", 0.16))) / dur)
    # Fullscreen & card B-roll must hit 100% solid opacity after fade-in (never semi-transparent double-exposure ghosting!)
    raw_opacity = float(event.parameters.get("opacity", 1.0))
    alpha = 1.0 if raw_opacity >= 0.4 else max(0.0, raw_opacity)
    if fade_frac > 0.0:
        if progress < fade_frac:
            alpha *= progress / fade_frac
        elif progress > 1.0 - fade_frac:
            alpha *= (1.0 - progress) / fade_frac
    alpha = max(0.0, min(1.0, alpha))

    layout = str(event.parameters.get("layout", "fullscreen"))
    if layout == "top_card":
        out = frame_bgr.copy()
        ch, cw = broll_frame.shape[:2]
        enter = ease_out_back(min(1.0, progress * 4.2))
        x1 = max(16, (context.width - cw) // 2)
        base_y = int(context.height * 0.065)
        y1 = max(12, min(context.height - ch - 12, int(base_y - (1.0 - enter) * 42)))
        x2, y2 = x1 + cw, y1 + ch

        # Rounded corner mask + shadow + glowing gold/accent border
        mask_img = Image.new("L", (cw, ch), 0)
        ImageDraw.Draw(mask_img).rounded_rectangle((0, 0, cw - 1, ch - 1), radius=26, fill=int(255 * alpha))
        mask_u8 = np.asarray(mask_img, dtype=np.uint8)

        frame_ov = Image.new("RGBA", (context.width, context.height), (0, 0, 0, 0))
        dr = ImageDraw.Draw(frame_ov, "RGBA")
        accent = hex_to_rgba(str(event.parameters.get("accent_color", "#f59e0b")), int(235 * alpha))
        draw_rounded_card(dr, (x1, y1, x2, y2), fill=(0, 0, 0, int(130 * alpha)), outline=accent, radius=26, width=4)
        out = alpha_composite_bgr_over_rgba(out, frame_ov)

        roi = out[y1:y2, x1:x2]
        out[y1:y2, x1:x2] = composite_foreground_over(roi, broll_frame, mask_u8)

        # Crisp border rim (only show clean word-safe tag when an explicit short `headline` was passed;
        # NEVER dump raw `search_keywords[:26]` which creates truncated debug captions!)
        rim_ov = Image.new("RGBA", (context.width, context.height), (0, 0, 0, 0))
        rim_dr = ImageDraw.Draw(rim_ov, "RGBA")
        rim_dr.rounded_rectangle((x1, y1, x2, y2), radius=26, outline=accent, width=3)
        raw_hl = str(event.parameters.get("headline") or "").strip()
        lbl = sanitize_onscreen_text(raw_hl, max_words=3) if raw_hl else ""
        if lbl and 3 <= len(lbl) <= 22:
            tag = lbl.upper()
            f_tag = fit_font(rim_dr, tag, cw - 52, int(min(context.width, context.height) * 0.026), bold=True)
            bb = rim_dr.textbbox((0, 0), tag, font=f_tag)
            tw, th = bb[2] - bb[0], bb[3] - bb[1]
            rim_dr.rounded_rectangle(
                (x1 + 18, y2 - th - 26, x1 + tw + 38, y2 - 12),
                radius=10,
                fill=(9, 13, 22, int(215 * alpha)),
            )
            rim_dr.text((x1 + 28, y2 - th - 21), tag, font=f_tag, fill=(255, 255, 255, int(250 * alpha)))
        return alpha_composite_bgr_over_rgba(out, rim_ov)

    # Fullscreen B-roll with subtle bottom vignette so lower-third captions stay ultra-legible
    vignette = broll_frame.copy()
    vh = int(vignette.shape[0] * 0.36)
    grad = np.linspace(1.0, 0.42, vh, dtype=np.float32)[:, None, None]
    vignette[-vh:] = (vignette[-vh:].astype(np.float32) * grad).astype(np.uint8)
    return cv2.addWeighted(vignette, alpha, frame_bgr, 1.0 - alpha, 0.0)
