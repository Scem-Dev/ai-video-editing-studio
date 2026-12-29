"""Shared OpenCV & Pillow rendering primitives used by effect plugins in /effects_registry/."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from app.schemas.transcript import TranscriptDocument
from app.schemas.visual_analysis import FrameVisualTelemetry, VisualAnalysisDocument


class StreamingClipReader:
    """Low-memory single-frame video reader (~6 MB RAM instead of 1.8 GB `list[np.ndarray]`)."""

    def __init__(self, clip_path: Path, target_w: int, target_h: int) -> None:
        self.clip_path = clip_path
        self.target_w = target_w
        self.target_h = target_h
        self._cap = cv2.VideoCapture(str(clip_path)) if clip_path.is_file() else None
        self.frame_count = (
            max(1, int(self._cap.get(cv2.CAP_PROP_FRAME_COUNT) or 1)) if self._cap and self._cap.isOpened() else 0
        )
        self._last_idx = -2
        self._last_frame: np.ndarray | None = None

    def is_valid(self) -> bool:
        return bool(self._cap is not None and self._cap.isOpened() and self.frame_count > 0)

    def _resize_cover(self, frame_bgr: np.ndarray) -> np.ndarray:
        sh, sw = frame_bgr.shape[:2]
        if sw == self.target_w and sh == self.target_h:
            return frame_bgr
        scale = max(self.target_w / float(max(1, sw)), self.target_h / float(max(1, sh)))
        nw = max(self.target_w, int(round(sw * scale)))
        nh = max(self.target_h, int(round(sh * scale)))
        resized = cv2.resize(frame_bgr, (nw, nh), interpolation=cv2.INTER_LINEAR)
        x0 = (nw - self.target_w) // 2
        y0 = (nh - self.target_h) // 2
        return resized[y0 : y0 + self.target_h, x0 : x0 + self.target_w]

    def read_at(self, frame_idx: int) -> np.ndarray | None:
        if not self.is_valid() or self._cap is None:
            return None
        idx = int(frame_idx) % max(1, self.frame_count)
        if idx == self._last_idx and self._last_frame is not None:
            return self._last_frame
        if idx != self._last_idx + 1:
            self._cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ok, fr = self._cap.read()
        if not ok or fr is None:
            self._cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ok, fr = self._cap.read()
            idx = 0
        if not ok or fr is None:
            return self._last_frame
        self._last_idx = idx
        self._last_frame = self._resize_cover(fr)
        return self._last_frame

    def close(self) -> None:
        if self._cap is not None:
            self._cap.release()
            self._cap = None
        self._last_frame = None


@dataclass
class EffectRenderContext:
    width: int
    height: int
    fps: float
    duration_sec: float
    visual_analysis: VisualAnalysisDocument | None = None
    stitched_transcript: TranscriptDocument | None = None
    subtitle_mode: str = "english_clause"
    temp_dir: Path | None = None
    current_frame_bgr: np.ndarray | None = None
    adaptive_style: dict[str, Any] | None = None
    cache: dict[str, Any] = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        if self.cache is None:
            self.cache = {}

    def get_foreground_mask(
        self,
        frame_bgr: np.ndarray,
        face_box_norm: list[float] | None = None,
        frame_idx: int | None = None,
    ) -> np.ndarray:
        """Compute (or reuse cached) foreground speaker matte for `frame_idx` so multi-layer separation runs once."""
        if frame_idx is not None and self.cache.get("_fg_mask_idx") == frame_idx:
            cached = self.cache.get("_fg_mask")
            if cached is not None and cached.shape[:2] == frame_bgr.shape[:2]:
                return cached
        from app.services.visual_analysis import compute_foreground_mask

        mask = compute_foreground_mask(frame_bgr, face_box_norm=face_box_norm)
        if frame_idx is not None:
            self.cache["_fg_mask_idx"] = frame_idx
            self.cache["_fg_mask"] = mask
        return mask

    def close(self) -> None:
        for val in list(self.cache.values()):
            if hasattr(val, "close") and callable(val.close):
                try:
                    val.close()
                except Exception:  # noqa: BLE001
                    pass
        self.cache.clear()
        self.current_frame_bgr = None

    def telemetry_at(self, t_sec: float) -> FrameVisualTelemetry | None:
        if not self.visual_analysis or not self.visual_analysis.frames:
            return None
        return min(self.visual_analysis.frames, key=lambda f: abs(f.timestamp_sec - t_sec))

    def words_at(
        self,
        t_sec: float,
        window_sec: float = 1.6,
        subtitle_mode: str | None = None,
    ) -> list[dict[str, Any]]:
        """Return stationary 3-to-7-word subtitle page at `t_sec` (`english_clause` or `spoken_phonetic`)."""
        from app.core.caption_curator import get_locked_subtitle_page_at

        eff_mode = subtitle_mode or self.subtitle_mode or "english_clause"
        return get_locked_subtitle_page_at(
            self.stitched_transcript,
            t_sec,
            min_words=3,
            max_words=7,
            subtitle_mode=eff_mode,
            cache=self.cache,
        )

    def scene_palette_at(self, t_sec: float, seed_key: str = "scene") -> dict[str, Any]:
        """Extract/cache a vibrant scene-matched color palette from the live video frame around `t_sec`."""
        from app.core.video_theme_extractor import get_cached_scene_palette

        proj_seed = self.stitched_transcript.project_id if self.stitched_transcript else seed_key
        return get_cached_scene_palette(self.current_frame_bgr, t_sec, self.cache, seed_key=proj_seed)


def ease_in_out_cubic(p: float) -> float:
    p = max(0.0, min(1.0, p))
    return 4 * p * p * p if p < 0.5 else 1 - pow(-2 * p + 2, 3) / 2


def ease_out_back(p: float) -> float:
    p = max(0.0, min(1.0, p))
    c1 = 1.70158
    c3 = c1 + 1
    return 1 + c3 * pow(p - 1, 3) + c1 * pow(p - 1, 2)


def hex_to_rgba(hex_color: str, alpha: int = 255) -> tuple[int, int, int, int]:
    cleaned = hex_color.strip().lstrip("#")
    if len(cleaned) == 3:
        cleaned = "".join(c * 2 for c in cleaned)
    if len(cleaned) != 6:
        return (99, 102, 241, alpha)
    r = int(cleaned[0:2], 16)
    g = int(cleaned[2:4], 16)
    b = int(cleaned[4:6], 16)
    return (r, g, b, alpha)


def load_font(size: int, bold: bool = True, text: str = "") -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    has_non_ascii = any(ord(ch) > 127 for ch in text)
    if has_non_ascii:
        candidates: list[tuple[str, int]] = [
            ("C:/Windows/Fonts/Nirmala.ttc", 1 if bold else 0),
            ("C:/Windows/Fonts/NirmalaB.ttf", 0),
            ("C:/Windows/Fonts/Nirmala.ttf", 0),
            ("C:/Windows/Fonts/mangalb.ttf" if bold else "C:/Windows/Fonts/mangal.ttf", 0),
            ("C:/Windows/Fonts/lathab.ttf" if bold else "C:/Windows/Fonts/latha.ttf", 0),
            ("NotoSansDevanagari-Bold.ttf" if bold else "NotoSansDevanagari-Regular.ttf", 0),
            ("NotoSansTamil-Bold.ttf" if bold else "NotoSansTamil-Regular.ttf", 0),
            ("DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf", 0),
        ]
    else:
        candidates = (
            [
                ("C:/Windows/Fonts/segoeuib.ttf", 0),
                ("C:/Windows/Fonts/Nirmala.ttc", 1),
                ("C:/Windows/Fonts/arialbd.ttf", 0),
                ("DejaVuSans-Bold.ttf", 0),
            ]
            if bold
            else [
                ("C:/Windows/Fonts/segoeui.ttf", 0),
                ("C:/Windows/Fonts/Nirmala.ttc", 0),
                ("C:/Windows/Fonts/arial.ttf", 0),
                ("DejaVuSans.ttf", 0),
            ]
        )
    for path, face_idx in candidates:
        try:
            return ImageFont.truetype(path, size=max(12, size), index=face_idx)
        except OSError:
            continue
    return ImageFont.load_default()


_ROLE_FONT_CANDIDATES: dict[str, list[tuple[str, int]]] = {
    "display_condensed": [
        ("C:/Windows/Fonts/impact.ttf", 0),
        ("C:/Windows/Fonts/TCCEB.TTF", 0),
        ("C:/Windows/Fonts/bahnschrift.ttf", 0),
        ("C:/Windows/Fonts/segoeuib.ttf", 0),
        ("C:/Windows/Fonts/arialbd.ttf", 0),
    ],
    "sans_geometric_bold": [
        ("C:/Windows/Fonts/segoeuib.ttf", 0),
        ("C:/Windows/Fonts/GOTHICB.TTF", 0),
        ("C:/Windows/Fonts/TCB_____.TTF", 0),
        ("C:/Windows/Fonts/bahnschrift.ttf", 0),
        ("C:/Windows/Fonts/arialbd.ttf", 0),
    ],
    "sans_heavy": [
        ("C:/Windows/Fonts/seguibl.ttf", 0),
        ("C:/Windows/Fonts/segoeuib.ttf", 0),
        ("C:/Windows/Fonts/FRAHV.TTF", 0),
        ("C:/Windows/Fonts/ariblk.ttf", 0),
    ],
    "serif_bold": [
        ("C:/Windows/Fonts/georgiab.ttf", 0),
        ("C:/Windows/Fonts/palab.ttf", 0),
        ("C:/Windows/Fonts/BOD_B.TTF", 0),
        ("C:/Windows/Fonts/GARABD.TTF", 0),
        ("C:/Windows/Fonts/timesbd.ttf", 0),
    ],
    "script_calligraphic": [
        ("C:/Windows/Fonts/SCRIPTBL.TTF", 0),
        ("C:/Windows/Fonts/BRUSHSCI.TTF", 0),
        ("C:/Windows/Fonts/segoescb.ttf", 0),
        ("C:/Windows/Fonts/segoesc.ttf", 0),
        ("C:/Windows/Fonts/Gabriola.ttf", 0),
        ("C:/Windows/Fonts/segoeuii.ttf", 0),
    ],
    "handwriting": [
        ("C:/Windows/Fonts/segoescb.ttf", 0),
        ("C:/Windows/Fonts/segoesc.ttf", 0),
        ("C:/Windows/Fonts/Inkfree.ttf", 0),
        ("C:/Windows/Fonts/segoeprb.ttf", 0),
        ("C:/Windows/Fonts/BRUSHSCI.TTF", 0),
    ],
    "serif_italic": [
        ("C:/Windows/Fonts/georgiaz.ttf", 0),
        ("C:/Windows/Fonts/BOD_BI.TTF", 0),
        ("C:/Windows/Fonts/palabi.ttf", 0),
        ("C:/Windows/Fonts/georgiai.ttf", 0),
        ("C:/Windows/Fonts/timesi.ttf", 0),
    ],
    "sans_light": [
        ("C:/Windows/Fonts/segoeuil.ttf", 0),
        ("C:/Windows/Fonts/segoeuisl.ttf", 0),
        ("C:/Windows/Fonts/Candaral.ttf", 0),
        ("C:/Windows/Fonts/segoeui.ttf", 0),
    ],
    "sans_bold": [
        ("C:/Windows/Fonts/segoeuib.ttf", 0),
        ("C:/Windows/Fonts/GOTHICB.TTF", 0),
        ("C:/Windows/Fonts/calibrib.ttf", 0),
        ("C:/Windows/Fonts/trebucbd.ttf", 0),
        ("C:/Windows/Fonts/arialbd.ttf", 0),
    ],
    "mono": [
        ("C:/Windows/Fonts/consolab.ttf", 0),
        ("C:/Windows/Fonts/consola.ttf", 0),
    ],
}


def load_styled_font(
    size: int,
    role: str = "sans_bold",
    text: str = "",
) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    """Load a role-matched font (`serif_bold`, `script_calligraphic`, `sans_heavy`, `sans_geometric_bold`, etc.)."""
    # Indian Rupee (`₹`) is missing in script/display TTFs -> route safely to verified Rupee-capable bold fonts!
    if "₹" in text and role in ("script_calligraphic", "handwriting", "display_condensed", "serif_italic"):
        for path, face_idx in (
            ("C:/Windows/Fonts/georgiab.ttf", 0) if "serif" in role else ("C:/Windows/Fonts/seguibl.ttf", 0),
            ("C:/Windows/Fonts/segoeuib.ttf", 0),
            ("C:/Windows/Fonts/Nirmala.ttc", 1),
        ):
            try:
                return ImageFont.truetype(path, size=max(12, size), index=face_idx)
            except OSError:
                continue
    if any(ord(ch) > 127 and ch not in "✳★✦→↓↑←•—–×₹’‘“”" for ch in text):
        return load_font(size, bold=(role != "sans_light"), text=text)
    candidates = _ROLE_FONT_CANDIDATES.get(role, _ROLE_FONT_CANDIDATES["sans_bold"])
    for path, face_idx in candidates:
        try:
            return ImageFont.truetype(path, size=max(12, size), index=face_idx)
        except OSError:
            continue
    return load_font(size, bold=(role != "sans_light"), text=text)


def fit_styled_font(
    draw: ImageDraw.ImageDraw,
    text: str,
    max_width: int,
    start_size: int,
    *,
    role: str = "sans_bold",
    min_size: int = 16,
) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    """Pick the largest role-matched font <= `start_size` that fits `text` within `max_width`."""
    size = max(min_size, start_size)
    while size > min_size:
        font = load_styled_font(size, role=role, text=text)
        bbox = draw.textbbox((0, 0), text, font=font)
        if (bbox[2] - bbox[0]) <= max_width:
            return font
        size = max(min_size, int(size * 0.88))
    return load_styled_font(min_size, role=role, text=text)


def fit_font(
    draw: ImageDraw.ImageDraw,
    text: str,
    max_width: int,
    start_size: int,
    *,
    bold: bool = True,
    min_size: int = 16,
) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    """Pick the largest font <= start_size that fits `text` within `max_width`."""
    size = max(min_size, start_size)
    while size > min_size:
        font = load_font(size, bold=bold, text=text)
        bbox = draw.textbbox((0, 0), text, font=font)
        if (bbox[2] - bbox[0]) <= max_width:
            return font
        size = max(min_size, int(size * 0.88))
    return load_font(min_size, bold=bold, text=text)


def zoom_and_crop(frame_bgr: np.ndarray, scale: float, focal_x: float = 0.5, focal_y: float = 0.45) -> np.ndarray:
    """Smooth subpixel zoom centered on normalized `(focal_x, focal_y)`."""
    if scale <= 1.001:
        return frame_bgr
    h, w = frame_bgr.shape[:2]
    crop_w = w / scale
    crop_h = h / scale
    cx = float(np.clip(focal_x, 0.1, 0.9)) * w
    cy = float(np.clip(focal_y, 0.1, 0.9)) * h
    x1 = float(np.clip(cx - crop_w / 2.0, 0.0, max(0.0, w - crop_w)))
    y1 = float(np.clip(cy - crop_h / 2.0, 0.0, max(0.0, h - crop_h)))
    src = np.array([[x1, y1], [x1 + crop_w, y1], [x1, y1 + crop_h]], dtype=np.float32)
    dst = np.array([[0.0, 0.0], [float(w), 0.0], [0.0, float(h)]], dtype=np.float32)
    mat = cv2.getAffineTransform(src, dst)
    return cv2.warpAffine(frame_bgr, mat, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)


def alpha_composite_bgr_over_rgba(
    base_bgr: np.ndarray,
    overlay_rgba: Image.Image,
) -> np.ndarray:
    """Fast dirty-rect uint16 alpha blend of a Pillow RGBA overlay onto an OpenCV BGR frame (4x-12x faster)."""
    bbox = overlay_rgba.getbbox()
    if bbox is None:
        return base_bgr
    h, w = base_bgr.shape[:2]
    x0 = max(0, int(bbox[0]))
    y0 = max(0, int(bbox[1]))
    x1 = min(w, int(bbox[2]))
    y1 = min(h, int(bbox[3]))
    if x1 <= x0 or y1 <= y0:
        return base_bgr

    ov_crop = overlay_rgba.crop((x0, y0, x1, y1))
    ov = np.asarray(ov_crop, dtype=np.uint8)
    alpha = ov[:, :, 3:4].astype(np.uint16)
    inv_alpha = 255 - alpha
    ov_bgr = ov[:, :, 2::-1].astype(np.uint16)

    out = base_bgr.copy()
    roi = out[y0:y1, x0:x1].astype(np.uint16)
    out[y0:y1, x0:x1] = ((roi * inv_alpha + ov_bgr * alpha + 127) // 255).astype(np.uint8)
    return out


def composite_foreground_over(
    background_bgr: np.ndarray,
    foreground_bgr: np.ndarray,
    mask_u8: np.ndarray,
) -> np.ndarray:
    """Fast dirty-rect uint16 alpha composite of foreground over background using a uint8 matte mask."""
    bx, by, bw, bh = cv2.boundingRect(mask_u8)
    if bw <= 0 or bh <= 0:
        return background_bgr
    y0, y1 = by, min(background_bgr.shape[0], by + bh)
    x0, x1 = bx, min(background_bgr.shape[1], bx + bw)

    alpha = mask_u8[y0:y1, x0:x1, None].astype(np.uint16)
    inv_alpha = 255 - alpha
    out = background_bgr.copy()
    bg_roi = out[y0:y1, x0:x1].astype(np.uint16)
    fg_roi = foreground_bgr[y0:y1, x0:x1].astype(np.uint16)
    out[y0:y1, x0:x1] = ((fg_roi * alpha + bg_roi * inv_alpha + 127) // 255).astype(np.uint8)
    return out


def draw_rounded_card(
    draw: ImageDraw.ImageDraw,
    box: tuple[int, int, int, int],
    *,
    fill: tuple[int, int, int, int],
    outline: tuple[int, int, int, int] | None = None,
    radius: int = 18,
    width: int = 2,
) -> None:
    """Draw a grand glassmorphic studio card with soft multi-layer drop shadow, outer accent glow, and specular rim."""
    x1, y1, x2, y2 = int(box[0]), int(box[1]), int(box[2]), int(box[3])
    if x2 <= x1 + 4 or y2 <= y1 + 4:
        return
    # Soft multi-step elevation shadow
    if fill[3] >= 120:
        draw.rounded_rectangle((x1 + 4, y1 + 10, x2 + 4, y2 + 12), radius=radius + 2, fill=(0, 0, 0, 75))
        draw.rounded_rectangle((x1 + 2, y1 + 5, x2 + 2, y2 + 6), radius=radius + 1, fill=(0, 0, 0, 110))
    # Subtle outer accent halo when outlined
    if outline is not None and outline[3] >= 100:
        halo = (outline[0], outline[1], outline[2], min(65, outline[3] // 3))
        draw.rounded_rectangle((x1 - 3, y1 - 3, x2 + 3, y2 + 3), radius=radius + 3, outline=halo, width=width + 2)
    draw.rounded_rectangle((x1, y1, x2, y2), radius=radius, fill=fill, outline=outline, width=width)
    # Crisp glass top-edge specular sheen
    if (x2 - x1) > radius * 2 + 12 and fill[3] >= 140:
        draw.line(
            (x1 + radius, y1 + 2, x2 - radius, y1 + 2),
            fill=(255, 255, 255, 58),
            width=max(1, width // 2),
        )


def draw_frosted_glass_pill(
    canvas: Image.Image,
    box: tuple[int, int, int, int],
    *,
    base_frame_bgr: np.ndarray | None = None,
    tint_rgba: tuple[int, int, int, int] = (34, 34, 38, 165),
    border_rgba: tuple[int, int, int, int] = (255, 255, 255, 195),
    radius: int = 32,
    blur_sigma: float = 13.0,
    glow_rgb: tuple[int, int, int] | None = None,
    glow_center_rel: tuple[float, float] = (0.5, 0.54),
    flush_left: bool = False,
    opacity: float = 1.0,
) -> None:
    """Render an authentic Gaussian-blurred frosted glass pill with internal radial neon color bloom & white rim."""
    cw, ch = canvas.size
    x1 = max(0 if flush_left else 8, int(box[0]))
    y1 = max(8, int(box[1]))
    x2 = min(cw - 8, int(box[2]))
    y2 = min(ch - 8, int(box[3]))
    bw, bh = x2 - x1, y2 - y1
    if bw <= 10 or bh <= 10:
        return

    rad = min(radius, bh // 2, bw // 2)
    alpha_mul = float(np.clip(opacity, 0.0, 1.0))

    # 1. Soft drop shadow underneath the glass pill
    sh_draw = ImageDraw.Draw(canvas, "RGBA")
    sh_draw.rounded_rectangle(
        (x1 - (rad if flush_left else 0) + 4, y1 + 8, x2 + 6, y2 + 12),
        radius=rad + 2,
        fill=(0, 0, 0, int(92 * alpha_mul)),
    )

    # 2. Sample & Gaussian-blur live underlying video frame (auto-darken smoked glass on bright white walls!)
    if base_frame_bgr is not None and base_frame_bgr.shape[0] >= y2 and base_frame_bgr.shape[1] >= x2:
        roi_bgr = base_frame_bgr[y1:y2, x1:x2]
        ksize = int(max(5, round(blur_sigma * 2.5)) // 2 * 2 + 1)
        blurred_bgr = cv2.GaussianBlur(roi_bgr, (ksize, ksize), blur_sigma)
        blurred_rgb = blurred_bgr[:, :, ::-1].astype(np.float32)
        roi_luma = float(np.median(blurred_rgb))
        # On bright walls (e.g. white marble luma ~200), keep deep smoked opacity so white text pops crisply!
        if roi_luma > 135.0:
            t_alpha = min(0.92, max(0.84, (tint_rgba[3] / 255.0) * 0.96))
        else:
            t_alpha = (tint_rgba[3] / 255.0) * 0.78
        tint_vec = np.array([tint_rgba[0], tint_rgba[1], tint_rgba[2]], dtype=np.float32)
        glass_rgb = blurred_rgb * (1.0 - t_alpha) + tint_vec * t_alpha
        pill_alpha = int(248 * alpha_mul)
    else:
        glass_rgb = np.full((bh, bw, 3), [tint_rgba[0], tint_rgba[1], tint_rgba[2]], dtype=np.float32)
        pill_alpha = int(min(230, tint_rgba[3] + 35) * alpha_mul)

    # 3. Optional radial neon color bloom illuminating the frosted glass behind the Hero Word
    if glow_rgb is not None:
        yy, xx = np.ogrid[:bh, :bw]
        gx = float(glow_center_rel[0]) * bw
        gy = float(glow_center_rel[1]) * bh
        rx = max(24.0, bw * 0.36)
        ry = max(18.0, bh * 0.48)
        dist2 = ((xx - gx) / rx) ** 2 + ((yy - gy) / ry) ** 2
        bloom = np.exp(-dist2 * 1.45)[:, :, None] * 0.36
        glow_vec = np.array([glow_rgb[0], glow_rgb[1], glow_rgb[2]], dtype=np.float32)
        glass_rgb = glass_rgb * (1.0 - bloom) + glow_vec * bloom

    rgba_arr = np.zeros((bh, bw, 4), dtype=np.uint8)
    rgba_arr[:, :, :3] = np.clip(glass_rgb, 0, 255).astype(np.uint8)

    mask_img = Image.new("L", (bw, bh), 0)
    mdraw = ImageDraw.Draw(mask_img)
    mdraw.rounded_rectangle((-rad if flush_left else 0, 0, bw - 1, bh - 1), radius=rad, fill=pill_alpha)
    rgba_arr[:, :, 3] = np.asarray(mask_img, dtype=np.uint8)

    pill_img = Image.fromarray(rgba_arr, mode="RGBA")
    pdraw = ImageDraw.Draw(pill_img, "RGBA")
    # Crisp translucent white rim + subtle inner top sheen
    b_col = (border_rgba[0], border_rgba[1], border_rgba[2], int(border_rgba[3] * alpha_mul))
    pdraw.rounded_rectangle(
        (-rad if flush_left else 1, 1, bw - 2, bh - 2),
        radius=rad,
        outline=b_col,
        width=2,
    )
    if bw > rad * 2 + 10:
        pdraw.line(
            (4 if flush_left else rad, 3, bw - rad, 3),
            fill=(255, 255, 255, int(75 * alpha_mul)),
            width=1,
        )
    canvas.alpha_composite(pill_img, dest=(x1, y1))


def draw_gradient_glow_text(
    canvas: Image.Image,
    pos: tuple[int, int],
    text: str,
    *,
    font: ImageFont.FreeTypeFont | ImageFont.ImageFont,
    top_rgb: tuple[int, int, int],
    bottom_rgb: tuple[int, int, int],
    glow_rgb: tuple[int, int, int] | None = None,
    glow_sigma: float = 11.0,
    shadow_offset: tuple[int, int] = (3, 4),
    opacity: float = 1.0,
) -> tuple[int, int]:
    """Render ultra-crisp vertical-gradient typography with soft neon outer glow & subtle dark drop shadow."""
    if not text:
        return (0, 0)
    dummy = ImageDraw.Draw(canvas, "RGBA")
    bbox = dummy.textbbox((0, 0), text, font=font)
    tw = max(4, bbox[2] - bbox[0])
    th = max(4, bbox[3] - bbox[1])
    pad = int(max(18, round(glow_sigma * 2.4)))
    lw, lh = tw + pad * 2, th + pad * 2

    mask = Image.new("L", (lw, lh), 0)
    ImageDraw.Draw(mask).text((pad - bbox[0], pad - bbox[1]), text, font=font, fill=255)
    mask_np = np.asarray(mask, dtype=np.float32) / 255.0
    alpha_mul = float(np.clip(opacity, 0.0, 1.0))

    layer = np.zeros((lh, lw, 4), dtype=np.float32)

    # 1. Soft colored neon glow halo
    if glow_rgb is not None and glow_sigma > 0.5:
        k = int(max(5, round(glow_sigma * 2.5)) // 2 * 2 + 1)
        glow_a = cv2.GaussianBlur(mask_np, (k, k), glow_sigma)
        glow_a = np.clip(glow_a * 0.85, 0.0, 0.78) * alpha_mul
        layer[:, :, 0] = glow_rgb[0]
        layer[:, :, 1] = glow_rgb[1]
        layer[:, :, 2] = glow_rgb[2]
        layer[:, :, 3] = glow_a * 255.0

    # 2. Crisp dark drop shadow for legibility over bright backgrounds
    sx, sy = shadow_offset
    sh_mask = np.roll(np.roll(mask_np, sy, axis=0), sx, axis=1)
    sh_blur = cv2.GaussianBlur(sh_mask, (7, 7), 2.0) * 0.72 * alpha_mul
    sh_alpha = sh_blur[:, :, None]
    prev_a = layer[:, :, 3:4] / 255.0
    out_a = sh_alpha + prev_a * (1.0 - sh_alpha)
    safe_out = np.maximum(out_a, 1e-5)
    layer[:, :, :3] = (layer[:, :, :3] * prev_a * (1.0 - sh_alpha)) / safe_out
    layer[:, :, 3:4] = out_a * 255.0

    # 3. Vertical linear gradient fill inside glyph mask
    t_vals = np.linspace(0.0, 1.0, th, dtype=np.float32)[:, None]
    grad = np.zeros((lh, lw, 3), dtype=np.float32)
    y_slice = slice(pad, pad + th)
    for c in range(3):
        col_line = top_rgb[c] * (1.0 - t_vals) + bottom_rgb[c] * t_vals
        grad[y_slice, :, c] = col_line
    fg_a = (mask_np * alpha_mul)[:, :, None]
    prev_a = layer[:, :, 3:4] / 255.0
    out_a = fg_a + prev_a * (1.0 - fg_a)
    safe_out = np.maximum(out_a, 1e-5)
    layer[:, :, :3] = (grad * fg_a + layer[:, :, :3] * prev_a * (1.0 - fg_a)) / safe_out
    layer[:, :, 3:4] = out_a * 255.0

    layer_img = Image.fromarray(np.clip(layer, 0, 255).astype(np.uint8), mode="RGBA")
    dest_x = int(pos[0]) - pad
    dest_y = int(pos[1]) - pad
    canvas.alpha_composite(layer_img, dest=(dest_x, dest_y))
    return (tw, th)


def clip_text_words(text: str, max_chars: int) -> str:
    """Truncate text cleanly at a word boundary (NEVER slicing a word mid-syllable like 'marke' or 'NEW TE')."""
    s = " ".join(str(text or "").split()).strip()
    if max_chars <= 0 or len(s) <= max_chars:
        return s
    cut = s[:max_chars]
    # If the very next char is whitespace/punctuation, we already landed cleanly on a word boundary
    if len(s) > max_chars and s[max_chars] in " \t\n.,;:!?-|/":
        return cut.rstrip(" ,;:-/|")
    if " " in cut:
        whole = cut.rsplit(" ", 1)[0].rstrip(" ,;:-/|")
        if whole:
            return whole
    # Single word slightly over max_chars: keep whole word if reasonably close rather than garbling it
    first_word = s.split(" ", 1)[0]
    if len(first_word) <= max_chars + 4:
        return first_word
    return cut.rstrip(" ,;:-/|")


def project_3d_box(
    cx: float,
    cy: float,
    size: float,
    rot_y: float,
    rot_x: float = 0.28,
) -> tuple[list[tuple[float, float]], list[tuple[int, int]]]:
    """Simple isometric/perspective 3D cube wireframe/face projection for headless 3D fallback."""
    verts = [
        (-1, -1, -1),
        (1, -1, -1),
        (1, 1, -1),
        (-1, 1, -1),
        (-1, -1, 1),
        (1, -1, 1),
        (1, 1, 1),
        (-1, 1, 1),
    ]
    cy_r, sy_r = math.cos(rot_y), math.sin(rot_y)
    cx_r, sx_r = math.cos(rot_x), math.sin(rot_x)
    pts: list[tuple[float, float]] = []
    for x, y, z in verts:
        x1 = x * cy_r + z * sy_r
        z1 = -x * sy_r + z * cy_r
        y2 = y * cx_r - z1 * sx_r
        z2 = y * sx_r + z1 * cx_r
        persp = 3.2 / max(1.2, 3.8 - z2)
        pts.append((cx + x1 * size * persp, cy + y2 * size * persp))
    edges = [
        (0, 1),
        (1, 2),
        (2, 3),
        (3, 0),
        (4, 5),
        (5, 6),
        (6, 7),
        (7, 4),
        (0, 4),
        (1, 5),
        (2, 6),
        (3, 7),
    ]
    return pts, edges
