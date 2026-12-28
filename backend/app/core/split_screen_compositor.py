"""Focal-Tracked 50/50 Split-Screen Compositor.

Prevents full-screen opaque motion graphics or B-roll cutaways from obscuring the speaker,
family reactions, birthday cake moments, or focal products:
- Portrait 9:16: Top 48% animates in the graphic/B-roll (auto-trimmed to its active visual region),
  Bottom 52% smoothly crops & centers the speaker's face (YuNet tracked) or visual focal object
  (OpenCV edge/saliency center when no face is present) cleanly above the subtitle band!
- Landscape 16:9: Left 50% centers the live speaker/focal subject; Right 50% renders the graphic/B-roll.
"""

from __future__ import annotations

import cv2
import numpy as np

from app.schemas.visual_analysis import VisualAnalysisDocument


def _ease_out_cubic(t: float) -> float:
    u = max(0.0, min(1.0, float(t)))
    return 1.0 - (1.0 - u) ** 3


def _hex_to_bgr(hex_str: str | None) -> tuple[int, int, int]:
    raw = str(hex_str or "#f59e0b").strip().lstrip("#")
    if len(raw) == 3:
        raw = "".join(c * 2 for c in raw)
    if len(raw) != 6:
        return (11, 158, 245)
    try:
        r = int(raw[0:2], 16)
        g = int(raw[2:4], 16)
        b = int(raw[4:6], 16)
        return (b, g, r)
    except ValueError:
        return (11, 158, 245)


def estimate_focal_center_norm(
    live_bgr: np.ndarray,
    t_sec: float,
    visual_analysis: VisualAnalysisDocument | None = None,
) -> tuple[float, float, bool]:
    """Return smoothed `(cx_norm, cy_norm, has_face)` tracking face via YuNet or visual saliency object."""
    if visual_analysis is not None and visual_analysis.frames:
        win = [fr for fr in visual_analysis.frames if abs(fr.timestamp_sec - t_sec) <= 1.2]
        if not win:
            win = [min(visual_analysis.frames, key=lambda fr: abs(fr.timestamp_sec - t_sec))]
        w_sum = 0.0
        cx_acc = 0.0
        cy_acc = 0.0
        hits = 0
        for fr in win:
            if fr.face_box_norm and len(fr.face_box_norm) >= 4:
                dt = abs(fr.timestamp_sec - t_sec)
                wt = 1.0 / (0.20 + dt * dt)
                fx = float(fr.face_box_norm[0]) + 0.5 * float(fr.face_box_norm[2])
                fy = (
                    float(fr.eye_line_y_norm)
                    if fr.eye_line_y_norm is not None
                    else (float(fr.face_box_norm[1]) + 0.42 * float(fr.face_box_norm[3]))
                )
                w_sum += wt
                cx_acc += fx * wt
                cy_acc += fy * wt
                hits += 1
        if hits > 0 and w_sum > 0.0:
            return (
                max(0.15, min(0.85, cx_acc / w_sum)),
                max(0.15, min(0.82, cy_acc / w_sum)),
                True,
            )

    # No face detected (e.g., birthday cake, EV scooter, hands demo): compute center-weighted visual saliency
    h, w = live_bgr.shape[:2]
    small = cv2.resize(live_bgr, (96, 96), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    mag = cv2.magnitude(gx, gy)
    # Mild Gaussian center prior so noisy background borders don't pull the focal point to a corner
    yy, xx = np.mgrid[0:96, 0:96].astype(np.float32)
    prior = np.exp(-(((xx - 48.0) / 36.0) ** 2 + ((yy - 46.0) / 36.0) ** 2))
    energy = mag * prior
    total = float(energy.sum())
    if total > 1e-3:
        cx = float((energy * xx).sum() / total) / 96.0
        cy = float((energy * yy).sum() / total) / 96.0
        return (max(0.22, min(0.78, cx)), max(0.22, min(0.78, cy)), False)
    return (0.5, 0.46, False)


def _crop_to_pane_around_focal(
    src_bgr: np.ndarray,
    pane_w: int,
    pane_h: int,
    cx_norm: float,
    cy_norm: float,
    *,
    anchor_y_in_pane: float = 0.42,
) -> np.ndarray:
    """Aspect-preserving cover crop of `src_bgr` into `(pane_w, pane_h)` keeping `(cx_norm, cy_norm)` centered."""
    sh, sw = src_bgr.shape[:2]
    target_ar = pane_w / float(max(1, pane_h))
    src_ar = sw / float(max(1, sh))

    if src_ar > target_ar:
        # Source is wider than pane -> keep full height, crop width around cx_norm
        crop_h = sh
        crop_w = max(2, int(round(sh * target_ar)))
    else:
        # Source is taller than pane (e.g. 9:16 -> 9:8.3 bottom pane): keep full width, crop height around cy_norm
        crop_w = sw
        crop_h = max(2, int(round(sw / target_ar)))

    x0 = int(round(cx_norm * sw - crop_w * 0.50))
    y0 = int(round(cy_norm * sh - crop_h * anchor_y_in_pane))
    x0 = max(0, min(sw - crop_w, x0))
    y0 = max(0, min(sh - crop_h, y0))
    cropped = src_bgr[y0 : y0 + crop_h, x0 : x0 + crop_w]
    return cv2.resize(cropped, (pane_w, pane_h), interpolation=cv2.INTER_CUBIC)


def _fit_graphic_into_top_pane(
    gfx_bgr: np.ndarray,
    pane_w: int,
    pane_h: int,
    *,
    is_broll: bool = False,
) -> np.ndarray:
    """Fit a motion graphic or B-roll cleanly into `(pane_w, pane_h)` without squashing or cutting off text."""
    gh, gw = gfx_bgr.shape[:2]
    if is_broll:
        return _crop_to_pane_around_focal(gfx_bgr, pane_w, pane_h, 0.5, 0.45, anchor_y_in_pane=0.48)

    # Most full-screen portrait graphics put their hero visual/card in the upper-middle 0.04..0.74 band
    # (leaving 0.74..1.0 dark for subtitles). Crop that active band so text stays large, crisp, & zero-squish!
    if gh > gw:
        y_top = int(gh * 0.04)
        y_bot = int(gh * 0.74)
        active = gfx_bgr[y_top:y_bot, :]
    else:
        active = gfx_bgr

    ah, aw = active.shape[:2]
    # Scale to fit completely inside `(pane_w, pane_h)` preserving aspect ratio, padded with the graphic's edge color!
    scale = min(pane_w / float(max(1, aw)), pane_h / float(max(1, ah)))
    nw = max(2, int(round(aw * scale)))
    nh = max(2, int(round(ah * scale)))
    resized = cv2.resize(active, (nw, nh), interpolation=cv2.INTER_CUBIC)

    # Sample corner backdrop color of `active` so padding blends seamlessly with the card!
    bg_col = np.median(active[:8, :8].reshape(-1, 3), axis=0).astype(np.uint8)
    pane = np.empty((pane_h, pane_w, 3), dtype=np.uint8)
    pane[:, :] = bg_col
    ox = (pane_w - nw) // 2
    oy = (pane_h - nh) // 2
    pane[oy : oy + nh, ox : ox + nw] = resized
    return pane


def compose_focal_split_50_50(
    live_aroll_bgr: np.ndarray,
    graphic_or_broll_bgr: np.ndarray,
    *,
    progress: float,
    t_sec: float,
    visual_analysis: VisualAnalysisDocument | None = None,
    is_broll: bool = False,
    accent_hex: str | None = "#f59e0b",
) -> np.ndarray:
    """Animate a smooth focal-tracked 50/50 split-screen keeping live face/subject centered alongside the edit."""
    h, w = live_aroll_bgr.shape[:2]
    is_portrait = h >= w

    # Smooth slide-in (first 12%) and slide-out (last 10%)
    if progress < 0.12:
        slide_t = _ease_out_cubic(progress / 0.12)
    elif progress > 0.90:
        slide_t = _ease_out_cubic((1.0 - progress) / 0.10)
    else:
        slide_t = 1.0

    if slide_t <= 0.01:
        return live_aroll_bgr

    cx_norm, cy_norm, has_face = estimate_focal_center_norm(live_aroll_bgr, t_sec, visual_analysis)
    div_bgr = _hex_to_bgr(accent_hex)
    div_px = max(3, int(round(min(w, h) * 0.0045)))

    if is_portrait:
        # Target split: Top 48% = Graphic/B-roll, Bottom 52% = Live A-Roll with face/focal subject centered!
        target_split_y = int(round(h * 0.48))
        cur_split_y = max(2, int(round(target_split_y * slide_t)))
        bot_h = h - cur_split_y
        if bot_h < 16:
            return graphic_or_broll_bgr

        top_pane_full = _fit_graphic_into_top_pane(graphic_or_broll_bgr, w, target_split_y, is_broll=is_broll)
        # Keep face slightly above the lower subtitle zone (anchor_y=0.38 inside bottom pane)
        bot_pane = _crop_to_pane_around_focal(
            live_aroll_bgr,
            w,
            bot_h,
            cx_norm,
            cy_norm,
            anchor_y_in_pane=0.38 if has_face else 0.46,
        )

        out = np.empty_like(live_aroll_bgr)
        # Slide top pane down from top edge cleanly
        out[0:cur_split_y, :] = top_pane_full[target_split_y - cur_split_y : target_split_y, :]
        out[cur_split_y:h, :] = bot_pane

        # Crisp accent divider bar + subtle drop shadow below divider
        y_div_end = min(h, cur_split_y + div_px)
        out[cur_split_y:y_div_end, :] = div_bgr
        sh_end = min(h, y_div_end + 10)
        if sh_end > y_div_end:
            out[y_div_end:sh_end, :] = (out[y_div_end:sh_end, :].astype(np.float32) * 0.65).astype(np.uint8)
        return out

    # Landscape 16:9: Left 50% = Live A-Roll (focal centered), Right 50% = Graphic/B-Roll sliding in from right
    target_right_w = w // 2
    cur_right_w = max(2, int(round(target_right_w * slide_t)))
    left_w = w - cur_right_w
    if left_w < 16:
        return graphic_or_broll_bgr

    right_pane_full = _fit_graphic_into_top_pane(graphic_or_broll_bgr, target_right_w, h, is_broll=is_broll)
    left_pane = _crop_to_pane_around_focal(
        live_aroll_bgr,
        left_w,
        h,
        cx_norm,
        cy_norm,
        anchor_y_in_pane=0.40 if has_face else 0.48,
    )

    out = np.empty_like(live_aroll_bgr)
    out[:, 0:left_w] = left_pane
    out[:, left_w:w] = right_pane_full[:, 0:cur_right_w]
    x_div_end = min(w, left_w + div_px)
    out[:, left_w:x_div_end] = div_bgr
    return out
