"""Green Screen: chroma-key or AI matting backdrop replacement."""

from __future__ import annotations

import cv2
import numpy as np

from app.core.render_primitives import EffectRenderContext, composite_foreground_over, hex_to_rgba
from app.services.visual_analysis import compute_foreground_mask


def apply_frame(frame_bgr: np.ndarray, progress: float, frame_idx: int, event, context: EffectRenderContext):
    h, w = frame_bgr.shape[:2]
    params = event.parameters
    mode = str(params.get("mode", "ai_matte"))

    c_top = hex_to_rgba(str(params.get("bg_color_top", "#0f172a")))
    c_bot = hex_to_rgba(str(params.get("bg_color_bottom", "#312e81")))
    t = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None, None]
    top_bgr = np.array([c_top[2], c_top[1], c_top[0]], dtype=np.float32)
    bot_bgr = np.array([c_bot[2], c_bot[1], c_bot[0]], dtype=np.float32)
    bg = np.broadcast_to((top_bgr * (1.0 - t) + bot_bgr * t), (h, w, 3)).astype(np.uint8)

    if mode == "chroma_green":
        hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
        green = cv2.inRange(hsv, np.array([35, 50, 40]), np.array([85, 255, 255]))
        mask = cv2.GaussianBlur(cv2.bitwise_not(green), (7, 7), 0)
    else:
        mask = compute_foreground_mask(frame_bgr)

    return composite_foreground_over(bg, frame_bgr, mask)
