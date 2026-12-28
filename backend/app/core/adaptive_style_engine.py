"""Adaptive Theme, Visual-Context, Audio-Energy & Portrait/Landscape Layout Engine for all video skills.

Solves:
1. Default hardcoded skill colors: customizes accent, backdrop, and ink colors to match the video's
   detected niche/theme, live frame brightness (e.g. bright marble wall vs dark studio), and audio energy.
2. Text visibility failures: measures local background luminance behind every text region and guarantees
   high-contrast ink + shadow/scrim so white text NEVER disappears on bright walls.
3. Aspect-ratio & face-anchored placement: dynamically adapts badge/text/phone/counter positions between
   vertical 9:16 Reels and horizontal 16:9 widescreen, keeping behind-head graphics in open headspace above
   the shoulders and strictly above lower-third captions.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np

from app.core.render_primitives import hex_to_rgba

# Harmonized studio palettes per auto-detected video theme pack
_THEME_PALETTES: dict[str, dict[str, str]] = {
    "finance_authority": {
        "accent": "#F59E0B",  # Rich Royal Amber-Gold
        "secondary": "#10B981",  # Trust Emerald
        "backdrop_dark": "#0F1B33",  # Deep Authority Navy
        "backdrop_light": "#F6F1E6",  # Warm Ivory Editorial
        "ink_light_bg": "#111A2E",  # Midnight Navy Ink (ultra-crisp on bright walls!)
        "wall_swap": "#14274E",  # Executive Slate-Navy (replaces default bright orange!)
    },
    "travel_lifestyle": {
        "accent": "#0EA5E9",  # Vibrant Sky Cyan
        "secondary": "#F59E0B",  # Golden Hour Amber
        "backdrop_dark": "#0D2D3A",  # Deep Ocean Teal
        "backdrop_light": "#EFF8FB",  # Breezy Mist Paper
        "ink_light_bg": "#0B2936",
        "wall_swap": "#0E4D64",
    },
    "tech_modern": {
        "accent": "#06B6D4",  # Electric Cyan
        "secondary": "#6366F1",  # Precision Indigo
        "backdrop_dark": "#0B1120",  # Obsidian Tech Slate
        "backdrop_light": "#EDF3FA",
        "ink_light_bg": "#0E172A",
        "wall_swap": "#111E38",
    },
    "health_trust": {
        "accent": "#14B8A6",  # Clinical Teal
        "secondary": "#F97316",  # Warm Vitality Coral
        "backdrop_dark": "#0C2E2B",
        "backdrop_light": "#EDF7F5",
        "ink_light_bg": "#0F2F2B",
        "wall_swap": "#114742",
    },
    "viral_storytelling": {
        "accent": "#E11D48",  # Dramatic Crimson
        "secondary": "#FACC15",  # Electric Gold
        "backdrop_dark": "#191520",
        "backdrop_light": "#F7F3EF",
        "ink_light_bg": "#18141E",
        "wall_swap": "#2A1636",
    },
    "eclipse_poster": {
        "accent": "#D30D0F",
        "secondary": "#111111",
        "backdrop_dark": "#0B0B0D",
        "backdrop_light": "#ECEAE6",
        "ink_light_bg": "#111114",
        "wall_swap": "#16161A",
    },
    "agency_pro": {
        "accent": "#E51A1A",
        "secondary": "#F59E0B",
        "backdrop_dark": "#111827",
        "backdrop_light": "#F7F5F0",
        "ink_light_bg": "#141822",
        "wall_swap": "#D97706",
    },
    "lightbox_editorial": {
        "accent": "#F0352B",
        "secondary": "#18181B",
        "backdrop_dark": "#141417",
        "backdrop_light": "#F2F2F2",
        "ink_light_bg": "#141418",
        "wall_swap": "#EAE8E3",
    },
    "vlog_cinematic": {
        "accent": "#F6B808",
        "secondary": "#7C3AED",
        "backdrop_dark": "#1D1626",
        "backdrop_light": "#F7F2E8",
        "ink_light_bg": "#1D1626",
        "wall_swap": "#2B1E3D",
    },
    "amethyst_glass": {
        "accent": "#8A2FD2",
        "secondary": "#C8142F",
        "backdrop_dark": "#261240",
        "backdrop_light": "#EFE3F8",
        "ink_light_bg": "#2B1742",
        "wall_swap": "#E4CCF4",
    },
    "gym_hype": {
        "accent": "#DE171A",
        "secondary": "#14B8A6",
        "backdrop_dark": "#0B1618",
        "backdrop_light": "#E6EFEF",
        "ink_light_bg": "#0F1D20",
        "wall_swap": "#0E2528",
    },
}


@dataclass(frozen=True)
class AdaptiveStyleSpec:
    theme_id: str
    visual_style_mode: str
    audio_energy: str
    bg_luma: float
    is_light_bg: bool
    is_portrait: bool
    accent_hex: str
    secondary_hex: str
    wall_swap_hex: str
    backdrop_light_hex: str
    backdrop_dark_hex: str
    text_on_video_rgba: tuple[int, int, int, int]
    shadow_on_video_rgba: tuple[int, int, int, int]
    pill_bg_rgba: tuple[int, int, int, int]
    pill_text_rgba: tuple[int, int, int, int]


@dataclass(frozen=True)
class FaceSafeLayout:
    is_portrait: bool
    face_cx: float
    face_cy: float
    head_top_y: float
    chin_y: float
    face_w: float
    face_h: float
    behind_text_y: float
    left_flank_x: float
    right_flank_x: float
    flank_y: float
    safe_bottom_y: float


def measure_region_luma(
    frame_bgr: np.ndarray | None,
    y0_norm: float = 0.06,
    y1_norm: float = 0.45,
    x0_norm: float = 0.08,
    x1_norm: float = 0.92,
) -> float:
    """Measure median perceptual brightness (0..255) of a region in `frame_bgr`."""
    if frame_bgr is None or frame_bgr.size == 0:
        return 72.0
    h, w = frame_bgr.shape[:2]
    ya, yb = max(0, int(h * y0_norm)), min(h, max(1, int(h * y1_norm)))
    xa, xb = max(0, int(w * x0_norm)), min(w, max(1, int(w * x1_norm)))
    roi = frame_bgr[ya:yb, xa:xb]
    if roi.size == 0:
        return 72.0
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    return float(np.median(gray))


def _adjust_hex_for_audio(hex_color: str, audio_energy: str) -> str:
    """Subtly intensify saturation on high-energy audio or soften slightly on calm/intimate speech."""
    if audio_energy not in ("high_energy", "calm_intimate"):
        return hex_color
    r, g, b, _ = hex_to_rgba(hex_color, 255)
    bgr = np.uint8([[[b, g, r]]])
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV).astype(np.float32)
    if audio_energy == "high_energy":
        hsv[0, 0, 1] = min(255.0, hsv[0, 0, 1] * 1.15)
        hsv[0, 0, 2] = min(255.0, hsv[0, 0, 2] * 1.08)
    else:
        hsv[0, 0, 1] = max(40.0, hsv[0, 0, 1] * 0.86)
    out_bgr = cv2.cvtColor(hsv.clip(0, 255).astype(np.uint8), cv2.COLOR_HSV2BGR)[0, 0]
    return f"#{int(out_bgr[2]):02x}{int(out_bgr[1]):02x}{int(out_bgr[0]):02x}"


def resolve_adaptive_style(
    frame_bgr: np.ndarray | None,
    event: Any | None,
    ctx: Any | None,
    *,
    region_y0: float = 0.06,
    region_y1: float = 0.44,
    default_accent_hex: str | None = None,
) -> AdaptiveStyleSpec:
    """Resolve theme-, visual-brightness-, audio-energy-, and orientation-aware colors for any skill."""
    h, w = frame_bgr.shape[:2] if frame_bgr is not None and frame_bgr.size else (1280, 720)
    is_portrait = h >= w

    ctx_meta: dict[str, Any] = {}
    if ctx is not None:
        raw_meta = getattr(ctx, "adaptive_style", None)
        if isinstance(raw_meta, dict):
            ctx_meta = raw_meta

    ev_params: dict[str, Any] = (getattr(event, "parameters", None) or {}) if event is not None else {}
    v_mode = str(ctx_meta.get("visual_style_mode") or ev_params.get("_visual_style_mode") or "ai_all_combined")
    theme_id = str(ctx_meta.get("theme_id") or ev_params.get("_theme_id") or "finance_authority")
    audio_energy = str(ctx_meta.get("audio_energy") or "balanced_conversational")

    # Unified Top-40 ColorHunt Studio Palette takes highest priority so ALL skills in one video share 1 cohesive look!
    from app.core.color_palettes import get_active_studio_palette, get_palette_by_id

    active_studio_pal = get_active_studio_palette()
    if active_studio_pal is None:
        raw_pid = str(ctx_meta.get("color_palette_id") or ev_params.get("_color_palette_id") or "").strip()
        if raw_pid and raw_pid.lower() != "auto":
            active_studio_pal = get_palette_by_id(raw_pid)

    if active_studio_pal is not None:
        pal = {
            "accent": active_studio_pal.accent_hex,
            "secondary": active_studio_pal.secondary_hex,
            "backdrop_dark": active_studio_pal.surface_dark_hex,
            "backdrop_light": active_studio_pal.surface_light_hex,
            "ink_light_bg": active_studio_pal.surface_dark_hex,
            "wall_swap": active_studio_pal.primary_hex,
        }
        accent_hex = active_studio_pal.accent_hex
        secondary_hex = active_studio_pal.secondary_hex
    else:
        # Fallback when no studio palette context is active (e.g. standalone unit tests)
        pal_key = (
            v_mode
            if v_mode
            in ("eclipse_poster", "agency_pro", "lightbox_editorial", "vlog_cinematic", "amethyst_glass", "gym_hype")
            else theme_id
        )
        pal = _THEME_PALETTES.get(pal_key, _THEME_PALETTES["finance_authority"])

        # Honor explicit non-default accent if user/brand customized it; otherwise adapt to theme + audio energy
        accent_hex = str(ctx_meta.get("accent_hex") or pal["accent"])
        secondary_hex = str(ctx_meta.get("secondary_hex") or pal["secondary"])
        if default_accent_hex and v_mode in (
            "eclipse_poster",
            "agency_pro",
            "lightbox_editorial",
            "vlog_cinematic",
            "amethyst_glass",
            "gym_hype",
        ):
            accent_hex = default_accent_hex

        accent_hex = _adjust_hex_for_audio(accent_hex, audio_energy)
        secondary_hex = _adjust_hex_for_audio(secondary_hex, audio_energy)

    bg_luma = measure_region_luma(frame_bgr, y0_norm=region_y0, y1_norm=region_y1)
    is_light_bg = bg_luma >= 148.0

    if is_light_bg:
        # Bright backdrop (e.g., white marble wall): use crisp deep theme-ink + soft light edge glow!
        text_on_video = hex_to_rgba(pal["ink_light_bg"], 252)
        shadow_on_video = (255, 255, 255, 185)
        pill_bg = hex_to_rgba(pal["backdrop_dark"], 238)
        pill_text = hex_to_rgba(pal["backdrop_light"], 255) if active_studio_pal else (255, 255, 255, 255)
    else:
        # Dark/rich backdrop: use pure crisp light surface + deep shadow
        text_on_video = hex_to_rgba(pal["backdrop_light"], 255) if active_studio_pal else (255, 255, 255, 255)
        shadow_on_video = (8, 10, 16, 220)
        pill_bg = hex_to_rgba(pal["backdrop_light"], 242) if active_studio_pal else (248, 250, 254, 240)
        pill_text = hex_to_rgba(pal["ink_light_bg"], 255)

    return AdaptiveStyleSpec(
        theme_id=theme_id,
        visual_style_mode=v_mode,
        audio_energy=audio_energy,
        bg_luma=bg_luma,
        is_light_bg=is_light_bg,
        is_portrait=is_portrait,
        accent_hex=accent_hex,
        secondary_hex=secondary_hex,
        wall_swap_hex=pal["wall_swap"],
        backdrop_light_hex=pal["backdrop_light"],
        backdrop_dark_hex=pal["backdrop_dark"],
        text_on_video_rgba=text_on_video,
        shadow_on_video_rgba=shadow_on_video,
        pill_bg_rgba=pill_bg,
        pill_text_rgba=pill_text,
    )


def compute_face_safe_layout(
    w: int,
    h: int,
    face_box_norm: list[float] | None,
) -> FaceSafeLayout:
    """Compute orientation-aware & face-anchored layout coordinates so nothing clips behind shoulders or captions."""
    is_portrait = h >= w
    if face_box_norm and len(face_box_norm) == 4:
        fx, fy, fw, fh = face_box_norm
        face_cx = (fx + 0.5 * fw) * w
        face_cy = (fy + 0.48 * fh) * h
        face_w = max(w * 0.14, fw * w)
        face_h = max(h * 0.14, fh * h)
        head_top_y = max(h * 0.08, (fy - 0.14 * fh) * h)
        chin_y = min(h * 0.85, (fy + 1.05 * fh) * h)
    else:
        face_cx = w * 0.50
        face_cy = h * (0.48 if is_portrait else 0.46)
        face_w = w * (0.34 if is_portrait else 0.18)
        face_h = h * (0.26 if is_portrait else 0.34)
        head_top_y = face_cy - face_h * 0.58
        chin_y = face_cy + face_h * 0.54

    # Place behind-head display text skimming ABOVE the top of the hairline so 80%+ of every letter is legible!
    if is_portrait:
        behind_text_y = max(h * 0.16, min(h * 0.36, head_top_y - face_h * 0.06))
        left_flank_x = max(w * 0.19, face_cx - face_w * 0.88)
        right_flank_x = min(w * 0.81, face_cx + face_w * 0.88)
        flank_y = max(h * 0.19, min(head_top_y + face_h * 0.10, h * 0.38))
        safe_bottom_y = h * 0.69
    else:
        # Horizontal 16:9 widescreen: spread badges generously into left & right thirds beside the speaker!
        behind_text_y = max(h * 0.15, min(h * 0.34, head_top_y))
        left_flank_x = max(w * 0.18, face_cx - face_w * 1.45)
        right_flank_x = min(w * 0.82, face_cx + face_w * 1.45)
        flank_y = max(h * 0.24, min(face_cy - face_h * 0.12, h * 0.48))
        safe_bottom_y = h * 0.80

    return FaceSafeLayout(
        is_portrait=is_portrait,
        face_cx=face_cx,
        face_cy=face_cy,
        head_top_y=head_top_y,
        chin_y=chin_y,
        face_w=face_w,
        face_h=face_h,
        behind_text_y=behind_text_y,
        left_flank_x=left_flank_x,
        right_flank_x=right_flank_x,
        flank_y=flank_y,
        safe_bottom_y=safe_bottom_y,
    )


@dataclass(frozen=True)
class SeparationAssessment:
    """Measures whether subject (face/hair/body) cleanly separates from background for cutout/behind-head effects."""

    matting_clean: bool
    separation_score: float  # 0.0 (blended/messy) .. 1.0 (razor-clean studio backdrop)
    hair_bg_delta_e: float
    body_bg_delta_e: float
    bg_around_head_luma: float
    hair_luma: float
    reason: str


def _median_cie_lab(bgr_roi: np.ndarray) -> np.ndarray:
    """Return true perceptual CIE76 (L* 0..100, a* -128..127, b* -128..127) median of a BGR ROI."""
    if bgr_roi is None or bgr_roi.size == 0:
        return np.array([50.0, 0.0, 0.0], dtype=np.float32)
    lab = cv2.cvtColor(bgr_roi, cv2.COLOR_BGR2LAB).astype(np.float32)
    med = np.median(lab.reshape(-1, 3), axis=0)
    return np.array([med[0] * (100.0 / 255.0), med[1] - 128.0, med[2] - 128.0], dtype=np.float32)


def _median_luma(bgr_roi: np.ndarray) -> float:
    if bgr_roi is None or bgr_roi.size == 0:
        return 128.0
    gray = cv2.cvtColor(bgr_roi, cv2.COLOR_BGR2GRAY)
    return float(np.median(gray))


def score_frame_subject_separation(
    frame_bgr: np.ndarray,
    face_box_norm: list[float] | None = None,
) -> SeparationAssessment:
    """Evaluate hair, face, and torso contrast against the background wall/chair on one BGR frame."""
    if frame_bgr is None or frame_bgr.size == 0:
        return SeparationAssessment(
            matting_clean=False,
            separation_score=0.0,
            hair_bg_delta_e=0.0,
            body_bg_delta_e=0.0,
            bg_around_head_luma=0.0,
            hair_luma=0.0,
            reason="Empty frame — defaulting to After Effects full-screen motion graphics.",
        )

    h, w = frame_bgr.shape[:2]
    fbox = face_box_norm
    if not (fbox and len(fbox) == 4):
        try:
            from app.services.visual_analysis import detect_faces_and_eyes_yunet

            hits = detect_faces_and_eyes_yunet(frame_bgr)
            if hits:
                # Pick largest/most-confident face
                best = max(hits, key=lambda it: it["box"][2] * it["box"][3])
                bx, by, bw, bh = best["box"]
                fbox = [bx / float(w), by / float(h), bw / float(w), bh / float(h)]
        except Exception:  # noqa: BLE001
            fbox = None

    if fbox and len(fbox) == 4:
        fx, fy, fw, fh = [float(v) for v in fbox]
    else:
        fx, fy, fw, fh = (0.34, 0.24, 0.32, 0.24) if h >= w else (0.40, 0.22, 0.20, 0.30)

    def _crop(xn0: float, yn0: float, xn1: float, yn1: float) -> np.ndarray:
        x0 = max(0, min(w - 1, int(round(xn0 * w))))
        x1 = max(x0 + 1, min(w, int(round(xn1 * w))))
        y0 = max(0, min(h - 1, int(round(yn0 * h))))
        y1 = max(y0 + 1, min(h, int(round(yn1 * h))))
        return frame_bgr[y0:y1, x0:x1]

    # 1. Hair / hairline band (top edge of YuNet face box — guaranteed on hair/crown, not wall above!)
    hair_roi = _crop(fx + 0.16 * fw, max(0.01, fy - 0.08 * fh), fx + 0.84 * fw, fy + 0.16 * fh)
    # 2. Upper torso / shoulders band below chin
    body_roi = _crop(fx - 0.18 * fw, fy + 1.08 * fh, fx + 1.18 * fw, min(0.92, fy + 1.70 * fh))
    # 3. Halo flanking left/right/top of head (outside ears/hair width, catches high-back chairs & dark wall!)
    halo_left = _crop(max(0.01, fx - 0.50 * fw), max(0.02, fy - 0.10 * fh), max(0.03, fx - 0.16 * fw), fy + 0.78 * fh)
    halo_right = _crop(min(0.97, fx + 1.16 * fw), max(0.02, fy - 0.10 * fh), min(0.99, fx + 1.50 * fw), fy + 0.78 * fh)
    halo_top = _crop(
        max(0.05, fx + 0.05 * fw), max(0.01, fy - 0.42 * fh), min(0.95, fx + 0.95 * fw), max(0.03, fy - 0.18 * fh)
    )
    # 4. Outer background wall (far left/right/top margins) to detect chairs/objects behind head!
    wall_left = _crop(0.02, max(0.02, fy - 0.20 * fh), max(0.06, fx - 0.40 * fw), fy + 0.70 * fh)
    wall_right = _crop(min(0.94, fx + 1.40 * fw), max(0.02, fy - 0.20 * fh), 0.98, fy + 0.70 * fh)

    halo_samples = [r.reshape(-1, 3) for r in (halo_left, halo_right, halo_top) if r.size > 0]
    if halo_samples:
        halo_all = np.vstack(halo_samples).reshape(-1, 1, 3)
        bg_lab = _median_cie_lab(halo_all)
        bg_luma = _median_luma(halo_all)
        bg_gray = cv2.cvtColor(halo_all, cv2.COLOR_BGR2GRAY).astype(np.float32)
        bg_std = float(np.std(bg_gray))
    else:
        bg_lab = np.array([50.0, 0.0, 0.0], dtype=np.float32)
        bg_luma = 128.0
        bg_std = 30.0

    wall_samples = [r.reshape(-1, 3) for r in (wall_left, wall_right) if r.size > 0]
    if wall_samples:
        wall_all = np.vstack(wall_samples).reshape(-1, 1, 3)
        wall_lab = _median_cie_lab(wall_all)
        wall_luma = _median_luma(wall_all)
    else:
        wall_lab = bg_lab
        wall_luma = bg_luma

    hair_lab = _median_cie_lab(hair_roi)
    body_lab = _median_cie_lab(body_roi)
    hair_luma = _median_luma(hair_roi)
    body_luma = _median_luma(body_roi)

    # Measure minimum contrast on left/right/top flanks individually so a chair on ONE side or behind neck is caught!
    side_des = [
        float(np.linalg.norm(hair_lab - _median_cie_lab(r))) for r in (halo_left, halo_right, halo_top) if r.size > 0
    ]
    hair_de = float(np.median(side_des)) if side_des else float(np.linalg.norm(hair_lab - bg_lab))
    min_side_de = min(side_des) if side_des else hair_de
    body_de = float(np.linalg.norm(body_lab - wall_lab))

    # Chair-behind-head detector: halo immediately behind head is MUCH darker than outer wall OR blends with dark hair!
    flank_luma = min(_median_luma(halo_left), _median_luma(halo_right))
    halo_dark_frac = float(np.mean(bg_gray < 68.0)) if halo_samples else 0.0
    chair_behind_head = bool(
        (wall_luma - flank_luma > 42.0 and flank_luma < 95.0)
        or (halo_dark_frac > 0.30 and hair_luma < 90.0 and wall_luma > 105.0)
    )
    dark_on_dark = bool((bg_luma < 74.0 or flank_luma < 62.0) and (hair_luma < 85.0 or body_luma < 85.0))

    # Edge clarity around the head boundary
    head_ring = _crop(
        max(0.0, fx - 0.30 * fw), max(0.0, fy - 0.22 * fh), min(1.0, fx + 1.30 * fw), min(1.0, fy + 1.15 * fh)
    )
    if head_ring.size > 0:
        g_ring = cv2.cvtColor(head_ring, cv2.COLOR_BGR2GRAY).astype(np.float32)
        gx = cv2.Sobel(g_ring, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(g_ring, cv2.CV_32F, 0, 1, ksize=3)
        grad_p90 = float(np.percentile(np.hypot(gx, gy), 90))
    else:
        grad_p90 = 20.0

    # Weighted 0..1 separation score
    hair_term = min(1.0, (0.65 * hair_de + 0.35 * min_side_de) / 40.0)
    body_term = min(1.0, body_de / 36.0)
    edge_term = min(1.0, grad_p90 / 95.0)
    clutter_penalty = max(0.0, (bg_std - 48.0) / 110.0)
    dark_penalty = (0.30 if dark_on_dark else 0.0) + (0.28 if chair_behind_head else 0.0)
    score = max(0.0, min(1.0, 0.48 * hair_term + 0.28 * body_term + 0.24 * edge_term - clutter_penalty - dark_penalty))

    matting_clean = bool(
        score >= 0.56 and hair_de >= 24.0 and min_side_de >= 16.0 and not dark_on_dark and not chair_behind_head
    )
    if matting_clean:
        reason = (
            f"Clean subject/background separation (score={score:.2f}, hair ΔE={hair_de:.1f}, bg luma={bg_luma:.0f})."
        )
    elif chair_behind_head:
        reason = (
            f"Chair/dark object behind head (score={score:.2f}, wall={wall_luma:.0f} vs flank={flank_luma:.0f}, "
            f"dark_halo={halo_dark_frac:.0%}) — avoiding cutouts, using After Effects full-screen motion graphics."
        )
    elif dark_on_dark:
        reason = (
            f"Dark-on-dark subject/hair blend (score={score:.2f}, hair ΔE={hair_de:.1f}, "
            f"bg luma={bg_luma:.0f}, flank={flank_luma:.0f}) — switching to After Effects motion graphics."
        )
    else:
        reason = (
            f"Low hair/body separation from background (score={score:.2f}, hair ΔE={hair_de:.1f}, "
            f"min flank ΔE={min_side_de:.1f}) — avoiding cutouts, using After Effects full-screen motion graphics."
        )
    return SeparationAssessment(
        matting_clean=matting_clean,
        separation_score=round(score, 3),
        hair_bg_delta_e=round(hair_de, 1),
        body_bg_delta_e=round(body_de, 1),
        bg_around_head_luma=round(bg_luma, 1),
        hair_luma=round(hair_luma, 1),
        reason=reason,
    )


def assess_subject_background_separation(
    video_path: Any,
    visual_analysis: Any | None = None,
    *,
    sample_count: int = 5,
    require_neural_model: bool = True,
) -> SeparationAssessment:
    """Sample frames across the A-roll video to decide whether subject cutouts will look razor-clean or messy."""
    from pathlib import Path

    if require_neural_model:
        try:
            from app.services.visual_analysis import has_neural_matting_backend

            if not has_neural_matting_backend():
                return SeparationAssessment(
                    matting_clean=False,
                    separation_score=0.0,
                    hair_bg_delta_e=0.0,
                    body_bg_delta_e=0.0,
                    bg_around_head_luma=0.0,
                    hair_luma=0.0,
                    reason=(
                        "No neural matting model (ISNet/BiRefNet/MediaPipe) installed — avoiding coarse cutouts "
                        "and using After Effects full-screen motion graphics."
                    ),
                )
        except Exception:  # noqa: BLE001
            pass

    p = Path(str(video_path))
    if not p.is_file():
        return SeparationAssessment(
            matting_clean=False,
            separation_score=0.0,
            hair_bg_delta_e=0.0,
            body_bg_delta_e=0.0,
            bg_around_head_luma=0.0,
            hair_luma=0.0,
            reason="Video file unavailable — defaulting to After Effects full-screen motion graphics.",
        )

    cap = cv2.VideoCapture(str(p))
    if not cap.isOpened():
        return SeparationAssessment(
            matting_clean=False,
            separation_score=0.0,
            hair_bg_delta_e=0.0,
            body_bg_delta_e=0.0,
            bg_around_head_luma=0.0,
            hair_luma=0.0,
            reason="Could not decode A-roll frames — defaulting to After Effects full-screen motion graphics.",
        )

    assessments: list[SeparationAssessment] = []
    try:
        total_f = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
        dur = total_f / max(1.0, fps) if total_f > 0 else 10.0
        va_frames = list(getattr(visual_analysis, "frames", None) or []) if visual_analysis else []
        for idx in range(max(1, sample_count)):
            frac = (idx + 0.5) / float(max(1, sample_count))
            t_sec = frac * dur
            if total_f > 0:
                cap.set(cv2.CAP_PROP_POS_FRAMES, min(total_f - 1, int(frac * total_f)))
            else:
                cap.set(cv2.CAP_PROP_POS_MSEC, t_sec * 1000.0)
            ok, fr = cap.read()
            if not ok or fr is None:
                continue
            fbox = None
            if va_frames:
                near = min(va_frames, key=lambda x: abs(float(getattr(x, "timestamp_sec", 0.0)) - t_sec))
                if (
                    getattr(near, "face_box_norm", None)
                    and abs(float(getattr(near, "timestamp_sec", 0.0)) - t_sec) <= 1.5
                ):
                    fbox = list(near.face_box_norm)
            if fbox is None:
                # Only score real speaker frames — never score car dashboards/screens with a dummy center box!
                try:
                    from app.services.visual_analysis import detect_faces_and_eyes_yunet

                    det = detect_faces_and_eyes_yunet(fr)
                    if det:
                        fh_f, fw_f = fr.shape[:2]
                        bx, by, bw, bh = det[0]["box"]
                        fbox = [bx / float(fw_f), by / float(fh_f), bw / float(fw_f), bh / float(fh_f)]
                except Exception:  # noqa: BLE001
                    fbox = None
            if fbox is None:
                continue
            assessments.append(score_frame_subject_separation(fr, face_box_norm=fbox))
    finally:
        cap.release()

    if not assessments:
        return SeparationAssessment(
            matting_clean=False,
            separation_score=0.0,
            hair_bg_delta_e=0.0,
            body_bg_delta_e=0.0,
            bg_around_head_luma=0.0,
            hair_luma=0.0,
            reason="No clear face frames sampled — defaulting to After Effects full-screen motion graphics.",
        )

    # Require majority of real speaker frames to be clean so dark-chair/car shots never cause ragged cutouts
    clean_votes = sum(1 for a in assessments if a.matting_clean)
    med_score = float(np.median([a.separation_score for a in assessments]))
    med_hair_de = float(np.median([a.hair_bg_delta_e for a in assessments]))
    med_body_de = float(np.median([a.body_bg_delta_e for a in assessments]))
    med_bg_luma = float(np.median([a.bg_around_head_luma for a in assessments]))
    med_hair_luma = float(np.median([a.hair_luma for a in assessments]))
    is_clean = bool(
        clean_votes >= (len(assessments) // 2 + 1) and med_score >= 0.62 and med_hair_de >= 26.0 and med_body_de >= 24.0
    )
    matching = [a for a in assessments if a.matting_clean == is_clean]
    rep_reason = (matching[len(matching) // 2] if matching else assessments[0]).reason
    return SeparationAssessment(
        matting_clean=is_clean,
        separation_score=round(med_score, 3),
        hair_bg_delta_e=round(med_hair_de, 1),
        body_bg_delta_e=round(med_body_de, 1),
        bg_around_head_luma=round(med_bg_luma, 1),
        hair_luma=round(med_hair_luma, 1),
        reason=rep_reason,
    )


def assess_window_matting_safety(
    video_path: Any,
    start_sec: float,
    end_sec: float,
    visual_analysis: Any | None = None,
    *,
    require_neural_model: bool = True,
    max_head_shift_norm: float = 0.035,
    max_scale_shift_ratio: float = 0.065,
) -> SeparationAssessment:
    """Per-event window check (used in Creative Director & Render Engine) verifying BOTH:
    1) Real neural matting backend + crisp local hair/body separation in `[start_sec, end_sec]`, AND
    2) Stable head/subject position (no walking/nodding/camera drift that would break cutouts).
    """
    from pathlib import Path

    if require_neural_model:
        try:
            from app.services.visual_analysis import has_neural_matting_backend

            if not has_neural_matting_backend():
                return SeparationAssessment(
                    matting_clean=False,
                    separation_score=0.0,
                    hair_bg_delta_e=0.0,
                    body_bg_delta_e=0.0,
                    bg_around_head_luma=0.0,
                    hair_luma=0.0,
                    reason=(
                        "No neural matting model installed — skipping behind-subject cutout "
                        "to keep edges crisp with After Effects motion graphics."
                    ),
                )
        except Exception:  # noqa: BLE001
            pass

    p = Path(str(video_path))
    if not p.is_file():
        return SeparationAssessment(
            matting_clean=False,
            separation_score=0.0,
            hair_bg_delta_e=0.0,
            body_bg_delta_e=0.0,
            bg_around_head_luma=0.0,
            hair_luma=0.0,
            reason="Source video missing for window matting check.",
        )

    va_frames = list(getattr(visual_analysis, "frames", None) or []) if visual_analysis else []
    win_va = [
        fr for fr in va_frames if (start_sec - 0.25) <= float(getattr(fr, "timestamp_sec", -1.0)) <= (end_sec + 0.25)
    ]

    # Fast motion-energy reject from visual_analysis if speaker/camera is actively moving!
    if win_va:
        max_me = max(float(getattr(fr, "motion_energy", 0.0) or 0.0) for fr in win_va)
        if max_me > 0.24:
            return SeparationAssessment(
                matting_clean=False,
                separation_score=0.0,
                hair_bg_delta_e=0.0,
                body_bg_delta_e=0.0,
                bg_around_head_luma=0.0,
                hair_luma=0.0,
                reason=(
                    f"High subject/camera motion ({max_me:.2f}) during "
                    f"[{start_sec:.1f}s-{end_sec:.1f}s] — avoiding cutout."
                ),
            )

    cap = cv2.VideoCapture(str(p))
    if not cap.isOpened():
        return SeparationAssessment(
            matting_clean=False,
            separation_score=0.0,
            hair_bg_delta_e=0.0,
            body_bg_delta_e=0.0,
            bg_around_head_luma=0.0,
            hair_luma=0.0,
            reason="Could not decode window frames for matting check.",
        )

    assessments: list[SeparationAssessment] = []
    face_boxes: list[list[float]] = []
    span = max(0.25, float(end_sec - start_sec))
    sample_times = [start_sec + span * f for f in (0.15, 0.40, 0.65, 0.88)]
    try:
        from app.services.visual_analysis import detect_faces_and_eyes_yunet

        for t_s in sample_times:
            cap.set(cv2.CAP_PROP_POS_MSEC, max(0.0, t_s * 1000.0))
            ok, fr = cap.read()
            if not ok or fr is None:
                continue
            fh_f, fw_f = fr.shape[:2]
            fbox: list[float] | None = None
            try:
                det = detect_faces_and_eyes_yunet(fr, max_det_dim=320, min_face_px=18)
                if det:
                    bx, by, bw, bh = det[0]["box"]
                    fbox = [bx / float(fw_f), by / float(fh_f), bw / float(fw_f), bh / float(fh_f)]
            except Exception:  # noqa: BLE001
                fbox = None
            if fbox is None and win_va:
                near = min(win_va, key=lambda x: abs(float(getattr(x, "timestamp_sec", 0.0)) - t_s))
                if (
                    getattr(near, "face_box_norm", None)
                    and abs(float(getattr(near, "timestamp_sec", 0.0)) - t_s) <= 0.6
                ):
                    fbox = list(near.face_box_norm)
            if fbox is None:
                return SeparationAssessment(
                    matting_clean=False,
                    separation_score=0.0,
                    hair_bg_delta_e=0.0,
                    body_bg_delta_e=0.0,
                    bg_around_head_luma=0.0,
                    hair_luma=0.0,
                    reason=f"No continuous speaker face across [{start_sec:.1f}s-{end_sec:.1f}s] — avoiding cutout.",
                )
            face_boxes.append(fbox)
            assessments.append(score_frame_subject_separation(fr, face_box_norm=fbox))
    finally:
        cap.release()

    if not assessments:
        return SeparationAssessment(
            matting_clean=False,
            separation_score=0.0,
            hair_bg_delta_e=0.0,
            body_bg_delta_e=0.0,
            bg_around_head_luma=0.0,
            hair_luma=0.0,
            reason="No frames sampled in event window — avoiding cutout.",
        )

    # Head / Subject Movement Stability Gate across the event window!
    if len(face_boxes) >= 2:
        cxs = [b[0] + 0.5 * b[2] for b in face_boxes]
        cys = [b[1] + 0.5 * b[3] for b in face_boxes]
        fws = [b[2] for b in face_boxes]
        dx = max(cxs) - min(cxs)
        dy = max(cys) - min(cys)
        mean_fw = max(0.05, float(np.mean(fws)))
        ds = (max(fws) - min(fws)) / mean_fw
        if dx > max_head_shift_norm or dy > max_head_shift_norm or ds > max_scale_shift_ratio:
            return SeparationAssessment(
                matting_clean=False,
                separation_score=round(float(np.min([a.separation_score for a in assessments])), 3),
                hair_bg_delta_e=round(float(np.min([a.hair_bg_delta_e for a in assessments])), 1),
                body_bg_delta_e=round(float(np.min([a.body_bg_delta_e for a in assessments])), 1),
                bg_around_head_luma=round(float(np.median([a.bg_around_head_luma for a in assessments])), 1),
                hair_luma=round(float(np.median([a.hair_luma for a in assessments])), 1),
                reason=(
                    f"Head/subject moving during [{start_sec:.1f}s-{end_sec:.1f}s] "
                    f"(dx={dx:.3f}, dy={dy:.3f}, scale={ds:.2f}) — avoiding cutout."
                ),
            )

    # Every frame in the window must have clean separation (no dark car interior or shoulder clutter!)
    min_score = float(np.min([a.separation_score for a in assessments]))
    min_hair = float(np.min([a.hair_bg_delta_e for a in assessments]))
    min_body = float(np.min([a.body_bg_delta_e for a in assessments]))
    all_clean = (
        all(a.matting_clean for a in assessments) and min_score >= 0.62 and min_hair >= 26.0 and min_body >= 24.0
    )
    if not all_clean:
        worst = min(assessments, key=lambda a: a.separation_score)
        return SeparationAssessment(
            matting_clean=False,
            separation_score=round(min_score, 3),
            hair_bg_delta_e=round(min_hair, 1),
            body_bg_delta_e=round(min_body, 1),
            bg_around_head_luma=worst.bg_around_head_luma,
            hair_luma=worst.hair_luma,
            reason=f"Unsafe separation in [{start_sec:.1f}s-{end_sec:.1f}s]: {worst.reason}",
        )

    med_score = float(np.median([a.separation_score for a in assessments]))
    return SeparationAssessment(
        matting_clean=True,
        separation_score=round(med_score, 3),
        hair_bg_delta_e=round(min_hair, 1),
        body_bg_delta_e=round(min_body, 1),
        bg_around_head_luma=round(float(np.median([a.bg_around_head_luma for a in assessments])), 1),
        hair_luma=round(float(np.median([a.hair_luma for a in assessments])), 1),
        reason=f"Verified clean & stable window [{start_sec:.1f}s-{end_sec:.1f}s] (score={med_score:.2f}).",
    )
