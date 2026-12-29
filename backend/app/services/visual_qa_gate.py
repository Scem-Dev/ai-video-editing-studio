"""Pre-Render 2-Layer AI Visual QA & Auto-Repair Gate ("Snap -> Inspect -> Fix -> Render").

Runs RIGHT BETWEEN Stage 4B (Creative Director) and Stage 5 (Full Video Render) in ~4-10 seconds:
1. Fast Keyframe Snapshot Pass: Renders 1 peak-motion frame per visual edit event (with real subtitles!)
   into a numbered contact sheet (`pre_render_qa_before.jpg`) without encoding a single full video.
2. Layer 1 — Deterministic Code Guard (₹0, <1s): Computes YuNet face/mouth overlap, subtitle-band
   collision, frame-edge clipping, foreground-vs-background contrast, face brightness washout,
   placeholder text (`@creator`, `SUMMARY BELOW`), and simultaneous text-on-text collisions.
3. Layer 2 — Gemini Multimodal Visual Critic (1 cheap inline image call, non-lite model): Inspects
   every numbered tile on the contact sheet and returns structured per-edit feedback + exact patches.
4. Auto-Patch & Re-Verify Loop (max 2 rounds): Safely patches `composition.events` (validating every
   mutation against Effects Registry), re-snaps patched edits into `pre_render_qa_after.jpg`, and
   returns the repaired `CompositionDocument` + `PreRenderVisualQAReport` for UI display.
"""

from __future__ import annotations

import copy
import math
import re
from collections.abc import Callable
from pathlib import Path
from typing import Any, Literal

import cv2
import numpy as np
from PIL import Image, ImageDraw
from pydantic import BaseModel, Field

from app.ai import AIProvider, get_ai_provider
from app.config import get_settings
from app.core.adaptive_style_engine import compute_face_safe_layout, resolve_adaptive_style
from app.core.cost_tracker import api_cost_context
from app.core.ffmpeg_utils import probe_media
from app.core.render_primitives import (
    EffectRenderContext,
    alpha_composite_bgr_over_rgba,
    load_font,
)
from app.schemas.composition import CompositionDocument, CompositionEvent
from app.schemas.transcript import TranscriptDocument
from app.schemas.visual_analysis import VisualAnalysisDocument
from app.services.effect_registry import EffectRegistry
from app.services.visual_analysis import detect_faces_and_eyes_yunet

ProgressFn = Callable[[float, str], None]

_PLACEHOLDER_PATTERNS = (
    re.compile(r"@creator\b", re.IGNORECASE),
    re.compile(r"\bsummary\s+below\b", re.IGNORECASE),
    re.compile(r"@yourhandle\b", re.IGNORECASE),
    re.compile(r"\blorem\s+ipsum\b", re.IGNORECASE),
    re.compile(r"\byour\s+brand\s+here\b", re.IGNORECASE),
    re.compile(r"\bsocial\s+media\s+(?:team|marketing)\b", re.IGNORECASE),
)

_HERO_BEHIND_HEAD_SKILLS = {
    "gy_slit_red_title",
    "gy_bw_plate_flicker",
    "gy_sweep_bw_bands",
    "gy_clone_rise_split",
    "vl_gold_place_title",
    "lb_behind_head_word_tiles",
    "lb_receipt_printer",
    "lb_chrome_stopwatch",
    "ag_curved_halo_text",
    "ag_behind_head_badges",
    "ag_behind_head_google",
    "ag_bg_swap_price_counters",
    "am_behind_head_glass",
    "am_glass_turntable_poster",
    "am_violet_stage",
    "am_exploded_glass_stack",
    "ec_behind_head_disc",
    "ec_idea_bulb",
    "ec_red_eclipse",
    "ec_poster_light",
    "ec_poster_dark",
    "ec_3d_polyhedron",
}

_ZOOM_EFFECT_IDS = {"digital_zoom", "smooth_punch_in_zoom", "kinetic_zoom_punch"}

# Self-contained opaque cards/pills already carry their own solid panel & border;
# flagging them for low_contrast or wrapping them in _qa_force_dark_scrim adds an ugly double box.
_OPAQUE_SELF_CONTAINED_CARDS = {
    "product_launch_cta",
    "ge_swiss_grid",
    "ge_clean_os",
    "ge_step_deck",
    "ge_result_card",
    "ge_caption_news",
    "ae_kinetic_title_slate",
    "ae_split_stat_board",
    "ae_step_timeline_card",
    "ae_editorial_quote_card",
    "ae_signal_flow_diagram",
    "ag_branded_outro_card",
    "lb_glass_edge_card",
    "lb_selection_drag_box",
    "lb_receipt_printer",
    "am_cursor_click_ripple",
    "am_exploded_glass_stack",
}

# Intentional light/editorial full-frame or split slates that intentionally brighten the canvas
# (never false-positive these as accidental `face_washout` haze — rescues 30+ Lightbox/Amethyst skills!).
_INTENTIONAL_EDITORIAL_SLATES = {
    "lb_selection_drag_box",
    "lb_chrome_stopwatch",
    "lb_receipt_printer",
    "lb_circle_wipe_split",
    "lb_cutout_video_word",
    "am_cursor_click_ripple",
    "am_exploded_glass_stack",
    "am_antigravity_float_strike",
    "am_glass_turntable_poster",
    "am_violet_stage",
    "am_hero_silhouette_row",
    "ge_hologram_hud",
    "ge_whiteboard",
    "ge_tactile_paper",
    "ge_kinetic_doc",
    "ge_halftone_dossier",
    "vl_tile_cascade_pip",
    "vl_typed_opener",
}


def deduplicate_overlapping_visual_events(events: list[CompositionEvent]) -> list[CompositionEvent]:
    """Ensure no two behind-head/hero graphic FX overlap in time and no front top pill stacks on a behind-head hero."""
    kept: list[CompositionEvent] = []
    # Track occupied time windows of behind-head/hero graphics (sorted earliest first)
    hero_windows: list[tuple[float, float, str]] = []
    ordered = sorted(
        events, key=lambda e: (0 if e.effect_id in _HERO_BEHIND_HEAD_SKILLS else 1, e.start_sec, e.event_id)
    )

    for ev in ordered:
        is_hero = ev.effect_id in _HERO_BEHIND_HEAD_SKILLS or ev.track == "behind_subject"
        if is_hero:
            # Never allow two behind-head / hero graphic events to overlap on the same timestamp!
            overlaps_hero = any(
                min(ev.end_sec, h_end) - max(ev.start_sec, h_start) > 0.15 for h_start, h_end, _ in hero_windows
            )
            if overlaps_hero:
                continue
            hero_windows.append((ev.start_sec, ev.end_sec, ev.event_id))
            kept.append(ev)
            continue

        # Never stack a front top pill / motion graphic right on top of an active behind-head hero graphic
        # (exempt captions, audio_fx, b_roll, and the final social follow CTA)
        if ev.track in ("motion_graphics", "3d_objects") and ev.event_id != "evt_social_follow_cta":
            overlaps_hero = any(
                min(ev.end_sec, h_end) - max(ev.start_sec, h_start) > 0.15 for h_start, h_end, _ in hero_windows
            )
            if overlaps_hero:
                continue
        kept.append(ev)

    return sorted(kept, key=lambda e: (e.start_sec, e.event_id))


_PRIMARY_TEXT_KEYS = (
    "word",
    "headline",
    "text",
    "title",
    "place_name",
    "left_label",
    "arc_text",
    "big_line",
    "display_word",
    "caption",
    "query",
    "label",
    "hero_word",
)

_SUBTEXT_KEYS = (
    "subtext",
    "subtitle",
    "kicker",
    "small_line",
    "chest_word",
    "right_label",
    "sub_label",
    "sub_word",
)

_VALID_ANCHORS = {
    "center",
    "top_left",
    "top_right",
    "bottom_left",
    "bottom_right",
    "left_third",
    "right_third",
    "lower_third",
    "top_band",
    "behind_subject",
    "track_subject",
    "full_frame",
}


class TileMetricReport(BaseModel):
    tile_index: int
    event_id: str
    effect_id: str
    track: str
    timestamp_sec: float
    face_overlap_ratio: float = 0.0
    subtitle_collision_ratio: float = 0.0
    face_subtitle_overlap_ratio: float = 0.0
    edge_clip_ratio: float = 0.0
    face_washout_delta: float = 0.0
    contrast_delta: float = 100.0
    placeholder_found: str | None = None
    simultaneous_overlap_ids: list[str] = Field(default_factory=list)
    code_flags: list[str] = Field(default_factory=list)
    overlay_bbox: list[int] | None = None


class TilePatchSpec(BaseModel):
    y_norm: float | None = Field(default=None, ge=0.05, le=0.88)
    x_norm: float | None = Field(default=None, ge=0.10, le=0.90)
    anchor: str | None = None
    text_override: str | None = Field(default=None, max_length=48)
    subtext_override: str | None = Field(default=None, max_length=60)
    accent_hex: str | None = None
    place_behind_speaker: bool | None = None
    force_dark_scrim: bool | None = None
    y_nudge_norm: float | None = Field(default=None, ge=-0.45, le=0.45)
    swap_effect_id: str | None = Field(default=None, max_length=64)
    drop_event: bool = False


class VisualQATileVerdict(BaseModel):
    tile_index: int
    event_id: str
    status: Literal["pass", "fix", "drop"] = "pass"
    score: float = Field(default=8.5, ge=0.0, le=10.0)
    issues: list[str] = Field(default_factory=list)
    feedback: str = "Looks clean and well-placed."
    patch: TilePatchSpec | None = None


class VisualQACriticResponse(BaseModel):
    overall_score: float = Field(default=8.5, ge=0.0, le=10.0)
    summary: str = "Pre-render visual QA inspection completed."
    verdicts: list[VisualQATileVerdict] = Field(default_factory=list)


class PreRenderVisualQAReport(BaseModel):
    project_id: str
    composition_version: int
    rounds_run: int = 1
    ai_critic_used: bool = False
    qa_error: str | None = None
    total_edits_checked: int = 0
    passed_count: int = 0
    fixed_count: int = 0
    dropped_count: int = 0
    overall_score: float = 8.5
    summary: str = ""
    before_sheet_path: str | None = None
    after_sheet_path: str | None = None
    before_sheet_url: str | None = None
    after_sheet_url: str | None = None
    tile_reports: list[dict[str, Any]] = Field(default_factory=list)


def _scan_placeholder_strings(params: dict[str, Any]) -> str | None:
    for val in params.values():
        if isinstance(val, str) and val.strip():
            for pat in _PLACEHOLDER_PATTERNS:
                m = pat.search(val)
                if m:
                    return m.group(0)
    return None


def _select_events_to_inspect(composition: CompositionDocument, max_tiles: int = 20) -> list[CompositionEvent]:
    """Select visual graphic/FX events AND AI-generated B-roll cutaways worth inspecting before render."""
    candidates: list[CompositionEvent] = []
    for ev in sorted(composition.events, key=lambda e: (e.start_sec, e.event_id)):
        if ev.track in ("captions", "audio_fx"):
            continue
        if ev.track == "b_roll":
            # Inspect split-screen/card B-roll layouts AND all AI-generated images/videos for distortion/brand drift!
            layout = str(ev.parameters.get("layout") or "").lower()
            bsrc = str(ev.parameters.get("broll_source") or "").lower()
            is_ai_broll = bsrc in ("ai_generated", "ai_veo_video")
            if layout not in ("top_card", "pip_card", "split_screen") and not is_ai_broll:
                continue
        if ev.effect_id in ("zoom_punch", "camera_shake", "vignette_pulse", "subtle_color_grade"):
            continue
        if (ev.end_sec - ev.start_sec) < 0.12:
            continue
        candidates.append(ev)

    if len(candidates) <= max_tiles:
        return candidates
    # Evenly sample across the timeline while preserving the first and last events
    idxs = np.linspace(0, len(candidates) - 1, max_tiles).round().astype(int)
    seen: set[int] = set()
    picked: list[CompositionEvent] = []
    for i in idxs:
        ii = int(i)
        if ii not in seen:
            seen.add(ii)
            picked.append(candidates[ii])
    return picked


def _seek_frame_bgr(cap: cv2.VideoCapture, t_sec: float, fps: float, width: int, height: int) -> np.ndarray | None:
    target_idx = max(0, int(round(t_sec * max(1.0, fps))))
    cap.set(cv2.CAP_PROP_POS_FRAMES, target_idx)
    ok, frame = cap.read()
    if not ok or frame is None:
        cap.set(cv2.CAP_PROP_POS_MSEC, max(0.0, t_sec * 1000.0))
        ok, frame = cap.read()
    if not ok or frame is None:
        return None
    if frame.shape[1] != width or frame.shape[0] != height:
        frame = cv2.resize(frame, (width, height), interpolation=cv2.INTER_AREA)
    return frame


def apply_qa_overlay_transforms(
    ev_layer: Image.Image,
    params: dict[str, Any],
    width: int,
    height: int,
) -> Image.Image:
    """Apply deterministic QA rescue transforms (`_qa_fit_top_box`, `_qa_y_nudge_norm`, `_qa_force_dark_scrim`).

    Shared identically by both `visual_qa_gate.py` and `render_engine.py` so oversized cards/charts/mockups
    shrink cleanly into open upper headspace instead of overlapping the speaker face or getting swapped away!
    """
    if bool(params.get("_qa_fit_top_box")):
        bbox = ev_layer.getbbox()
        if bbox:
            bw = max(1, bbox[2] - bbox[0])
            bh = max(1, bbox[3] - bbox[1])
            max_y_norm = float(params.get("_qa_max_y_norm") or (0.37 if height > width else 0.42))
            max_y_norm = max(0.20, min(0.48, max_y_norm))
            pad_top = max(12, int(height * 0.045))
            pad_side = max(14, int(width * 0.055))
            avail_w = max(64, width - pad_side * 2)
            avail_h = max(48, int(height * max_y_norm) - pad_top)
            scale = min(1.0, avail_w / float(bw), avail_h / float(bh))
            crop = ev_layer.crop(bbox)
            if scale < 0.995:
                nw = max(16, int(round(bw * scale)))
                nh = max(16, int(round(bh * scale)))
                crop = crop.resize((nw, nh), Image.Resampling.LANCZOS)
            else:
                nw, nh = bw, bh
            dx = max(pad_side, (width - nw) // 2)
            dy = max(pad_top, pad_top + max(0, (avail_h - nh) // 2))
            fitted = Image.new("RGBA", (width, height), (0, 0, 0, 0))
            fitted.alpha_composite(crop, dest=(dx, dy))
            ev_layer = fitted
    else:
        y_nudge_norm = float(params.get("_qa_y_nudge_norm") or 0.0)
        if abs(y_nudge_norm) > 0.005:
            dy_px = int(round(y_nudge_norm * height))
            shifted = Image.new("RGBA", (width, height), (0, 0, 0, 0))
            if 0 <= dy_px < height:
                shifted.alpha_composite(ev_layer, dest=(0, dy_px), source=(0, 0))
            elif dy_px < 0 and (-dy_px) < height:
                shifted.alpha_composite(ev_layer, dest=(0, 0), source=(0, -dy_px))
            ev_layer = shifted

    if bool(params.get("_qa_force_dark_scrim")):
        bbox = ev_layer.getbbox()
        if bbox:
            pad = max(10, int(min(width, height) * 0.016))
            sx0 = max(4, bbox[0] - pad)
            sy0 = max(4, bbox[1] - pad)
            sx1 = min(width - 4, bbox[2] + pad)
            sy1 = min(height - 4, bbox[3] + pad)
            scrim = Image.new("RGBA", (width, height), (0, 0, 0, 0))
            ImageDraw.Draw(scrim, "RGBA").rounded_rectangle(
                (sx0, sy0, sx1, sy1),
                radius=max(10, pad),
                fill=(12, 16, 28, 198),
                outline=(255, 255, 255, 55),
                width=1,
            )
            scrim.alpha_composite(ev_layer)
            ev_layer = scrim
    return ev_layer


def _render_single_overlay_layer(
    ev: CompositionEvent,
    mod: Any,
    prog: float,
    frame_idx: int,
    context: EffectRenderContext,
    width: int,
    height: int,
) -> Image.Image:
    """Render one overlay event onto an isolated RGBA canvas (mirroring render_engine QA guards)."""
    ev_layer = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    if mod is not None and hasattr(mod, "draw_overlay_rgba"):
        mod.draw_overlay_rgba(ev_layer, prog, frame_idx, ev, context)
    return apply_qa_overlay_transforms(ev_layer, ev.parameters or {}, width, height)


def _bbox_iou(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> float:
    ix0, iy0 = max(a[0], b[0]), max(a[1], b[1])
    ix1, iy1 = min(a[2], b[2]), min(a[3], b[3])
    if ix1 <= ix0 or iy1 <= iy0:
        return 0.0
    inter = float((ix1 - ix0) * (iy1 - iy0))
    area_a = float(max(1, (a[2] - a[0]) * (a[3] - a[1])))
    area_b = float(max(1, (b[2] - b[0]) * (b[3] - b[1])))
    return inter / max(1.0, min(area_a, area_b))


def _load_broll_peak_frame_bgr(ev: CompositionEvent, width: int, height: int) -> np.ndarray | None:
    """Load the midpoint frame of an AI-generated B-roll clip/image (cover-cropped to `width x height`) for QA."""
    raw_p = str((ev.parameters or {}).get("resolved_path") or (ev.parameters or {}).get("media_path") or "").strip()
    if not raw_p:
        return None
    fp = Path(raw_p)
    if not fp.is_file():
        return None
    bgr: np.ndarray | None = None
    if fp.suffix.lower() in (".png", ".jpg", ".jpeg", ".webp"):
        bgr = cv2.imread(str(fp))
    else:
        bcap = cv2.VideoCapture(str(fp))
        if bcap.isOpened():
            try:
                total_f = int(bcap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
                mid_f = max(0, total_f // 2) if total_f > 2 else 0
                bcap.set(cv2.CAP_PROP_POS_FRAMES, mid_f)
                ok, fr = bcap.read()
                if ok and fr is not None:
                    bgr = fr
            finally:
                bcap.release()
    if bgr is None or bgr.size == 0:
        return None
    bh, bw = bgr.shape[:2]
    scale = max(width / float(max(1, bw)), height / float(max(1, bh)))
    nw, nh = max(width, int(round(bw * scale))), max(height, int(round(bh * scale)))
    resized = cv2.resize(bgr, (nw, nh), interpolation=cv2.INTER_AREA)
    x0 = max(0, (nw - width) // 2)
    y0 = max(0, (nh - height) // 2)
    return resized[y0 : y0 + height, x0 : x0 + width].copy()


def _render_snapshot_and_metrics(
    *,
    tile_index: int,
    target_ev: CompositionEvent,
    raw_bgr: np.ndarray,
    t_peak: float,
    frame_idx: int,
    composition: CompositionDocument,
    registry: EffectRegistry,
    context: EffectRenderContext,
    visual_analysis: VisualAnalysisDocument | None,
    subtitles_enabled: bool,
) -> tuple[np.ndarray, TileMetricReport]:
    """Render all active effects at `t_peak` + compute Layer 1 deterministic pixel QA metrics."""
    h, w = raw_bgr.shape[:2]
    frame = raw_bgr.copy()
    if target_ev.track == "b_roll":
        broll_bgr = _load_broll_peak_frame_bgr(target_ev, w, h)
        if broll_bgr is not None:
            frame = broll_bgr
    context.current_frame_bgr = frame

    # Resolve YuNet face box directly on raw frame (fallback to visual_analysis)
    fbox_norm: list[float] | None = None
    try:
        faces = detect_faces_and_eyes_yunet(raw_bgr)
        if faces:
            fx, fy, fw, fh = faces[0]["box"]
            fbox_norm = [fx / float(w), fy / float(h), fw / float(w), fh / float(h)]
    except Exception:  # noqa: BLE001
        fbox_norm = None
    if fbox_norm is None and visual_analysis and visual_analysis.frames:
        tel = min(visual_analysis.frames, key=lambda fr: abs(fr.timestamp_sec - t_peak))
        if tel.face_box_norm:
            fbox_norm = list(tel.face_box_norm)

    # Partition all events active at t_peak (exact mirror of render_engine.py)
    active_frame_evs: list[tuple[CompositionEvent, Any]] = []
    active_behind_evs: list[tuple[CompositionEvent, Any]] = []
    active_front_noncap: list[tuple[CompositionEvent, Any]] = []
    active_captions: list[tuple[CompositionEvent, Any]] = []

    for ev in composition.events:
        if not (ev.start_sec <= t_peak <= ev.end_sec):
            continue
        if ev.track == "audio_fx":
            continue
        if ev.track == "captions" and not subtitles_enabled:
            continue
        reg = registry.get(ev.effect_id)
        if not reg:
            continue
        mod = registry.load_python_renderer(ev.effect_id)
        if mod is None:
            continue
        if hasattr(mod, "apply_frame"):
            active_frame_evs.append((ev, mod))
        elif hasattr(mod, "draw_overlay_rgba"):
            if ev.track == "captions":
                active_captions.append((ev, mod))
            elif (
                ev.track == "behind_subject"
                or ev.position.anchor == "behind_subject"
                or bool(ev.parameters.get("place_behind_speaker"))
            ):
                active_behind_evs.append((ev, mod))
            else:
                active_front_noncap.append((ev, mod))

    # 1. Apply active video_fx
    zoom_count_active = 0
    for ev, mod in active_frame_evs:
        if ev.effect_id in _ZOOM_EFFECT_IDS:
            zoom_count_active += 1
        prog = (t_peak - ev.start_sec) / max(1e-4, ev.end_sec - ev.start_sec)
        try:
            is_pip_broll = (
                ev.effect_id == "b_roll_overlay"
                and str(ev.parameters.get("layout", "fullscreen")).strip().lower() == "top_card"
            )
            wants_split_50 = (not is_pip_broll) and (
                bool(ev.parameters.get("split_50_50"))
                or str(ev.parameters.get("layout", "")).strip().lower() == "split_50_50"
            )
            pre_ev = frame.copy() if wants_split_50 else None
            out = mod.apply_frame(frame, prog, frame_idx, ev, context)
            if out is not None and out.shape == frame.shape:
                if wants_split_50 and pre_ev is not None:
                    diff_px = np.abs(out.astype(np.int16) - pre_ev.astype(np.int16)).max(axis=2)
                    if float(np.mean(diff_px > 10)) >= 0.72:
                        from app.core.split_screen_compositor import compose_focal_split_50_50

                        out = compose_focal_split_50_50(
                            pre_ev,
                            out,
                            progress=prog,
                            t_sec=t_peak,
                            visual_analysis=visual_analysis,
                            is_broll=(ev.track == "b_roll"),
                            accent_hex=str(
                                (composition.adaptive_style or {}).get("accent_hex")
                                or ev.parameters.get("accent_hex")
                                or "#f59e0b"
                            ),
                        )
                frame = out
                context.current_frame_bgr = frame
        except Exception:  # noqa: BLE001
            continue

    # Measure POST-EFFECT YuNet face box (catches zooms that shift/enlarge the speaker's face into subtitles!)
    post_fbox_norm: list[float] | None = fbox_norm
    if active_frame_evs:
        try:
            post_faces = detect_faces_and_eyes_yunet(frame)
            if post_faces:
                pfx, pfy, pfw, pfh = post_faces[0]["box"]
                post_fbox_norm = [pfx / float(w), pfy / float(h), pfw / float(w), pfh / float(h)]
        except Exception:  # noqa: BLE001
            post_fbox_norm = fbox_norm

    # 2. Apply active behind-subject overlays
    if active_behind_evs:
        src_speaker = frame.copy()
        back_canvas = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        for ev, mod in active_behind_evs:
            prog = (t_peak - ev.start_sec) / max(1e-4, ev.end_sec - ev.start_sec)
            try:
                mod.draw_overlay_rgba(back_canvas, prog, frame_idx, ev, context)
            except Exception:  # noqa: BLE001
                continue
        bg_with_art = alpha_composite_bgr_over_rgba(frame, back_canvas)
        fg_m = context.get_foreground_mask(src_speaker, face_box_norm=fbox_norm, frame_idx=frame_idx)
        a3 = (fg_m.astype(np.float32) / 255.0)[:, :, None]
        frame = np.clip(
            src_speaker.astype(np.float32) * a3 + bg_with_art.astype(np.float32) * (1.0 - a3), 0, 255
        ).astype(np.uint8)
        context.current_frame_bgr = frame

    # 3. Render front non-caption overlays individually so we can measure per-event collisions accurately!
    pre_front_bgr = frame.copy()
    non_cap_canvas = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    target_layer_arr: np.ndarray | None = None
    target_bbox: tuple[int, int, int, int] | None = None
    other_bboxes: list[tuple[str, tuple[int, int, int, int]]] = []

    for ev, mod in active_front_noncap:
        prog = (t_peak - ev.start_sec) / max(1e-4, ev.end_sec - ev.start_sec)
        try:
            layer = _render_single_overlay_layer(ev, mod, prog, frame_idx, context, w, h)
            non_cap_canvas.alpha_composite(layer)
            bb = layer.getbbox()
            if ev.event_id == target_ev.event_id:
                target_layer_arr = np.asarray(layer)
                target_bbox = bb
            elif bb is not None:
                other_bboxes.append((ev.event_id, bb))
        except Exception:  # noqa: BLE001
            continue

    # Bright-wall readability guard (identical to render_engine.py)
    nc_arr = np.asarray(non_cap_canvas)
    if int(nc_arr[:, :, 3].max()) > 20:
        bg_luma_est = float(np.median(cv2.cvtColor(frame[: max(1, h // 2), :], cv2.COLOR_BGR2GRAY)))
        bright_px = (
            (nc_arr[:, :, 3] > 140) & (nc_arr[:, :, 0] > 210) & (nc_arr[:, :, 1] > 210) & (nc_arr[:, :, 2] > 210)
        )
        if bg_luma_est >= 150.0 and int(np.count_nonzero(bright_px)) > 40:
            sh_mask = cv2.dilate((bright_px.astype(np.uint8) * 255), np.ones((5, 5), np.uint8), iterations=1)
            sh_mask = cv2.GaussianBlur(sh_mask, (7, 7), 1.8)
            sh_rgba = np.zeros_like(nc_arr)
            sh_rgba[:, :, 0] = 10
            sh_rgba[:, :, 1] = 14
            sh_rgba[:, :, 2] = 24
            sh_rgba[:, :, 3] = np.clip(sh_mask.astype(np.float32) * 0.78, 0, 220).astype(np.uint8)
            frame = alpha_composite_bgr_over_rgba(frame, Image.fromarray(sh_rgba, mode="RGBA"))
        frame = alpha_composite_bgr_over_rgba(frame, non_cap_canvas)

    # 4. Render active captions on top so both Layer 1 and Gemini see true subtitle layout
    cap_canvas = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    for ev, mod in active_captions:
        prog = (t_peak - ev.start_sec) / max(1e-4, ev.end_sec - ev.start_sec)
        try:
            mod.draw_overlay_rgba(cap_canvas, prog, frame_idx, ev, context)
        except Exception:  # noqa: BLE001
            continue
    cap_bbox = cap_canvas.getbbox()
    if cap_bbox is not None:
        frame = alpha_composite_bgr_over_rgba(frame, cap_canvas)

    # --- Layer 1 Deterministic Pixel Checks ---
    flags: list[str] = []
    face_overlap = 0.0
    sub_collision = 0.0
    face_sub_overlap = 0.0
    edge_clip = 0.0
    contrast_delta = 120.0
    face_washout_delta = 0.0
    sim_overlaps: list[str] = []
    active_fbox_norm = post_fbox_norm or fbox_norm

    placeholder_hit = _scan_placeholder_strings(target_ev.parameters or {})
    if placeholder_hit:
        flags.append("placeholder_text")

    # Check if a camera zoom stacked on another zoom OR pushed the speaker's face/chin into the subtitle band!
    if target_ev.effect_id in _ZOOM_EFFECT_IDS:
        if zoom_count_active > 1:
            flags.append("zoom_face_subtitle_overlap")
        elif subtitles_enabled and active_fbox_norm is not None:
            if cap_bbox is not None:
                sx0, sy0, sx1, sy1 = cap_bbox
            else:
                sy0 = int(h * (0.68 if h > w else 0.78))
                sy1 = int(h * 0.90)
                sx0, sx1 = int(w * 0.08), int(w * 0.92)
            sy0_buf = max(0, sy0 - 14)
            pfx0 = max(0, int(active_fbox_norm[0] * w))
            pfy0 = max(0, int(active_fbox_norm[1] * h))
            pfx1 = min(w, int((active_fbox_norm[0] + active_fbox_norm[2]) * w))
            # Include 6% chin margin below YuNet's lower lip/jaw box
            pfy1 = min(h, int((active_fbox_norm[1] + active_fbox_norm[3] * 1.06) * h))
            ix0, iy0 = max(pfx0, sx0), max(pfy0, sy0_buf)
            ix1, iy1 = min(pfx1, sx1), min(pfy1, sy1)
            face_area_px = max(1, (pfx1 - pfx0) * (pfy1 - pfy0))
            if ix1 > ix0 and iy1 > iy0:
                face_sub_overlap = round(((ix1 - ix0) * (iy1 - iy0)) / float(face_area_px), 3)
            post_chin_norm = float(active_fbox_norm[1] + active_fbox_norm[3])
            raw_chin_norm = float(fbox_norm[1] + fbox_norm[3]) if fbox_norm is not None else post_chin_norm
            chin_pushed_down = post_chin_norm > raw_chin_norm + 0.015 and post_chin_norm >= (0.63 if h > w else 0.73)
            if face_sub_overlap >= 0.02 or pfy1 >= sy0_buf or chin_pushed_down:
                flags.append("zoom_face_subtitle_overlap")

    # Check simultaneous overlapping non-caption front events
    if target_bbox is not None:
        for other_id, obb in other_bboxes:
            if _bbox_iou(target_bbox, obb) >= 0.20:
                sim_overlaps.append(other_id)
        if sim_overlaps:
            flags.append("simultaneous_text_overlap")

    # Check simultaneous overlapping behind-head / hero graphic events (prevents double-printed halo/title collisions!)
    active_heroes = [
        ev
        for ev, _ in (active_frame_evs + active_behind_evs)
        if ev.effect_id in _HERO_BEHIND_HEAD_SKILLS or ev.track == "behind_subject"
    ]
    if target_ev.effect_id in _HERO_BEHIND_HEAD_SKILLS or target_ev.track == "behind_subject":
        earlier_heroes = [
            h_ev.event_id
            for h_ev in active_heroes
            if h_ev.event_id != target_ev.event_id
            and (h_ev.start_sec, h_ev.event_id) < (target_ev.start_sec, target_ev.event_id)
        ]
        if earlier_heroes:
            sim_overlaps.extend(earlier_heroes)
            flags.append("simultaneous_behind_overlap")
    elif (
        target_ev.track in ("motion_graphics", "3d_objects")
        and target_ev.event_id != "evt_social_follow_cta"
        and active_heroes
    ):
        sim_overlaps.extend([h_ev.event_id for h_ev in active_heroes])
        flags.append("overlaps_behind_head_hero")

    # Face washout delta (catches bright white haze washing out the speaker's face!)
    if fbox_norm is not None:
        fx0 = max(0, int(fbox_norm[0] * w))
        fy0 = max(0, int(fbox_norm[1] * h))
        fx1 = min(w, int((fbox_norm[0] + fbox_norm[2]) * w))
        fy1 = min(h, int((fbox_norm[1] + fbox_norm[3]) * h))
        if fx1 > fx0 + 8 and fy1 > fy0 + 8:
            raw_face_luma = float(np.mean(cv2.cvtColor(raw_bgr[fy0:fy1, fx0:fx1], cv2.COLOR_BGR2GRAY)))
            ren_face_luma = float(np.mean(cv2.cvtColor(frame[fy0:fy1, fx0:fx1], cv2.COLOR_BGR2GRAY)))
            face_washout_delta = round(ren_face_luma - raw_face_luma, 1)
            # Only flag face washout when speaker stays visible (never drop full-screen editorial slates!)
            is_poster = (
                target_ev.effect_id.startswith("ae_")
                or target_ev.effect_id in _OPAQUE_SELF_CONTAINED_CARDS
                or target_ev.effect_id in _INTENTIONAL_EDITORIAL_SLATES
                or target_ev.position.anchor == "full_frame"
                or bool((target_ev.parameters or {}).get("split_50_50"))
                or any(
                    k in target_ev.effect_id
                    for k in (
                        "poster",
                        "stage",
                        "outro",
                        "cutout",
                        "polyhedron",
                        "tv_eye",
                        "wheel_fan",
                        "wipe",
                        "flash",
                    )
                )
            )
            if face_washout_delta >= 38.0 and not is_poster and target_ev.track != "b_roll":
                flags.append("face_washout")

    # Front overlay alpha checks (face overlap, subtitle collision, edge clipping, local contrast)
    if target_layer_arr is not None:
        alpha = target_layer_arr[:, :, 3]
        opaque = alpha > 100
        total_opaque = int(np.count_nonzero(opaque))
        if total_opaque > 25:
            # 1) Face/mouth overlap (using post-effect face box)
            if active_fbox_norm is not None:
                fx0 = max(0, int(active_fbox_norm[0] * w))
                fy0 = max(0, int(active_fbox_norm[1] * h))
                fx1 = min(w, int((active_fbox_norm[0] + active_fbox_norm[2]) * w))
                fy1 = min(h, int((active_fbox_norm[1] + active_fbox_norm[3]) * h))
                face_area = max(1, (fx1 - fx0) * (fy1 - fy0))
                if fx1 > fx0 and fy1 > fy0:
                    face_hits = int(np.count_nonzero(opaque[fy0:fy1, fx0:fx1]))
                    face_overlap = round(face_hits / float(face_area), 3)
                    if face_overlap >= 0.14:
                        flags.append("face_overlap")

            # 2) Subtitle zone collision
            if subtitles_enabled:
                if cap_bbox is not None:
                    sx0, sy0, sx1, sy1 = cap_bbox
                else:
                    sy0 = int(h * (0.70 if h > w else 0.78))
                    sy1 = int(h * 0.90)
                    sx0, sx1 = int(w * 0.08), int(w * 0.92)
                sub_hits = int(np.count_nonzero(opaque[sy0:sy1, sx0:sx1]))
                sub_collision = round(sub_hits / float(max(1, total_opaque)), 3)
                if sub_collision >= 0.15:
                    flags.append("subtitle_collision")

            # 3) Edge clipping (excluding intentional full-width bars >= 92% width)
            if target_bbox is not None and (target_bbox[2] - target_bbox[0]) < int(w * 0.92):
                edge_hits = int(np.count_nonzero(opaque[:, :3])) + int(np.count_nonzero(opaque[:, -3:]))
                edge_clip = round(edge_hits / float(max(1, total_opaque)), 3)
                if edge_clip >= 0.04:
                    flags.append("edge_clipped")

            # 4) Foreground-vs-background local contrast check (skip self-contained opaque cards)
            fg_rgb = target_layer_arr[:, :, :3][opaque].astype(np.float32)
            fg_luma = float(np.median(0.299 * fg_rgb[:, 0] + 0.587 * fg_rgb[:, 1] + 0.114 * fg_rgb[:, 2]))
            bg_gray = cv2.cvtColor(pre_front_bgr, cv2.COLOR_BGR2GRAY)
            bg_luma = float(np.median(bg_gray[opaque]))
            contrast_delta = round(abs(fg_luma - bg_luma), 1)
            if (
                contrast_delta < 34.0
                and target_ev.effect_id not in _OPAQUE_SELF_CONTAINED_CARDS
                and not bool(target_ev.parameters.get("_qa_force_dark_scrim"))
            ):
                flags.append("low_contrast")

    metrics = TileMetricReport(
        tile_index=tile_index,
        event_id=target_ev.event_id,
        effect_id=target_ev.effect_id,
        track=target_ev.track,
        timestamp_sec=round(t_peak, 2),
        face_overlap_ratio=face_overlap,
        subtitle_collision_ratio=sub_collision,
        face_subtitle_overlap_ratio=face_sub_overlap,
        edge_clip_ratio=edge_clip,
        face_washout_delta=face_washout_delta,
        contrast_delta=contrast_delta,
        placeholder_found=placeholder_hit,
        simultaneous_overlap_ids=sim_overlaps,
        code_flags=flags,
        overlay_bbox=list(target_bbox) if target_bbox else None,
    )
    return frame, metrics


def _build_qa_contact_sheet(
    tiles: list[tuple[np.ndarray, TileMetricReport]],
    output_path: Path,
    *,
    is_portrait: bool,
) -> Path:
    """Stitch numbered snapshot tiles into one crisp JPEG contact sheet for Gemini Vision + UI display."""
    if not tiles:
        return output_path
    cols = 4 if is_portrait else 3
    tile_w = 270 if is_portrait else 420
    tile_h = 480 if is_portrait else 236
    header_h = 34
    cell_h = tile_h + header_h
    rows = max(1, math.ceil(len(tiles) / float(cols)))
    gap = 6
    sheet_w = cols * tile_w + (cols + 1) * gap
    sheet_h = rows * cell_h + (rows + 1) * gap

    sheet = Image.new("RGB", (sheet_w, sheet_h), (14, 17, 24))
    draw = ImageDraw.Draw(sheet)
    f_hdr = load_font(14, bold=True)
    f_sub = load_font(11, bold=False)

    for idx, (bgr, met) in enumerate(tiles):
        r = idx // cols
        c = idx % cols
        x0 = gap + c * (tile_w + gap)
        y0 = gap + r * (cell_h + gap)

        has_flag = bool(met.code_flags)
        hdr_col = (140, 32, 38) if has_flag else (22, 34, 52)
        draw.rectangle((x0, y0, x0 + tile_w, y0 + header_h), fill=hdr_col)
        title_txt = f"#{met.tile_index:02d} {met.timestamp_sec:.1f}s {met.effect_id[:20]}"
        draw.text((x0 + 6, y0 + 3), title_txt, font=f_hdr, fill=(255, 255, 255))
        flag_txt = ("WARN: " + ",".join(met.code_flags))[:38] if has_flag else "CODE: OK"
        flag_col = (254, 226, 226) if has_flag else (134, 239, 172)
        draw.text((x0 + 6, y0 + 19), flag_txt, font=f_sub, fill=flag_col)

        rgb = cv2.cvtColor(cv2.resize(bgr, (tile_w, tile_h), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
        sheet.paste(Image.fromarray(rgb), (x0, y0 + header_h))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(str(output_path), format="JPEG", quality=86, optimize=True)
    return output_path


def _run_gemini_visual_critic(
    *,
    sheet_path: Path,
    metrics: list[TileMetricReport],
    composition: CompositionDocument,
    provider: AIProvider | None = None,
) -> tuple[VisualQACriticResponse | None, str | None]:
    """Send the numbered contact sheet to Gemini Vision (fast standard tier, non-lite) for per-edit feedback."""
    from app.ai.gemini_provider import fast_standard_tier_context

    settings = get_settings()
    ai = provider or get_ai_provider()
    # Skip real LLM call when running in offline mock mode so tests stay deterministic & instant
    if ai.__class__.__name__.lower().startswith("mock"):
        return None, None

    system_prompt = (
        "You are an expert commercial video editor performing a PRE-RENDER VISUAL QA CHECK.\n"
        "You are looking at a numbered contact sheet of rendered keyframes (#01, #02, ...) taken BEFORE "
        "full video encoding. Each tile shows one visual edit event at its peak frame WITH the real subtitles.\n"
        "Inspect EVERY numbered tile carefully for:\n"
        "1. Face/Mouth Obstruction: text, badges, pills, or icons covering the speaker's eyes, nose, mouth, or chin.\n"
        "2. Subtitle Collision: overlay graphics or titles colliding with the bottom subtitles.\n"
        "3. Text Readability & Clipping: letters cut off, squeezed unreadable, low contrast (white on white wall), "
        "or double-printed overlapping text.\n"
        "4. Visual Artifacts: white haze washing out the face, ghost clones, or placeholder strings (@creator).\n"
        "5. Zoom Pushing Face Into Subtitles: if a camera zoom ('digital_zoom', 'smooth_punch_in_zoom') shifts or "
        "enlarges the speaker's face, chin, or mouth into the lower subtitles (or makes framing too tight), "
        "return status='drop' immediately.\n"
        "6. AI B-Roll Quality & Brand Fidelity (when track == 'b_roll'): Inspect AI-generated image/video frames for "
        "distorted/warped geometry (broken double-pane car windows, twisted hands/wheels, garbled text/logos), "
        "clearly wrong/off-brand vehicles, or jarring visual glitches. If an AI B-roll looks broken or distorted, "
        "return status='drop' with concise feedback so it is automatically replaced before final render!\n"
        "For clean tiles, return status='pass'. For fixable issues, return status='fix' with concise feedback and a "
        "targeted `patch` (move `y_norm` to 0.13, `y_nudge_norm`, `force_dark_scrim: true`, shorten `text_override`, "
        "pick a high-contrast `accent_hex`, OR set `swap_effect_id` to one of: 'ae_kinetic_title_slate', "
        "'ae_editorial_quote_card', 'ag_hero_kinetic_text', 'lb_behind_head_word_tiles', 'ag_behind_head_badges', "
        "'ag_curved_halo_text'). For unfixable clashes, broken AI B-roll, or unsafe zooms, return status='drop'."
    )
    ev_by_id = {e.event_id: e for e in composition.events}
    tile_summaries = [
        {
            "tile_index": m.tile_index,
            "event_id": m.event_id,
            "effect_id": m.effect_id,
            "track": m.track,
            "timestamp_sec": m.timestamp_sec,
            "code_flags": m.code_flags,
            "face_overlap_ratio": m.face_overlap_ratio,
            "subtitle_collision_ratio": m.subtitle_collision_ratio,
            "face_subtitle_overlap_ratio": m.face_subtitle_overlap_ratio,
            "face_washout_delta": m.face_washout_delta,
            "contrast_delta": m.contrast_delta,
            **(
                {
                    "broll_source": str((ev_by_id[m.event_id].parameters or {}).get("broll_source") or ""),
                    "ai_prompt": str((ev_by_id[m.event_id].parameters or {}).get("ai_prompt") or "")[:140],
                }
                if m.track == "b_roll" and m.event_id in ev_by_id
                else {}
            ),
        }
        for m in metrics
    ]
    user_prompt = (
        f"Inspect all {len(metrics)} numbered tiles in this pre-render QA contact sheet "
        f"({composition.resolution.width}x{composition.resolution.height}).\n"
        "Return a strict VisualQACriticResponse JSON with one verdict per tile.\n\n"
        f"Tile metadata & Layer-1 pixel flags:\n{tile_summaries}"
    )

    handle = None
    try:
        handle = ai.upload_media(sheet_path, mime_type="image/jpeg")
        # Use fast standard tier so this tiny 1-image QA check finishes in ~3-5s instead of waiting in Flex queue!
        with fast_standard_tier_context(), api_cost_context(composition.project_id, "pre_render_visual_qa"):
            resp = ai.generate_structured(
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                response_model=VisualQACriticResponse,
                model=settings.gemini_model_qa_critic,
                media=[handle],
                max_retries=2,
            )
            return resp, None
    except Exception as exc:  # noqa: BLE001
        return None, f"Gemini Visual Critic error: {exc}"
    finally:
        if handle is not None:
            try:
                ai.cleanup_media(handle)
            except Exception:  # noqa: BLE001
                pass


_SAFE_SWAP_FALLBACKS = {
    "ae_kinetic_title_slate",
    "ae_editorial_quote_card",
    "lb_behind_head_word_tiles",
    "ag_hero_kinetic_text",
    "ag_behind_head_badges",
    "ag_curved_halo_text",
}


def _extract_primary_and_sub_text(
    params: dict[str, Any],
    *,
    stitched_transcript: TranscriptDocument | None = None,
    start_sec: float = 0.0,
    end_sec: float = 0.0,
) -> tuple[str, str]:
    _placeholders = {
        "KEY POINT",
        "KEY INSIGHT",
        "HIGHLIGHT",
        "SETUP",
        "COMPLETE",
        "SETUP COMPLETE",
        "DEMO",
        "STEP",
        "SUMMARY",
        "INFO",
        "TITLE",
    }
    main_txt = ""
    sub_txt = ""
    for k in _PRIMARY_TEXT_KEYS:
        v = params.get(k)
        if isinstance(v, str) and v.strip() and v.strip().upper() not in _placeholders:
            main_txt = v.strip()
            break
    for k in _SUBTEXT_KEYS:
        v = params.get(k)
        if isinstance(v, str) and v.strip() and v.strip().upper() not in _placeholders:
            sub_txt = v.strip()
            break

    # Pull actual spoken clause from transcript when missing or placeholder!
    if (not main_txt or main_txt.upper() in _placeholders) and stitched_transcript is not None:
        all_segs = [
            seg
            for cl in (stitched_transcript.clips or [])
            for seg in (cl.translated_segments or [])
            if float(seg.end_sec) >= start_sec - 0.15 and float(seg.start_sec) <= end_sec + 0.15
        ]
        joined = " ".join(str(s.english_text or s.original_text or "").strip() for s in all_segs).strip()
        if joined:
            clauses = [c.strip() for c in re.split(r"[.?!,;]+", joined) if len(c.strip()) >= 8]
            best = clauses[0] if clauses else joined
            words = [w.strip(".,;:-") for w in best.split() if w.strip(".,;:-")]
            while len(words) > 4 and words[0].lower() in {"can", "be", "is", "are", "so", "and", "but", "to", "that"}:
                words.pop(0)
            words = words[:6]
            while len(words) > 2 and words[-1].lower() in {"on", "in", "of", "to", "for", "with", "that", "the", "a"}:
                words.pop()
            if words:
                main_txt = " ".join(words).strip()

    # Never inject generic "HIGHLIGHT" or "KEY FEATURE" fallbacks that leak as "Highlight LIKE This"
    if sub_txt.upper() in _placeholders:
        sub_txt = ""
    if main_txt.upper() in _placeholders:
        main_txt = ""
    return main_txt, sub_txt


_CONTENT_SAFE_REPLACEMENT_POOL: tuple[str, ...] = (
    "lb_glass_edge_card",
    "ge_result_card",
    "custom_3d_object",
    "ag_hero_kinetic_text",
    "arrow_change_badge",
    "ge_swiss_grid",
    "rough_circle_highlight",
    "am_cursor_click_ripple",
    "vl_typed_opener",
    "rough_marker_underline",
    "ae_editorial_quote_card",
    "ae_signal_flow_diagram",
    "ae_split_stat_board",
    "ae_step_timeline_card",
    "ae_kinetic_title_slate",
)


def _pick_non_duplicate_replacement_event(
    ev: CompositionEvent,
    *,
    tried_effect_ids: set[str],
    used_in_video_ids: set[str],
    registry: EffectRegistry,
    stitched_transcript: TranscriptDocument | None = None,
) -> CompositionEvent | None:
    """Pick the best content-matched, NON-DUPLICATE safe skill to replace a failed QA edit (for 4-attempt loop)."""
    main_t, sub_t = _extract_primary_and_sub_text(
        ev.parameters or {},
        stitched_transcript=stitched_transcript,
        start_sec=ev.start_sec,
        end_sec=ev.end_sec,
    )
    combined_low = f"{main_t} {sub_t}".lower()
    m_num = re.search(r"([$₹]\s?\d[\d,]*|\d[\d,.]*\s?%|\b\d+\s?[xX]\b)", f"{main_t} {sub_t}")
    is_process = any(k in combined_low for k in ("voice", "command", "ai", "ac", "window", "adas", "sensor", "system"))
    raw_items = (ev.parameters or {}).get("items") or (ev.parameters or {}).get("steps")
    has_list = isinstance(raw_items, list) and len(raw_items) >= 2

    ordered: list[str] = []
    if m_num:
        ordered.extend(["ae_split_stat_board", "arrow_change_badge"])
    if is_process:
        ordered.append("ae_signal_flow_diagram")
    if has_list:
        ordered.extend(["ae_step_timeline_card", "ge_result_card"])
    for sid in _CONTENT_SAFE_REPLACEMENT_POOL:
        if sid not in ordered:
            ordered.append(sid)

    def _eligible(sid: str, *, allow_used_in_video: bool) -> bool:
        if sid in tried_effect_ids or sid == ev.effect_id:
            return False
        if not allow_used_in_video and sid in used_in_video_ids:
            return False
        item = registry.get(sid)
        if item is None:
            return False
        if item.manifest.visual_requirements.requires_subject_mask:
            return False
        return True

    chosen = next((s for s in ordered if _eligible(s, allow_used_in_video=False)), None)
    if chosen is None:
        chosen = next((s for s in ordered if _eligible(s, allow_used_in_video=True)), None)
    if chosen is None:
        return None

    from app.core.render_primitives import clip_text_words

    if not main_t:
        return None

    short_words = [w for w in main_t.split() if w][:3]
    short_phrase = clip_text_words(" ".join(short_words).upper(), 24)
    if not short_phrase:
        return None
    hero_w = clip_text_words(short_words[0].upper(), 14) if short_words else ""
    sub_w = clip_text_words(short_words[1].upper(), 14) if len(short_words) > 1 else ""
    clean_sub = sub_t if (sub_t and sub_t.lower() not in main_t.lower()) else ""

    if chosen == "ae_kinetic_title_slate":
        pos = ev.position.model_copy(update={"anchor": "full_frame", "x_norm": 0.5, "y_norm": 0.5})
        params: dict[str, Any] = {
            "kicker": clip_text_words(clean_sub.upper(), 24),
            "headline": clip_text_words(main_t.upper(), 46),
            "subtitle": "",
        }
    elif chosen == "ae_editorial_quote_card":
        pos = ev.position.model_copy(update={"anchor": "full_frame", "x_norm": 0.5, "y_norm": 0.5})
        params = {"kicker": clip_text_words(clean_sub.upper(), 24), "headline": clip_text_words(main_t, 52)}
    elif chosen == "ae_split_stat_board":
        pos = ev.position.model_copy(update={"anchor": "full_frame", "x_norm": 0.5, "y_norm": 0.5})
        params = {
            "stat_value": m_num.group(0).strip() if m_num else "100%",
            "headline": clip_text_words(main_t.upper(), 42),
            "subtitle": clip_text_words(clean_sub.upper(), 28),
            "percent": 88,
        }
    elif chosen == "ae_step_timeline_card":
        pos = ev.position.model_copy(update={"anchor": "full_frame", "x_norm": 0.5, "y_norm": 0.5})
        items_clean = [clip_text_words(str(x), 28) for x in (raw_items or [main_t, clean_sub])[:3] if str(x).strip()]
        params = {"headline": short_phrase, "items": items_clean}
    elif chosen == "ae_signal_flow_diagram":
        from app.services.creative_director import infer_contextual_flow_nodes

        f_hl, f_nodes = infer_contextual_flow_nodes(f"{main_t} {clean_sub}")
        pos = ev.position.model_copy(update={"anchor": "top_band", "x_norm": 0.5, "y_norm": 0.16})
        params = {"headline": f_hl, "layout": "hud_overlay", "nodes": f_nodes}
    elif chosen in ("rough_circle_highlight", "rough_marker_underline", "check_badge_stamp"):
        pos = ev.position.model_copy(update={"anchor": "top_band", "x_norm": 0.5, "y_norm": 0.14})
        params = {"text": short_phrase, "headline": short_phrase}
    elif chosen == "arrow_change_badge":
        pos = ev.position.model_copy(update={"anchor": "top_band", "x_norm": 0.5, "y_norm": 0.15})
        params = {"before": clip_text_words(hero_w, 12), "after": clip_text_words(sub_w or "NEXT", 12), "label": short_phrase}
    elif chosen == "ag_hero_kinetic_text":
        pos = ev.position.model_copy(update={"anchor": "top_band", "x_norm": 0.5, "y_norm": 0.16})
        params = {
            "top_line": clip_text_words(clean_sub.title(), 18),
            "hero_word": hero_w or short_phrase,
            "bottom_line": clip_text_words(sub_w.title(), 16),
        }
    elif chosen == "ge_result_card":
        pos = ev.position.model_copy(update={"anchor": "top_band", "x_norm": 0.5, "y_norm": 0.18})
        params = {
            "headline": short_phrase,
            "subline": clip_text_words(main_t, 44),
            "kicker": clip_text_words(clean_sub.upper(), 20),
        }
    else:
        pos = ev.position.model_copy(update={"anchor": "top_band", "x_norm": 0.5, "y_norm": 0.16})
        params = {"headline": short_phrase, "title": short_phrase, "text": short_phrase}

    clean_params = registry.sanitize_event_parameters(chosen, params)
    return ev.model_copy(
        update={
            "effect_id": chosen,
            "track": "motion_graphics",
            "position": pos,
            "parameters": clean_params,
        }
    )


def _apply_patch_to_event(
    ev: CompositionEvent,
    metric: TileMetricReport,
    verdict: VisualQATileVerdict | None,
    *,
    is_portrait: bool,
    frame_bgr: np.ndarray | None,
    ctx: EffectRenderContext,
    registry: EffectRegistry | None = None,
) -> tuple[CompositionEvent | None, list[str]]:
    """Apply deterministic Layer 1 + optional Gemini Layer 2 repairs (incl. skill swaps) to one event."""
    notes: list[str] = []
    if verdict and (verdict.status == "drop" or (verdict.patch and verdict.patch.drop_event)):
        return None, [f"Dropped by AI Critic: {verdict.feedback}"]

    new_params = copy.deepcopy(ev.parameters or {})
    new_pos = ev.position.model_copy(deep=True)
    new_track = ev.track
    new_effect_id = ev.effect_id
    flags = set(metric.code_flags)

    # Layer 1 automatic fixes
    if "placeholder_text" in flags:
        if "handle" in new_params and str(new_params["handle"]).strip().lower() in ("@creator", "creator"):
            new_params["handle"] = ""
            notes.append("Cleared placeholder handle '@creator'")
        elif "query" in new_params and "social media" in str(new_params["query"]).lower():
            new_params["query"] = ""
            notes.append("Cleared placeholder search query so it derives from live speech")
        else:
            return None, [f"Dropped event with placeholder text ({metric.placeholder_found})"]

    if "simultaneous_behind_overlap" in flags:
        return None, ["Dropped duplicate overlapping behind-head/hero graphic at same timestamp"]

    if "overlaps_behind_head_hero" in flags:
        return None, ["Dropped front top pill overlapping behind-head hero typography"]

    if "face_washout" in flags:
        # First try rescuing full-frame graphic in-place via 50/50 split-screen (keeps speaker face crisp!)
        if not bool(new_params.get("split_50_50")) and ev.track != "camera_motion":
            new_params["split_50_50"] = True
            notes.append(
                f"Rescued '{ev.effect_id}' in-place via 50/50 split-screen "
                f"(prevented face washout +{metric.face_washout_delta:.0f} luma without swapping skill)"
            )
        else:
            return None, [f"Dropped washout effect (face brightness +{metric.face_washout_delta:.0f} luma)"]

    if "zoom_face_subtitle_overlap" in flags:
        return None, ["Dropped unsafe camera zoom that stacked or pushed speaker face into subtitle zone"]

    if "simultaneous_text_overlap" in flags and ev.track != "behind_subject":
        # Shift colliding upper/mid front overlay higher or drop duplicate front overlay cleanly
        if new_pos.y_norm > 0.25:
            new_pos.y_norm = 0.12
            new_pos.anchor = "top_band"
            new_params["_qa_y_nudge_norm"] = round(float(new_params.get("_qa_y_nudge_norm") or 0.0) - 0.16, 3)
            notes.append("Shifted upward to avoid simultaneous text overlap")
        else:
            return None, ["Dropped overlapping duplicate front text event"]

    if "face_overlap" in flags or "subtitle_collision" in flags:
        if is_portrait:
            safe_y_norm = 0.13
            max_y_norm = 0.36
            if frame_bgr is not None:
                h_f, w_f = frame_bgr.shape[:2]
                faces = detect_faces_and_eyes_yunet(frame_bgr)
                fb = (
                    [
                        faces[0]["box"][0] / float(w_f),
                        faces[0]["box"][1] / float(h_f),
                        faces[0]["box"][2] / float(w_f),
                        faces[0]["box"][3] / float(h_f),
                    ]
                    if faces
                    else None
                )
                layout = compute_face_safe_layout(w_f, h_f, fb)
                safe_y_norm = round(max(0.08, min(0.20, (layout.head_top_y * 0.55) / float(max(1, h_f)))), 3)
                max_y_norm = round(max(0.24, min(0.40, (layout.head_top_y - 10.0) / float(max(1, h_f)))), 3)
            new_pos.anchor = "top_band"
            new_pos.y_norm = safe_y_norm
            # In-place Spatial Rescue: uniformly scale & place the EXACT same skill cleanly inside
            # the open upper headspace above the speaker's head (prevents face/subtitle collision WITHOUT swapping!)
            new_params["_qa_fit_top_box"] = True
            new_params["_qa_max_y_norm"] = max_y_norm
            notes.append(f"Auto-fitted '{ev.effect_id}' into face-safe upper headspace (y<= {max_y_norm:.2f})")
        else:
            new_pos.anchor = "top_right" if new_pos.x_norm >= 0.5 else "top_left"
            new_pos.y_norm = 0.18
            new_params["_qa_fit_top_box"] = True
            new_params["_qa_max_y_norm"] = 0.44
            notes.append("Auto-fitted graphic into safe upper-side zone")

    if "low_contrast" in flags and ev.effect_id not in _OPAQUE_SELF_CONTAINED_CARDS:
        new_params["_qa_force_dark_scrim"] = True
        if frame_bgr is not None:
            ad = resolve_adaptive_style(frame_bgr, ev, ctx)
            if "accent_hex" in new_params:
                new_params["accent_hex"] = ad.text_on_video_hex if ad.is_light_bg else ad.accent_hex
        notes.append("Added dark contrast scrim for crisp readability")

    # Layer 2 Gemini structured patch overrides (applied on top of Layer 1)
    if verdict and verdict.status == "fix" and verdict.patch is not None:
        pt = verdict.patch
        if pt.y_norm is not None:
            new_pos.y_norm = float(pt.y_norm)
            notes.append(f"AI set y_norm={pt.y_norm:.2f}")
        if pt.x_norm is not None:
            new_pos.x_norm = float(pt.x_norm)
            notes.append(f"AI set x_norm={pt.x_norm:.2f}")
        if pt.anchor and pt.anchor in _VALID_ANCHORS:
            new_pos.anchor = pt.anchor
            notes.append(f"AI set anchor={pt.anchor}")
        if pt.y_nudge_norm is not None and abs(pt.y_nudge_norm) > 0.01:
            new_params["_qa_y_nudge_norm"] = round(float(pt.y_nudge_norm), 3)
            notes.append(f"AI nudged y by {pt.y_nudge_norm:+.2f}")
        if pt.force_dark_scrim is True and ev.effect_id not in _OPAQUE_SELF_CONTAINED_CARDS:
            new_params["_qa_force_dark_scrim"] = True
            notes.append("AI enabled dark contrast scrim")
        if pt.place_behind_speaker is not None:
            new_params["place_behind_speaker"] = bool(pt.place_behind_speaker)
            if pt.place_behind_speaker:
                new_track = "behind_subject"
                new_pos.anchor = "behind_subject"
            notes.append(f"AI set behind_speaker={pt.place_behind_speaker}")
        if pt.accent_hex and re.match(r"^#[0-9a-fA-F]{6}$", pt.accent_hex.strip()):
            hx = pt.accent_hex.strip()
            for ck in ("accent_hex", "color", "word_color", "gold_hex"):
                if ck in new_params:
                    new_params[ck] = hx
            notes.append(f"AI recolored accent to {hx}")
        if pt.text_override and pt.text_override.strip():
            txt = pt.text_override.strip()
            for tk in _PRIMARY_TEXT_KEYS:
                if tk in new_params and isinstance(new_params[tk], str):
                    new_params[tk] = txt
                    notes.append(f"AI refined '{tk}' -> '{txt}'")
                    break
        if pt.subtext_override and pt.subtext_override.strip():
            stxt = pt.subtext_override.strip()
            for sk in _SUBTEXT_KEYS:
                if sk in new_params and isinstance(new_params[sk], str):
                    new_params[sk] = stxt
                    notes.append(f"AI refined '{sk}' -> '{stxt}'")
                    break
        if (
            pt.swap_effect_id
            and pt.swap_effect_id.strip() in _SAFE_SWAP_FALLBACKS
            and pt.swap_effect_id.strip() != new_effect_id
            and (registry is None or registry.get(pt.swap_effect_id.strip()) is not None)
        ):
            target_sid = pt.swap_effect_id.strip()
            main_t, sub_t = _extract_primary_and_sub_text(new_params)
            if pt.text_override and pt.text_override.strip():
                main_t = pt.text_override.strip()
            if pt.subtext_override and pt.subtext_override.strip():
                sub_t = pt.subtext_override.strip()
            from app.core.render_primitives import clip_text_words

            new_effect_id = target_sid
            if target_sid == "ae_kinetic_title_slate":
                new_track = "motion_graphics"
                new_pos = ev.position.model_copy(update={"anchor": "full_frame", "x_norm": 0.5, "y_norm": 0.5})
                new_params = {
                    "kicker": clip_text_words(sub_t.upper(), 24),
                    "headline": clip_text_words(main_t.upper(), 46),
                    "subtitle": "",
                }
            elif target_sid == "ae_editorial_quote_card":
                new_track = "motion_graphics"
                new_pos = ev.position.model_copy(update={"anchor": "full_frame", "x_norm": 0.5, "y_norm": 0.5})
                new_params = {
                    "kicker": clip_text_words(sub_t.upper(), 24),
                    "headline": clip_text_words(main_t, 52),
                }
            elif target_sid == "lb_behind_head_word_tiles":
                new_track = "behind_subject"
                new_pos = ev.position.model_copy(update={"anchor": "behind_subject", "x_norm": 0.5, "y_norm": 0.30})
                new_params = {"word": clip_text_words(main_t.upper(), 12), "mode": "word"}
            elif target_sid == "ag_hero_kinetic_text":
                new_track = "motion_graphics"
                new_pos = ev.position.model_copy(update={"anchor": "top_band", "x_norm": 0.5, "y_norm": 0.18})
                new_params = {
                    "top_line": clip_text_words(sub_t.title(), 18),
                    "hero_word": clip_text_words(main_t.upper(), 16),
                    "bottom_line": "",
                }
            elif target_sid == "ag_behind_head_badges":
                new_track = "behind_subject"
                new_pos = ev.position.model_copy(update={"anchor": "behind_subject", "x_norm": 0.5, "y_norm": 0.34})
                new_params = {
                    "left_label": clip_text_words(main_t.upper(), 16),
                    "right_label": clip_text_words(sub_t.upper(), 16),
                }
            elif target_sid == "ag_curved_halo_text":
                new_track = "behind_subject"
                new_pos = ev.position.model_copy(update={"anchor": "behind_subject", "x_norm": 0.5, "y_norm": 0.30})
                new_params = {
                    "arc_text": clip_text_words(main_t.upper(), 16),
                    "chest_word": clip_text_words(sub_t.upper(), 14),
                }
            notes.append(f"AI swapped '{ev.effect_id}' -> '{target_sid}'")

    if not notes:
        return ev, []

    patched = ev.model_copy(
        update={
            "effect_id": new_effect_id,
            "track": new_track,
            "position": new_pos,
            "parameters": new_params,
        }
    )
    return patched, notes


def run_pre_render_visual_qa(
    *,
    a_roll_path: Path,
    composition: CompositionDocument,
    registry: EffectRegistry,
    output_dir: Path,
    visual_analysis: VisualAnalysisDocument | None = None,
    stitched_transcript: TranscriptDocument | None = None,
    subtitles_enabled: bool = True,
    subtitle_mode: str = "english_clause",
    max_rounds: int = 5,
    max_replacement_attempts: int = 4,
    use_ai_critic: bool = True,
    provider: AIProvider | None = None,
    project_name: str = "",
    video_title: str = "",
    working_folder: Path | None = None,
    on_progress: ProgressFn | None = None,
) -> tuple[CompositionDocument, PreRenderVisualQAReport]:
    """Run 2-layer Pre-Render AI Visual QA & Auto-Repair Gate with up to 4 non-duplicate skill replacement attempts."""
    from app.services.skill_issue_logger import mark_skill_replacement_passed, record_skill_issue

    output_dir.mkdir(parents=True, exist_ok=True)
    probe = probe_media(a_roll_path)
    width = int(probe.width or composition.resolution.width or 720)
    height = int(probe.height or composition.resolution.height or 1280)
    fps = float(probe.fps or composition.fps or 30.0)
    dur = float(probe.duration_sec or 10.0)
    is_portrait = height > width
    res_label = f"{width}x{height}"
    orient_label = "portrait" if is_portrait else "landscape"

    curr_comp = composition.model_copy(deep=True)
    inspected_events = _select_events_to_inspect(curr_comp)
    if not inspected_events:
        return curr_comp, PreRenderVisualQAReport(
            project_id=composition.project_id,
            composition_version=composition.composition_version,
            rounds_run=0,
            total_edits_checked=0,
            overall_score=9.5,
            summary="No visual overlay/FX events needed pre-render visual inspection.",
        )

    before_sheet_path: Path | None = None
    after_sheet_path: Path | None = None
    ai_critic_used = False
    qa_error_msg: str | None = None
    rounds_run = 0
    all_applied_notes: dict[str, list[str]] = {}
    dropped_ids: set[str] = set()
    final_tile_reports: list[dict[str, Any]] = []
    last_overall_score = 9.0
    last_summary = "All checked edits passed pre-render visual QA."

    tried_skills_by_event: dict[str, set[str]] = {}
    replacement_attempts_by_event: dict[str, int] = {}
    pending_issue_ids_by_event: dict[str, list[str]] = {}
    _structural_drop_flags = {
        "simultaneous_behind_overlap",
        "overlaps_behind_head_hero",
        "zoom_face_subtitle_overlap",
        "simultaneous_text_overlap",
    }

    raw_frame_cache: dict[str, tuple[float, int, np.ndarray]] = {}
    rendered_tile_cache: dict[str, tuple[np.ndarray, TileMetricReport]] = {}
    dirty_event_ids: set[str] = set()

    eff_max_rounds = max(1, min(max_replacement_attempts + 1, int(max_rounds)))

    cap = cv2.VideoCapture(str(a_roll_path))
    try:
        for rnd in range(1, eff_max_rounds + 1):
            rounds_run = rnd
            cur_targets = _select_events_to_inspect(curr_comp)
            if not cur_targets:
                break

            to_render_count = (
                len(cur_targets) if rnd == 1 else sum(1 for e in cur_targets if e.event_id in dirty_event_ids)
            )
            if on_progress:
                on_progress(
                    0.15 if rnd == 1 else min(0.92, 0.45 + 0.11 * (rnd - 1)),
                    f"Pre-Render Visual QA (Round {rnd}/{eff_max_rounds}): snapshotting {to_render_count} edit(s)...",
                )

            raw_ad = getattr(curr_comp, "adaptive_style", None)
            ad_dict = (
                dict(raw_ad)
                if isinstance(raw_ad, dict)
                else (raw_ad.model_dump() if hasattr(raw_ad, "model_dump") else None)
            )
            qa_palette_id = str((ad_dict or {}).get("color_palette_id") or "").strip() or None
            context = EffectRenderContext(
                width=width,
                height=height,
                fps=fps,
                duration_sec=dur,
                visual_analysis=visual_analysis,
                stitched_transcript=stitched_transcript,
                subtitle_mode=subtitle_mode,
                adaptive_style=ad_dict,
            )

            from app.core.color_palettes import active_studio_palette_context

            rendered_tiles: list[tuple[np.ndarray, TileMetricReport]] = []
            patched_only_tiles: list[tuple[np.ndarray, TileMetricReport]] = []
            try:
                with active_studio_palette_context(qa_palette_id):
                    for t_idx, ev in enumerate(cur_targets, start=1):
                        # Delta-only optimization: in Round 2 reuse already-rendered tiles for untouched edits!
                        if rnd > 1 and ev.event_id not in dirty_event_ids and ev.event_id in rendered_tile_cache:
                            c_bgr, c_met = rendered_tile_cache[ev.event_id]
                            ren_bgr = c_bgr
                            met = c_met.model_copy(update={"tile_index": t_idx})
                            rendered_tiles.append((ren_bgr, met))
                            continue

                        if ev.event_id in raw_frame_cache:
                            t_peak, f_idx, raw_bgr = raw_frame_cache[ev.event_id]
                        else:
                            ev_mid = ev.start_sec + 0.48 * max(0.2, ev.end_sec - ev.start_sec)
                            t_peak = min(max(0.05, ev_mid), max(0.05, dur - 0.05))
                            f_idx = max(0, int(round(t_peak * fps)))
                            raw_bgr = _seek_frame_bgr(cap, t_peak, fps, width, height)
                            if raw_bgr is None:
                                continue
                            raw_frame_cache[ev.event_id] = (t_peak, f_idx, raw_bgr)

                        ren_bgr, met = _render_snapshot_and_metrics(
                            tile_index=t_idx,
                            target_ev=ev,
                            raw_bgr=raw_bgr,
                            t_peak=t_peak,
                            frame_idx=f_idx,
                            composition=curr_comp,
                            registry=registry,
                            context=context,
                            visual_analysis=visual_analysis,
                            subtitles_enabled=subtitles_enabled,
                        )
                        rendered_tile_cache[ev.event_id] = (ren_bgr, met)
                        rendered_tiles.append((ren_bgr, met))
                        if rnd > 1 and ev.event_id in dirty_event_ids:
                            patched_only_tiles.append((ren_bgr, met))

                if not rendered_tiles:
                    break

                sheet_file = output_dir / (
                    f"pre_render_qa_c{composition.composition_version}_before.jpg"
                    if rnd == 1
                    else f"pre_render_qa_c{composition.composition_version}_after.jpg"
                )
                _build_qa_contact_sheet(rendered_tiles, sheet_file, is_portrait=is_portrait)
                if rnd == 1:
                    before_sheet_path = sheet_file
                else:
                    after_sheet_path = sheet_file

                metrics_list = [m for _, m in rendered_tiles]
                verdict_by_event: dict[str, VisualQATileVerdict] = {}

                # Layer 2: Gemini Vision Critic (Round 1 inspects all; Round 2 verifies ONLY the patched delta tiles!)
                should_call_ai = use_ai_critic and (rnd == 1 or bool(patched_only_tiles))
                if should_call_ai:
                    if rnd == 1:
                        ai_sheet = sheet_file
                        ai_metrics = metrics_list
                    else:
                        ai_sheet = output_dir / f"pre_render_qa_c{composition.composition_version}_delta_r{rnd}.jpg"
                        _build_qa_contact_sheet(patched_only_tiles, ai_sheet, is_portrait=is_portrait)
                        ai_metrics = [m for _, m in patched_only_tiles]
                    if on_progress:
                        on_progress(
                            0.42 if rnd == 1 else 0.85,
                            f"AI Visual Critic inspecting {len(ai_metrics)} snapshot(s) (Round {rnd})...",
                        )
                    ai_resp, err_s = _run_gemini_visual_critic(
                        sheet_path=ai_sheet,
                        metrics=ai_metrics,
                        composition=curr_comp,
                        provider=provider,
                    )
                    if err_s:
                        qa_error_msg = err_s
                    if ai_resp is not None:
                        ai_critic_used = True
                        last_overall_score = float(ai_resp.overall_score)
                        last_summary = ai_resp.summary
                        for v in ai_resp.verdicts:
                            verdict_by_event[v.event_id] = v

                # Apply fixes (Layer 1 + Layer 2 + Up-to-4 Non-Duplicate Skill Replacement & Issue Logging)
                any_changed = False
                next_dirty: set[str] = set()
                next_events: list[CompositionEvent] = []
                metric_map = {m.event_id: m for m in metrics_list}
                used_in_video_ids = {
                    e.effect_id for e in curr_comp.events if e.track not in ("captions", "audio_fx", "audio_sfx")
                }

                for ev in curr_comp.events:
                    if ev.event_id not in metric_map:
                        next_events.append(ev)
                        continue
                    met = metric_map[ev.event_id]
                    verd = verdict_by_event.get(ev.event_id)
                    raw_bgr_ref = raw_frame_cache[ev.event_id][2] if ev.event_id in raw_frame_cache else None
                    repaired, notes = _apply_patch_to_event(
                        ev,
                        met,
                        verd,
                        is_portrait=is_portrait,
                        frame_bgr=raw_bgr_ref,
                        ctx=context,
                        registry=registry,
                    )

                    # If this event passed cleanly on a retry round, mark prior logged retries as replaced_and_passed!
                    is_clean_now = repaired is not None and not notes and not met.code_flags
                    if is_clean_now and ev.event_id in pending_issue_ids_by_event:
                        mark_skill_replacement_passed(
                            pending_issue_ids_by_event.pop(ev.event_id, []),
                            final_effect_id=ev.effect_id,
                        )

                    # Determine whether a standalone edit needs non-duplicate skill replacement instead of dropping!
                    is_structural_drop = bool(set(met.code_flags) & _structural_drop_flags) or (
                        ev.effect_id in _ZOOM_EFFECT_IDS
                    )
                    still_failing_after_tweak = (
                        repaired is not None
                        and rnd >= 2
                        and bool(met.code_flags)
                        and repaired.effect_id == ev.effect_id
                        and not is_structural_drop
                    )
                    needs_replacement = (repaired is None and not is_structural_drop) or still_failing_after_tweak

                    if needs_replacement:
                        tried = tried_skills_by_event.setdefault(ev.event_id, set())
                        tried.add(ev.effect_id)
                        attempts_done = replacement_attempts_by_event.get(ev.event_id, 0)
                        fail_reason = (
                            (verd.feedback if verd and verd.feedback else "")
                            or ("; ".join(notes) if notes else "")
                            or (f"Code QA flags: {', '.join(met.code_flags)}" if met.code_flags else "Failed Visual QA")
                        )

                        if attempts_done < max_replacement_attempts and rnd < eff_max_rounds:
                            cand_rep = _pick_non_duplicate_replacement_event(
                                ev,
                                tried_effect_ids=tried,
                                used_in_video_ids=used_in_video_ids,
                                registry=registry,
                                stitched_transcript=stitched_transcript,
                            )
                            if cand_rep is not None:
                                attempt_num = attempts_done + 1
                                replacement_attempts_by_event[ev.event_id] = attempt_num
                                tried.add(cand_rep.effect_id)
                                used_in_video_ids.add(cand_rep.effect_id)
                                rec = record_skill_issue(
                                    failed_effect_id=ev.effect_id,
                                    attempt_number=attempt_num,
                                    max_attempts=max_replacement_attempts,
                                    outcome="replaced_retry",
                                    replaced_with_effect_id=cand_rep.effect_id,
                                    code_flags=list(met.code_flags),
                                    ai_feedback=fail_reason,
                                    project_id=composition.project_id,
                                    project_name=project_name,
                                    video_title=video_title,
                                    event_id=ev.event_id,
                                    event_timestamp_sec=met.timestamp_sec,
                                    resolution=res_label,
                                    orientation=orient_label,
                                    working_folder=working_folder,
                                )
                                pending_issue_ids_by_event.setdefault(ev.event_id, []).append(rec.issue_id)
                                swap_note = (
                                    f"Attempt {attempt_num}/{max_replacement_attempts}: replaced failed "
                                    f"'{ev.effect_id}' with non-duplicate '{cand_rep.effect_id}' ({fail_reason})"
                                )
                                any_changed = True
                                next_dirty.add(ev.event_id)
                                all_applied_notes.setdefault(ev.event_id, []).append(swap_note)
                                next_events.append(cand_rep)
                                continue

                        # Exhausted all 4 replacement attempts -> drop & record issue in persistent log!
                        record_skill_issue(
                            failed_effect_id=ev.effect_id,
                            attempt_number=min(max_replacement_attempts, attempts_done + 1),
                            max_attempts=max_replacement_attempts,
                            outcome="dropped_after_4_attempts",
                            replaced_with_effect_id=None,
                            code_flags=list(met.code_flags),
                            ai_feedback=fail_reason,
                            project_id=composition.project_id,
                            project_name=project_name,
                            video_title=video_title,
                            event_id=ev.event_id,
                            event_timestamp_sec=met.timestamp_sec,
                            resolution=res_label,
                            orientation=orient_label,
                            working_folder=working_folder,
                        )
                        drop_note = (
                            f"Dropped '{ev.effect_id}' after {attempts_done}/{max_replacement_attempts} "
                            f"replacement attempt(s) — logged to skill_issues_log.txt ({fail_reason})"
                        )
                        any_changed = True
                        all_applied_notes.setdefault(ev.event_id, []).append(drop_note)
                        dropped_ids.add(ev.event_id)
                        continue

                    if notes:
                        any_changed = True
                        next_dirty.add(ev.event_id)
                        all_applied_notes.setdefault(ev.event_id, []).extend(notes)
                    if repaired is None:
                        dropped_ids.add(ev.event_id)
                    else:
                        next_events.append(repaired)
                dirty_event_ids = next_dirty

                # Build per-tile report snapshot for this round
                round_reports: list[dict[str, Any]] = []
                for met in metrics_list:
                    verd = verdict_by_event.get(met.event_id)
                    applied_for_ev = all_applied_notes.get(met.event_id, [])
                    if met.event_id in dropped_ids:
                        st = "dropped"
                    elif applied_for_ev:
                        st = "fixed"
                    elif met.code_flags or (verd and verd.status != "pass"):
                        st = "fixed"
                    else:
                        st = "pass"
                    fallback_fb = (
                        "Clean placement & readability."
                        if not met.code_flags
                        else f"Flagged: {', '.join(met.code_flags)}"
                    )
                    fb = verd.feedback if verd else ("; ".join(applied_for_ev) if applied_for_ev else fallback_fb)
                    round_reports.append(
                        {
                            "tile_index": met.tile_index,
                            "event_id": met.event_id,
                            "effect_id": met.effect_id,
                            "track": met.track,
                            "timestamp_sec": met.timestamp_sec,
                            "status": st,
                            "code_flags": met.code_flags,
                            "feedback": fb,
                            "applied_fixes": applied_for_ev,
                        }
                    )
                final_tile_reports = round_reports

                if not any_changed:
                    break

                # Validate each patched event individually so one pre-existing warning never blocks valid QA fixes!
                validated_events: list[CompositionEvent] = []
                orig_by_id = {e.event_id: e for e in curr_comp.events}
                for ev_cand in next_events:
                    orig_ev = orig_by_id.get(ev_cand.event_id)
                    if orig_ev is not None and ev_cand != orig_ev:
                        cand_errs = registry.validate_event(ev_cand, total_duration_sec=dur)
                        orig_errs = registry.validate_event(orig_ev, total_duration_sec=dur)
                        if len(cand_errs) <= len(orig_errs):
                            validated_events.append(ev_cand)
                        else:
                            validated_events.append(orig_ev)
                    else:
                        validated_events.append(ev_cand)
                curr_comp = curr_comp.model_copy(update={"events": validated_events})
            finally:
                context.close()
    finally:
        cap.release()

    # Keep dropped events visible in the UI feedback table too!
    reported_ids = {r["event_id"] for r in final_tile_reports}
    for d_id in dropped_ids:
        if d_id not in reported_ids:
            final_tile_reports.append(
                {
                    "tile_index": len(final_tile_reports) + 1,
                    "event_id": d_id,
                    "effect_id": "removed_event",
                    "track": "motion_graphics",
                    "timestamp_sec": 0.0,
                    "status": "dropped",
                    "code_flags": [],
                    "feedback": "; ".join(all_applied_notes.get(d_id, ["Removed during QA"])),
                    "applied_fixes": all_applied_notes.get(d_id, []),
                }
            )

    passed_cnt = sum(1 for r in final_tile_reports if r["status"] == "pass")
    fixed_cnt = sum(1 for r in final_tile_reports if r["status"] == "fixed")
    dropped_cnt = sum(1 for r in final_tile_reports if r["status"] == "dropped")

    if not ai_critic_used:
        # Compute deterministic QA quality score
        penalty = fixed_cnt * 0.35 + dropped_cnt * 0.45
        last_overall_score = round(max(6.0, min(9.8, 9.6 - penalty)), 1)
        last_summary = (
            f"Checked {len(final_tile_reports)} edits across {rounds_run} round(s): "
            f"{passed_cnt} clean, {fixed_cnt} auto-fixed, {dropped_cnt} dropped."
        )

    report = PreRenderVisualQAReport(
        project_id=composition.project_id,
        composition_version=composition.composition_version,
        rounds_run=rounds_run,
        ai_critic_used=ai_critic_used,
        qa_error=qa_error_msg,
        total_edits_checked=len(final_tile_reports),
        passed_count=passed_cnt,
        fixed_count=fixed_cnt,
        dropped_count=dropped_cnt,
        overall_score=last_overall_score,
        summary=last_summary + (f" (Note: {qa_error_msg})" if qa_error_msg and not ai_critic_used else ""),
        before_sheet_path=str(before_sheet_path) if before_sheet_path else None,
        after_sheet_path=str(after_sheet_path) if after_sheet_path else None,
        tile_reports=final_tile_reports,
    )
    if on_progress:
        on_progress(1.0, f"Pre-Render QA complete: {passed_cnt} clean, {fixed_cnt} auto-fixed, {dropped_cnt} removed.")
    return curr_comp, report
