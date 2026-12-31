"""Stage 4B Multimodal Creative Director AI: Tier-2 manifest schema injection, B-roll binding & Placement Solver."""

from __future__ import annotations

import json
import re
from pathlib import Path
from statistics import median
from typing import Any

from app.ai import AIProvider, get_ai_provider
from app.ai.base import AIValidationError
from app.config import get_settings
from app.core.caption_curator import sanitize_onscreen_text, simplify_for_five_year_old
from app.core.cost_tracker import api_cost_context
from app.core.ffmpeg_utils import probe_media
from app.core.video_theme_extractor import sample_video_master_palette
from app.core.video_theme_packs import detect_video_theme_pack
from app.schemas.composition import CompositionDocument, CompositionEvent, EventPosition
from app.schemas.edl import Resolution
from app.schemas.storyboard import StoryboardDocument
from app.schemas.transcript import TranscriptDocument
from app.schemas.visual_analysis import VisualAnalysisDocument
from app.services.broll_engine import list_saved_ai_broll_catalog, resolve_broll_clip
from app.services.effect_registry import EffectRegistry
from app.services.multilingual_understanding import ensure_stitched_clause_translations
from app.services.placement_solver import solve_composition_placement

PROMPT_PATH = Path(__file__).resolve().parent.parent / "ai" / "prompts" / "creative_director.md"

_ZOOM_EFFECT_IDS = {"digital_zoom", "smooth_punch_in_zoom", "kinetic_zoom_punch"}

_LEAKED_SKILL_LABEL_RE = re.compile(
    r"\b(?:step\s+deck|clean\s+os|swiss\s+grid|result\s+card|caption\s+news|seoul\s+list|"
    r"tactile\s+paper|halftone\s+dossier|kinetic\s+title\s+slate|editorial\s+quote\s+card|"
    r"split\s+stat\s+board|step\s+timeline\s+card|floating\s+ui\s+overlay)\b[:\s\-–—]*",
    re.IGNORECASE,
)

_DANGLING_TRAILING_WORDS = {
    "in",
    "of",
    "to",
    "for",
    "with",
    "about",
    "on",
    "at",
    "by",
    "the",
    "a",
    "an",
    "is",
    "are",
    "was",
    "were",
    "and",
    "or",
    "but",
    "that",
    "which",
    "who",
    "your",
    "my",
    "our",
    "their",
    "his",
    "her",
    "its",
    "all",
    "this",
    "these",
    "those",
    "very",
    "such",
    "without",
    "into",
    "from",
    "only",
    "just",
    "some",
    "any",
    "be",
    "being",
    "can",
    "will",
    "would",
    "should",
    "could",
    "efficiently",
    "single",
    "now",
    "really",
}

_FILLER_KICKER_WORDS = frozenset(
    {
        "THATS",
        "THAT'S",
        "SURE",
        "TEST",
        "SHOW",
        "WELL",
        "JUST",
        "REALLY",
        "NOW",
        "PLUS",
        "ALSO",
        "HERE",
        "THERE",
        "DEFINITELY",
    }
)


def detect_speech_silence_gaps(
    stitched_transcript: TranscriptDocument | None,
    total_duration_sec: float,
    *,
    visual_analysis: VisualAnalysisDocument | None = None,
    min_gap_sec: float = 1.5,
) -> list[dict[str, Any]]:
    """Detect speech-silence & live product-demo gaps (>=1.5s) with surrounding context and face visibility."""
    if stitched_transcript is None or not stitched_transcript.clips:
        return []

    spans: list[tuple[float, float, str]] = []
    for cl in stitched_transcript.clips:
        if cl.translated_segments:
            for seg in cl.translated_segments:
                txt = str(seg.english_text or seg.text or "").strip()
                if txt:
                    spans.append((float(seg.start_sec), float(seg.end_sec), txt))
        elif cl.words:
            # Group contiguous words separated by <0.8s into spoken spans
            cur_s = float(cl.words[0].start_sec)
            cur_e = float(cl.words[0].end_sec)
            cur_w = [cl.words[0].text]
            for wd in cl.words[1:]:
                if float(wd.start_sec) - cur_e >= 0.8:
                    spans.append((cur_s, cur_e, " ".join(cur_w)))
                    cur_s, cur_e, cur_w = float(wd.start_sec), float(wd.end_sec), [wd.text]
                else:
                    cur_e = max(cur_e, float(wd.end_sec))
                    cur_w.append(wd.text)
            spans.append((cur_s, cur_e, " ".join(cur_w)))

    if not spans:
        return []
    spans.sort(key=lambda x: x[0])

    va_frames = list(visual_analysis.frames) if (visual_analysis and visual_analysis.frames) else []

    def _face_visible_in_window(t0: float, t1: float) -> bool:
        if not va_frames:
            return True
        win_f = [fr for fr in va_frames if t0 <= fr.timestamp_sec <= t1]
        if not win_f:
            near = min(va_frames, key=lambda fr: abs(fr.timestamp_sec - (t0 + t1) * 0.5))
            return bool(near.face_box_norm)
        face_hits = sum(1 for fr in win_f if fr.face_box_norm)
        return face_hits >= max(1, (len(win_f) + 1) // 2)

    gaps: list[dict[str, Any]] = []
    for idx in range(len(spans) - 1):
        gs = round(spans[idx][1], 2)
        ge = round(min(total_duration_sec, spans[idx + 1][0]), 2)
        if ge - gs >= min_gap_sec:
            has_face = _face_visible_in_window(gs, ge)
            gaps.append(
                {
                    "start_sec": gs,
                    "end_sec": ge,
                    "duration_sec": round(ge - gs, 2),
                    "has_speaker_face_on_screen": has_face,
                    "gap_kind": "silent_pause_reaction" if has_face else "live_product_or_screen_demo",
                    "preceding_speech": spans[idx][2][:140],
                    "following_speech": spans[idx + 1][2][:140],
                    "recommended_action": (
                        "Watch the live product/screen demo in this window and overlay `ae_signal_flow_diagram` "
                        "(layout='hud_overlay') illustrating the invisible step-by-step system flow (e.g. VOICE MIC -> "
                        "AI ENGINE -> SYSTEM -> ACTION ON) WITHOUT covering the live demo with unrelated B-roll!"
                        if not has_face
                        else "Fill this silent pause with `ae_signal_flow_diagram` (layout='fullscreen'), "
                        "`ae_kinetic_title_slate`, or a distinct bespoke AI/B-roll cutaway (never repeat B-roll)."
                    ),
                }
            )
    return gaps


def infer_contextual_flow_nodes(context_text: str) -> tuple[str, list[str]]:
    """Build domain-accurate 3-4 node After Effects signal flow labels from spoken trigger context."""
    low = (context_text or "").lower()
    has_auto_domain = any(
        k in low for k in ("car", "suv", "vinfast", "hyundai", "dashboard", "infotainment", "turn on ac", "hey vinfast")
    )
    if any(
        k in low for k in ("video edit", "editor", "editing", "human editor", "footage", "ai can edit", "edited by ai")
    ):
        return "AI EDITING WORKFLOW", ["RAW FOOTAGE", "AI SCRIPT & CUTS", "AUTO GRAPHICS", "FINAL REEL"]
    if any(k in low for k in ("two-wheeler", "two wheeler", "scooter", "manufacturing", "ebike", "e-bike")):
        return "EV PRODUCTION FLOW", ["SMART DESIGN", "IN-HOUSE BUILD", "QUALITY TEST", "READY TO RIDE"]
    if has_auto_domain and any(k in low for k in ("ac", "air condition", "cool", "climate", "temperature")):
        return "SMART VOICE AC FLOW", ["VOICE MIC", "AI ENGINE", "CLIMATE SYS", "AC TURNED ON"]
    if has_auto_domain and any(k in low for k in ("window", "sunroof", "door", "trunk")):
        return "SMART VOICE WINDOW FLOW", ["VOICE MIC", "AI ENGINE", "POWER MOTOR", "WINDOWS OPEN"]
    if has_auto_domain and any(k in low for k in ("voice", "command", "assistant")):
        return "AI VOICE CONTROL FLOW", ["VOICE MIC", "AI PARSER", "CAR SYSTEM", "INSTANT ACTION"]
    if any(k in low for k in ("adas", "radar", "lane assist", "auto brake")):
        return "ADAS SAFETY PIPELINE", ["ROAD SENSORS", "ADAS AI", "RISK DETECT", "AUTO ASSIST"]
    if any(k in low for k in ("touchscreen", "navigation", "infotainment", "dashboard")):
        return "SMART SCREEN HUB", ["TOUCH INPUT", "SMART OS", "NAV & MEDIA", "ALL IN ONE"]
    if any(k in low for k in ("payment", "invest", "loan", "bank", "roi", "profit", "price")):
        return "SMART VALUE FLOW", ["SMART INPUT", "VERIFIED PLAN", "AUTO GROWTH", "REAL RETURN"]
    if any(k in low for k in ("app", "website", "online", "apply", "portal", "service", "form")):
        return "DIGITAL PROCESS FLOW", ["USER INPUT", "SMART PORTAL", "FAST VERIFY", "COMPLETED"]
    return "HOW IT WORKS", ["CORE IDEA", "SMART PROCESS", "KEY EXECUTION", "REAL RESULT"]


def strip_leaked_skill_names(text: str) -> str:
    """Remove leaked internal skill names (e.g. 'STEP DECK', 'SWISS GRID') and dangling connectors."""
    raw = str(text or "").strip()
    if not raw:
        return ""
    cleaned = _LEAKED_SKILL_LABEL_RE.sub("", raw)
    cleaned = re.sub(r"\s{2,}", " ", cleaned).strip(" :-–—|,.;")
    words = cleaned.split()
    while len(words) > 2 and words[-1].lower().strip(".,;:-!?") in _DANGLING_TRAILING_WORDS:
        words.pop()
    return " ".join(words).strip()


_GENERIC_CUTOUT_PLACEHOLDERS = frozenset(
    {
        "KEY POINT",
        "KEY INSIGHT",
        "HIGHLIGHT",
        "SETUP",
        "COMPLETE",
        "SETUP COMPLETE",
        "DEMO",
        "STEP",
        "INTRO",
        "SUMMARY",
        "INFO",
        "DETAILS",
        "FEATURE",
        "FEATURES",
        "MAIN POINT",
        "IMPORTANT",
        "TITLE",
        "SHOW",
        "BRAND VS GROWTH",
        "AI PIPELINE ACTIVE",
        "LIVE SYSTEM FLOW",
        "KEY CONTRAST",
    }
)


def _is_fullscreen_opaque_ae(ev: CompositionEvent) -> bool:
    if ev.effect_id in (
        "ae_kinetic_title_slate",
        "ae_editorial_quote_card",
        "ae_step_timeline_card",
        "ae_split_stat_board",
    ):
        return True
    if ev.effect_id == "ae_signal_flow_diagram":
        return str((ev.parameters or {}).get("layout", "hud_overlay")).strip().lower() == "fullscreen"
    return False


def detect_live_product_demo_windows(
    visual_analysis: VisualAnalysisDocument | None,
    *,
    min_demo_sec: float = 1.6,
) -> list[tuple[float, float]]:
    """Detect continuous on-camera product/screen demo spans (no speaker face visible for >= `min_demo_sec`)."""
    if visual_analysis is None or not visual_analysis.frames:
        return []
    frames = sorted(visual_analysis.frames, key=lambda f: f.timestamp_sec)
    step = 1.0 / max(0.5, float(visual_analysis.sample_fps or 1.0))
    windows: list[tuple[float, float]] = []
    span_start: float | None = None
    last_no_face_t = 0.0

    for fr in frames:
        has_face = bool(fr.face_box_norm and len(fr.face_box_norm) == 4)
        if not has_face:
            if span_start is None:
                span_start = float(fr.timestamp_sec)
            last_no_face_t = float(fr.timestamp_sec)
        else:
            if span_start is not None:
                span_end = last_no_face_t + step * 0.5
                if span_end - span_start >= min_demo_sec:
                    windows.append((round(span_start, 3), round(span_end, 3)))
                span_start = None
    if span_start is not None:
        span_end = min(float(visual_analysis.duration_sec or last_no_face_t + step), last_no_face_t + step * 0.5)
        if span_end - span_start >= min_demo_sec:
            windows.append((round(span_start, 3), round(span_end, 3)))
    return windows


def protect_live_product_demo_windows(
    events: list[CompositionEvent],
    visual_analysis: VisualAnalysisDocument | None,
    registry: EffectRegistry,
    *,
    stitched_transcript: TranscriptDocument | None = None,
) -> list[CompositionEvent]:
    """Never cover live product/screen demos with fake B-roll or opaque full-screen cards; trim lingering HUDs."""
    demo_windows = detect_live_product_demo_windows(visual_analysis)
    if not demo_windows:
        return events

    pill_pool = [
        sid
        for sid in ("rough_circle_highlight", "rough_marker_underline", "check_badge_stamp")
        if registry.get(sid) is not None
    ]

    # Detect visual state transitions inside live demos (e.g. touchscreen returning to App Library)
    demo_cut_times: list[float] = []
    if visual_analysis and len(visual_analysis.frames) >= 2:
        frs = sorted(visual_analysis.frames, key=lambda f: f.timestamp_sec)
        for idx_f in range(1, len(frs)):
            prev_f, cur_f = frs[idx_f - 1], frs[idx_f]
            if prev_f.face_box_norm is None and cur_f.face_box_norm is None:
                prev_cols = set(prev_f.dominant_colors[:2])
                cur_cols = set(cur_f.dominant_colors[:2])
                if float(cur_f.motion_energy or 0.0) >= 0.36 or (prev_cols and cur_cols and not (prev_cols & cur_cols)):
                    demo_cut_times.append(float(cur_f.timestamp_sec))

    def _spoken_short_label(ev: CompositionEvent) -> str:
        from app.core.render_primitives import clip_text_words

        p = ev.parameters or {}
        raw = str(p.get("headline") or p.get("title") or p.get("text") or "").strip()
        if raw and len(raw.split()) <= 4:
            return clip_text_words(raw.upper(), 26)
        if stitched_transcript:
            parts: list[str] = []
            for cl in stitched_transcript.clips:
                for seg in cl.translated_segments or []:
                    if seg.end_sec >= ev.start_sec - 0.3 and seg.start_sec <= ev.end_sec + 0.3:
                        t_s = str(seg.english_text or getattr(seg, "text", "") or "").strip()
                        if t_s:
                            parts.append(t_s)
                if not parts and cl.words:
                    w_txt = " ".join(
                        w.text for w in cl.words if w.end_sec >= ev.start_sec - 0.3 and w.start_sec <= ev.end_sec + 0.3
                    ).strip()
                    if w_txt:
                        parts.append(w_txt)
            if parts:
                blob = " ".join(parts)
                cleaned = re.sub(
                    r"^(?:for example|hey\s+[a-z0-9]+|now|then|so|next)[,:\s]+",
                    "",
                    blob,
                    flags=re.IGNORECASE,
                ).strip()
                words = [w.strip(",.?!;:") for w in cleaned.split() if len(w.strip(",.?!;:")) >= 2]
                if words:
                    return clip_text_words(" ".join(words[:3]).upper(), 26)
        kw = str(p.get("search_keywords") or p.get("kicker") or "LIVE DEMO").strip()
        return clip_text_words(" ".join(kw.split()[:3]).upper(), 26) or "LIVE DEMO"

    def _overlap_demo(ev: CompositionEvent) -> tuple[float, float] | None:
        ev_dur = max(0.01, ev.end_sec - ev.start_sec)
        for ds, de in demo_windows:
            ov = min(ev.end_sec, de) - max(ev.start_sec, ds)
            if ov >= 0.45 or (ov / ev_dur) >= 0.40:
                return (ds, de)
        return None

    out: list[CompositionEvent] = []
    rot = 0
    for ev in events:
        if ev.track in ("captions", "audio_fx"):
            out.append(ev)
            continue
        matched_demo = _overlap_demo(ev)
        if matched_demo is None:
            out.append(ev)
            continue

        ds, de = matched_demo
        # 1. Keep `ae_signal_flow_diagram` HUD overlays, but trim them cleanly if the screen cuts away!
        if ev.effect_id == "ae_signal_flow_diagram":
            p = dict(ev.parameters or {})
            if str(p.get("layout") or "hud_overlay").lower() != "hud_overlay":
                p["layout"] = "hud_overlay"
                ev = ev.model_copy(
                    update={
                        "position": EventPosition(anchor="top_band", x_norm=0.5, y_norm=0.14),
                        "parameters": p,
                    }
                )
            new_end = min(ev.end_sec, de)
            for ct in demo_cut_times:
                if ev.start_sec + 2.2 <= ct < new_end - 0.25:
                    new_end = ct - 0.10
                    break
            if new_end - ev.start_sec >= 1.2:
                ev = ev.model_copy(update={"end_sec": round(new_end, 3)})
            out.append(ev)
            continue

        # 2. Block fake AI B-roll cutaways AND opaque full-screen cards from hiding the real live demo!
        is_broll = ev.track == "b_roll" and ev.effect_id != "split_broll_header"
        is_opaque_full = _is_fullscreen_opaque_ae(ev)
        if (is_broll or is_opaque_full) and pill_pool:
            lbl = _spoken_short_label(ev)
            sid = pill_pool[rot % len(pill_pool)]
            rot += 1
            clean_p = registry.sanitize_event_parameters(sid, {"text": lbl, "headline": lbl})
            out.append(
                ev.model_copy(
                    update={
                        "effect_id": sid,
                        "track": "motion_graphics",
                        "position": EventPosition(anchor="top_band", x_norm=0.5, y_norm=0.13),
                        "parameters": clean_p,
                    }
                )
            )
            continue

        out.append(ev)
    return out


def enforce_speaker_visibility_breathing(
    events: list[CompositionEvent],
    registry: EffectRegistry,
    *,
    min_opening_speaker_sec: float = 2.2,
    min_speaker_breathe_gap_sec: float = 1.8,
) -> list[CompositionEvent]:
    """Keep the human speaker visible on frame 1 AND prevent 5-10s back-to-back walls of opaque full-screen cards."""
    pill_pool = [
        sid
        for sid in ("rough_circle_highlight", "rough_marker_underline", "check_badge_stamp")
        if registry.get(sid) is not None
    ]
    if not pill_pool:
        return events

    def _convert_to_top_pill(ev: CompositionEvent, rot_i: int) -> CompositionEvent:
        from app.core.render_primitives import clip_text_words

        p = ev.parameters or {}
        raw = str(p.get("headline") or p.get("title") or p.get("text") or p.get("kicker") or "KEY POINT").strip()
        words = [w for w in raw.split() if w][:4]
        short_lbl = clip_text_words(" ".join(words).upper(), 28) or "KEY POINT"
        sid = pill_pool[rot_i % len(pill_pool)]
        clean_p = registry.sanitize_event_parameters(sid, {"text": short_lbl, "headline": short_lbl})
        return ev.model_copy(
            update={
                "effect_id": sid,
                "track": "motion_graphics",
                "position": EventPosition(anchor="top_band", x_norm=0.5, y_norm=0.14),
                "parameters": clean_p,
            }
        )

    ordered = sorted(range(len(events)), key=lambda i: (events[i].start_sec, events[i].end_sec))
    out = list(events)
    last_fullscreen_end = -10.0
    rot = 0

    for i in ordered:
        ev = out[i]
        is_broll = ev.track == "b_roll" and ev.effect_id != "split_broll_header"
        is_ae_full = _is_fullscreen_opaque_ae(ev)
        if not is_broll and not is_ae_full:
            continue

        if is_ae_full and (
            ev.start_sec < min_opening_speaker_sec or (ev.start_sec - last_fullscreen_end) < min_speaker_breathe_gap_sec
        ):
            out[i] = _convert_to_top_pill(ev, rot)
            rot += 1
        else:
            last_fullscreen_end = max(last_fullscreen_end, float(ev.end_sec))
    return out


def merge_consecutive_signal_flow_events(
    events: list[CompositionEvent],
    *,
    max_gap_sec: float = 2.8,
) -> list[CompositionEvent]:
    """Merge back-to-back `ae_signal_flow_diagram` HUDs covering the same demo into one smooth continuous animation."""
    if len(events) < 2:
        return events

    def _domain_tag(ev: CompositionEvent) -> str:
        p = ev.parameters or {}
        blob = f"{p.get('headline', '')} {' '.join(str(x) for x in (p.get('nodes') or []))}".lower()
        if any(k in blob for k in ("window", "glass", "door", "sunroof")):
            return "window"
        if any(k in blob for k in ("adas", "radar", "lane", "brake", "safety")):
            return "adas"
        if any(k in blob for k in ("ac", "climate", "cool", "air", "temp", "voice", "command")):
            return "voice_ac"
        if any(k in blob for k in ("screen", "touch", "map", "nav", "infotainment")):
            return "screen"
        return "generic"

    flows = sorted(
        [(idx, ev) for idx, ev in enumerate(events) if ev.effect_id == "ae_signal_flow_diagram"],
        key=lambda pair: pair[1].start_sec,
    )
    if len(flows) < 2:
        return events

    drop_idxs: set[int] = set()
    replaced: dict[int, CompositionEvent] = {}
    prev_idx, prev_ev = flows[0]
    for cur_idx, cur_ev in flows[1:]:
        p_layout = str((prev_ev.parameters or {}).get("layout") or "hud_overlay").lower()
        c_layout = str((cur_ev.parameters or {}).get("layout") or "hud_overlay").lower()
        gap = float(cur_ev.start_sec) - float(prev_ev.end_sec)
        if p_layout == c_layout and gap <= max_gap_sec and _domain_tag(prev_ev) == _domain_tag(cur_ev):
            # Keep the richer node list (usually the later/longer live-demo spec) over the combined window!
            prev_nodes = (prev_ev.parameters or {}).get("nodes") or []
            cur_nodes = (cur_ev.parameters or {}).get("nodes") or []
            best_params = (
                dict(cur_ev.parameters or {}) if len(cur_nodes) >= len(prev_nodes) else dict(prev_ev.parameters or {})
            )
            merged = prev_ev.model_copy(
                update={
                    "end_sec": max(prev_ev.end_sec, cur_ev.end_sec),
                    "parameters": best_params,
                }
            )
            replaced[prev_idx] = merged
            drop_idxs.add(cur_idx)
            prev_ev = merged
        else:
            prev_idx, prev_ev = cur_idx, cur_ev

    if not drop_idxs:
        return events
    return [replaced.get(i, ev) for i, ev in enumerate(events) if i not in drop_idxs]


def ensure_punchy_opening_hook(events: list[CompositionEvent], duration_sec: float) -> list[CompositionEvent]:
    """Prevent a bare 0-2.5s opening: if the first visual graphic starts at 0.9s-3.5s, pull it to 0.15s."""
    vis_tracks = {"motion_graphics", "b_roll", "3d_objects", "behind_subject"}
    vis = [
        (i, ev)
        for i, ev in enumerate(events)
        if ev.track in vis_tracks and ev.effect_id not in _ZOOM_EFFECT_IDS and "cta" not in ev.effect_id.lower()
    ]
    if not vis:
        return events
    vis.sort(key=lambda pair: pair[1].start_sec)
    first_i, first_ev = vis[0]
    if 0.9 <= first_ev.start_sec <= 3.5:
        new_start = 0.15
        new_end = round(min(duration_sec, max(first_ev.end_sec, new_start + 2.8), new_start + 4.4), 3)
        out = list(events)
        out[first_i] = first_ev.model_copy(update={"start_sec": new_start, "end_sec": new_end})
        return out
    return events


def sanitize_camera_zoom_events(
    events: list[CompositionEvent],
    *,
    visual_analysis: VisualAnalysisDocument | None,
    width: int,
    height: int,
    subtitles_enabled: bool = True,
) -> list[CompositionEvent]:
    """Prevent stacked zooms and drop/re-anchor any zoom that pushes the speaker's face into subtitles or text."""
    is_portrait = height > width

    # Collect occupied windows of non-zoom visual cards/overlays so zooms never clash with text or B-roll
    visual_windows = [
        (ev.start_sec, ev.end_sec)
        for ev in events
        if ev.track in ("motion_graphics", "3d_objects", "b_roll", "behind_subject")
    ]

    all_face_boxes = [
        fr.face_box_norm
        for fr in (visual_analysis.frames if visual_analysis and visual_analysis.frames else [])
        if fr.face_box_norm and len(fr.face_box_norm) == 4
    ]

    def _face_box_for_window(t0: float, t1: float) -> list[float] | None:
        if visual_analysis and visual_analysis.frames:
            win_boxes = [
                fr.face_box_norm
                for fr in visual_analysis.frames
                if fr.face_box_norm and len(fr.face_box_norm) == 4 and (t0 - 0.5) <= fr.timestamp_sec <= (t1 + 0.5)
            ]
            boxes = win_boxes or all_face_boxes
            if boxes:
                return [float(median(b[i] for b in boxes)) for i in range(4)]
        return None

    accepted_zoom_windows: list[tuple[float, float]] = []
    out: list[CompositionEvent] = []

    for ev in sorted(events, key=lambda e: (e.start_sec, e.event_id)):
        if ev.effect_id not in _ZOOM_EFFECT_IDS:
            out.append(ev)
            continue

        # Always drop abrupt mid-clip kinetic zoom punches
        if ev.effect_id == "kinetic_zoom_punch":
            continue

        # Never stack or back-to-back chain two camera zooms (min 1.5s breathing room)
        if any(
            min(ev.end_sec + 1.5, z_end) > max(ev.start_sec - 1.5, z_start) for z_start, z_end in accepted_zoom_windows
        ):
            continue

        # Never zoom while an overlay card, B-roll, or behind-head graphic is active
        if any(min(ev.end_sec, v_end) - max(ev.start_sec, v_start) > 0.15 for v_start, v_end in visual_windows):
            continue

        params = dict(ev.parameters or {})
        scale_key = "scale_to" if "scale_to" in params else ("max_scale" if "max_scale" in params else "scale_to")
        raw_scale = float(params.get(scale_key) or 1.10)
        fbox = _face_box_for_window(ev.start_sec, ev.end_sec)

        if fbox is not None:
            _fx, fy, _fw, fh = fbox
            chin_y = fy + 1.04 * fh
            head_y = fy
            if is_portrait:
                sub_ceiling = 0.63 if subtitles_enabled else 0.78
                # Speaker already sits close to the portrait subtitle band -> ANY zoom pushes chin into subtitles!
                if chin_y >= sub_ceiling - 0.015:
                    continue
                safe_scale = round(min(max(1.03, raw_scale), 1.07), 3)
                # Anchor below chin so zoom pulls head slightly UP instead of shoving face down into subtitles
                safe_focal_y = round(max(0.58, min(0.74, chin_y + 0.04)), 3)
                chin_after = safe_focal_y + (chin_y - safe_focal_y) * safe_scale
                head_after = safe_focal_y + (head_y - safe_focal_y) * safe_scale
                if chin_after >= sub_ceiling or head_after <= 0.07:
                    continue
            else:
                sub_ceiling = 0.74 if subtitles_enabled else 0.85
                if chin_y >= sub_ceiling - 0.015:
                    continue
                safe_scale = round(min(max(1.03, raw_scale), 1.09), 3)
                safe_focal_y = round(max(0.50, min(0.72, chin_y + 0.02)), 3)
                chin_after = safe_focal_y + (chin_y - safe_focal_y) * safe_scale
                head_after = safe_focal_y + (head_y - safe_focal_y) * safe_scale
                if chin_after >= sub_ceiling or head_after <= 0.05:
                    continue
            params[scale_key] = safe_scale
            params["focal_y"] = safe_focal_y
        else:
            # No face telemetry available: stay conservative and NEVER use focal_y=0.38 on portrait
            safe_scale = round(min(max(1.03, raw_scale), 1.06 if is_portrait else 1.08), 3)
            params[scale_key] = safe_scale
            params["focal_y"] = 0.58 if is_portrait else 0.50

        accepted_zoom_windows.append((ev.start_sec, ev.end_sec))
        out.append(ev.model_copy(update={"parameters": params}))

    return sorted(out, key=lambda e: (e.start_sec, e.event_id))


def generate_composition(
    *,
    project_id: str,
    master_cut_version: int,
    a_roll_path: Path,
    storyboard: StoryboardDocument,
    storyboard_version: int,
    stitched_transcript: TranscriptDocument,
    registry: EffectRegistry,
    visual_analysis: VisualAnalysisDocument | None = None,
    target_resolution: Resolution | None = None,
    style_profile: str = "auto",
    media_pool: dict | None = None,
    project_raw_dir: Path | None = None,
    broll_cache_dir: Path | None = None,
    composition_version: int = 1,
    subtitles_enabled: bool = True,
    subtitle_mode: str = "english_clause",
    editing_intensity: str = "medium",
    visual_style_mode: str = "ai_all_combined",
    learned_preferences_prompt: str = "",
    working_folder: Path | None = None,
    broll_folder: Path | None = None,
    comedy_memes_folder: Path | None = None,
    faces_folder: Path | None = None,
    allow_paid_ai_broll: bool | None = None,
    enable_veo_broll: bool = False,
    enable_story_breather_pauses: bool = False,
    enable_split_screen_hook: bool = False,
    enable_follow_cta: bool | None = None,
    follow_handle: str = "",
    subtitle_style_override: str = "auto",
    video_title: str = "",
    brand_profile_id: str | None = None,
    color_palette_id: str = "auto",
    round_palette_counts: dict[str, int] | None = None,
    round_skill_counts: dict[str, int] | None = None,
    round_broll_usage: dict[str, int] | None = None,
    project_brief: dict[str, str] | None = None,
    cold_viewer_context: dict[str, Any] | None = None,
    provider: AIProvider | None = None,
    max_registry_retries: int = 3,
) -> CompositionDocument:
    """Turn an approved StoryboardDocument + Tier-2 Effect Manifests into a validated CompositionDocument."""
    settings = get_settings()
    ai = provider or get_ai_provider()
    stitched_transcript = ensure_stitched_clause_translations(stitched_transcript, provider=ai)
    system_prompt = PROMPT_PATH.read_text(encoding="utf-8")

    probe = probe_media(a_roll_path)
    duration = probe.duration_sec
    resolution = target_resolution or Resolution(width=probe.width or 1920, height=probe.height or 1080)
    fps = int(round(probe.fps or 30))
    orientation = "portrait_9_16" if resolution.height > resolution.width else "landscape_16_9"
    video_palette = sample_video_master_palette(a_roll_path)

    # Auto-select Video Theme Pack (fonts, highlight colors, B-roll art direction) from transcript & topic
    tr_blob_parts = []
    for cl in stitched_transcript.clips:
        if cl.english_translation:
            tr_blob_parts.append(cl.english_translation)
        elif cl.words:
            tr_blob_parts.append(" ".join(w.text for w in cl.words[:160]))
    explicit_tid = (
        visual_style_mode
        if visual_style_mode
        in ("eclipse_poster", "agency_pro", "lightbox_editorial", "vlog_cinematic", "amethyst_glass", "gym_hype")
        else None
    )
    theme_pack = detect_video_theme_pack(
        " ".join(tr_blob_parts),
        title=video_title,
        style_profile=style_profile,
        explicit_theme_id=explicit_tid,
    )

    from app.services.skill_diversity_engine import (
        build_params_for_diverse_skill,
        classify_video_genre,
        filter_and_upgrade_events_for_genre_and_coherence,
        is_event_opaque_fullscreen,
        select_diverse_non_matting_skill_deck,
    )

    genre_profile = classify_video_genre(
        " ".join(tr_blob_parts),
        video_title=video_title,
        project_brief=project_brief,
    )
    diverse_non_matting_deck = select_diverse_non_matting_skill_deck(
        registry,
        genre_profile,
        round_skill_counts=round_skill_counts,
        max_deck_size=18,
    )
    # Never inject fake AI-generated strangers into personal family birthday/event vlogs!
    eff_allow_paid_ai_broll = (
        False if not genre_profile.allow_ai_generated_people_broll else allow_paid_ai_broll
    )

    # Select ONE cohesive Top-40 ColorHunt palette for the entire video (max 2 videos/round in Auto mode!)
    from app.core.color_palettes import select_studio_palette

    chosen_studio_palette = select_studio_palette(
        requested_palette_id=color_palette_id,
        theme_id=theme_pack.theme_id,
        visual_style_mode=visual_style_mode,
        round_usage_counts=round_palette_counts,
        max_per_round=2,
        record_usage=True,
    )

    # Measure foreground (face/hair/body) vs background separation clarity:
    # When hair/head/chair blends into the wall, AVOID messy cutouts and switch to After Effects full-screen motion!
    from app.core.adaptive_style_engine import (
        assess_subject_background_separation,
        assess_window_matting_safety,
    )

    sep_check = assess_subject_background_separation(a_roll_path, visual_analysis)

    # Select a fresh Per-Video Aesthetic DNA World (banning recently used aesthetics so every edit looks distinct!)
    from app.services.hybrid_creative_copilot import (
        build_aesthetic_dna_prompt_block,
        curate_creative_tier2_deck_with_local_llm,
        format_compact_storyboard_for_director,
        format_compact_transcript_for_director,
        record_aesthetic_dna_usage,
        refine_composition_with_local_gpu_llm,
        repair_composition_validation_errors_locally,
        select_fresh_aesthetic_dna,
    )

    aesthetic_dna, banned_recent_dna = select_fresh_aesthetic_dna(
        project_id=project_id,
        genre=genre_profile.genre,
        video_title=video_title,
        transcript_excerpt=" ".join(tr_blob_parts)[:240],
    )
    aesthetic_dna_prompt_block = build_aesthetic_dna_prompt_block(
        aesthetic_dna,
        banned_recent_dna,
        registry=registry,
    )
    if aesthetic_dna_prompt_block:
        learned_preferences_prompt = (
            f"{learned_preferences_prompt}\n\n{aesthetic_dna_prompt_block}".strip()
            if learned_preferences_prompt
            else aesthetic_dna_prompt_block
        )

    learned_ids = [m.id for m in registry.list_effects() if m.id.startswith(("learned_", "trend_"))]
    nextgen_gpu_ids = [
        eid
        for eid in ("liquid_glass_morph", "kinetic_depth_prism", "reel_kinetic_collage")
        if registry.get(eid) is not None
    ]
    learned_ids = list(dict.fromkeys([*learned_ids, *nextgen_gpu_ids]))
    ae_ids = [m.id for m in registry.list_effects() if m.id.startswith("ae_")]
    ghost_ids = [m.id for m in registry.list_effects() if m.id.startswith("ge_")]
    eclipse_ids = [m.id for m in registry.list_effects() if m.id.startswith("ec_")]
    agency_ids = [m.id for m in registry.list_effects() if m.id.startswith("ag_")]
    lightbox_ids = [m.id for m in registry.list_effects() if m.id.startswith("lb_")]
    vlog_ids = [m.id for m in registry.list_effects() if m.id.startswith("vl_")]
    amethyst_ids = [m.id for m in registry.list_effects() if m.id.startswith("am_")]
    gym_ids = [m.id for m in registry.list_effects() if m.id.startswith("gy_")]
    simple_ids = [
        "dynamic_captions",
        "b_roll_overlay",
        "big_number_pop",
        "simple_good_bad_pill",
        "vs_split_pill",
        "rough_circle_highlight",
        "rough_marker_underline",
        "simple_step_badge",
        "colorful_meter_bar",
        "donut_ring_stat",
        "arrow_change_badge",
        "scene_mood_aura",
        "glass_lower_third",
        "ge_clean_os",
        "ge_swiss_grid",
        "ge_caption_news",
        "ge_step_deck",
        "ge_data_story",
        "ge_whiteboard",
    ]
    fancy_ids = [
        "dynamic_captions",
        "b_roll_overlay",
        *learned_ids,
        *agency_ids,
        *eclipse_ids,
        *lightbox_ids,
        *vlog_ids,
        *amethyst_ids,
        *gym_ids,
        *ghost_ids,
        "glass_lower_third",
        "split_showcase_list",
        "neon_repo_list_card",
        "animated_architecture_diagram",
        "tegaki_handwriting_note",
        "product_launch_cta",
        "donut_ring_stat",
        "colorful_meter_bar",
        "scene_mood_aura",
        "vs_split_pill",
        "big_number_pop",
    ]
    eclipse_mode_ids = [
        "dynamic_captions",
        *eclipse_ids,
        "b_roll_overlay",
        "ge_kinetic_doc",
        "ge_swiss_grid",
    ]
    agency_mode_ids = [
        "dynamic_captions",
        *agency_ids,
        "b_roll_overlay",
        "ge_clean_os",
        "ge_product_page",
    ]
    lightbox_mode_ids = [
        "dynamic_captions",
        *lightbox_ids,
        "b_roll_overlay",
        "ge_clean_os",
        "ge_swiss_grid",
    ]
    vlog_mode_ids = [
        "dynamic_captions",
        *vlog_ids,
        "b_roll_overlay",
        "ge_editorial_card",
        "ge_kinetic_doc",
    ]
    amethyst_mode_ids = [
        "dynamic_captions",
        *amethyst_ids,
        "b_roll_overlay",
        "ge_clean_os",
    ]
    gym_mode_ids = [
        "dynamic_captions",
        *gym_ids,
        "vl_silhouette_flash",
        "vl_whip_blur_cut",
        "b_roll_overlay",
    ]
    all_reg_ids = [m.id for m in registry.list_effects()]
    from app.core.auto_sfx_planner import (
        AVAILABLE_SFX_IDS,
        BEHIND_SUBJECT_SKILL_IDS,
        auto_populate_composition_sfx,
        choose_auto_music_bed,
        extract_audio_dynamics_summary,
    )

    all_combined_ids = [
        "dynamic_captions",
        "b_roll_overlay",
        *([sid for sid in BEHIND_SUBJECT_SKILL_IDS if sid in all_reg_ids] if sep_check.matting_clean else []),
        *diverse_non_matting_deck,
        *learned_ids,
        *[sid for sid in all_reg_ids if sid not in genre_profile.banned_effect_ids],
    ]
    if visual_style_mode == "ai_all_combined":
        candidate_ids: list[str] = list(dict.fromkeys(all_combined_ids))
    elif visual_style_mode == "eclipse_poster":
        candidate_ids = list(eclipse_mode_ids)
    elif visual_style_mode == "agency_pro":
        candidate_ids = list(agency_mode_ids)
    elif visual_style_mode == "lightbox_editorial":
        candidate_ids = list(lightbox_mode_ids)
    elif visual_style_mode == "vlog_cinematic":
        candidate_ids = list(vlog_mode_ids)
    elif visual_style_mode == "amethyst_glass":
        candidate_ids = list(amethyst_mode_ids)
    elif visual_style_mode == "gym_hype":
        candidate_ids = list(gym_mode_ids)
    elif visual_style_mode == "fancy_colorful":
        candidate_ids = list(fancy_ids)
    else:
        candidate_ids = list(simple_ids)
    for beat in storyboard.beats:
        for pe in beat.planned_effects:
            candidate_ids.append(pe.effect_id)
    # Detect speech-silence & live product/screen demo gaps (>=1.5s) so Gemini fills them contextually!
    silence_demo_gaps = detect_speech_silence_gaps(
        stitched_transcript,
        duration,
        visual_analysis=visual_analysis,
        min_gap_sec=1.5,
    )
    if silence_demo_gaps and registry.get("ae_signal_flow_diagram") and "ae_signal_flow_diagram" not in candidate_ids:
        candidate_ids.insert(0, "ae_signal_flow_diagram")

    # Apply 15-video rotation & permanent user blacklist so motion graphics never stay repetitive!
    from app.services.brand_profiles import rotate_candidate_effects

    candidate_ids = rotate_candidate_effects(candidate_ids, all_reg_ids, brand_id=brand_profile_id)
    if silence_demo_gaps and registry.get("ae_signal_flow_diagram") and "ae_signal_flow_diagram" not in candidate_ids:
        candidate_ids.insert(0, "ae_signal_flow_diagram")

    # True Two-Tier Scoping + Local GPU Pass 1 ($0): curate a crisp 26-effect Tier-2 deck instead of
    # dumping all 174 full schemas (~66k tokens -> ~6k tokens) while preserving 100% of Storyboard effects!
    tier2_scoped_ids, local_curator_meta = curate_creative_tier2_deck_with_local_llm(
        registry=registry,
        storyboard=storyboard,
        dna=aesthetic_dna,
        candidate_pool_ids=candidate_ids,
        diverse_non_matting_deck=diverse_non_matting_deck,
        learned_and_trend_ids=learned_ids,
        matting_clean=sep_check.matting_clean,
        behind_subject_ids=[sid for sid in BEHIND_SUBJECT_SKILL_IDS if sid in all_reg_ids],
        needs_signal_flow=bool(silence_demo_gaps),
        video_title=video_title,
        transcript_excerpt=" ".join(tr_blob_parts)[:360],
        max_tier2_effects=26,
    )
    tier2_manifests = [m.model_dump(mode="json") for m in registry.get_tier2_manifests(tier2_scoped_ids)]
    pool_items = (media_pool or {}).get("items", []) if isinstance(media_pool, dict) else []
    audio_dynamics = extract_audio_dynamics_summary(a_roll_path, duration_sec=duration)
    face_frames = sum(1 for fr in (visual_analysis.frames if visual_analysis else []) if fr.face_box_norm)
    total_va_frames = max(1, len(visual_analysis.frames)) if visual_analysis else 1
    face_presence_ratio = round(face_frames / float(total_va_frames), 3)

    # Identify on-screen speaker(s) from Faces Folder (`Person_Name__Business_Vertical.jpg`) for B-roll & lower-thirds!
    matched_speakers = []
    if faces_folder and faces_folder.is_dir():
        try:
            from app.services.face_library import identify_speakers_in_video

            matched_speakers = identify_speakers_in_video(a_roll_path, faces_folder)
        except Exception:  # noqa: BLE001
            matched_speakers = []
    speaker_face_ids = {sp.face_id for sp in matched_speakers}
    speaker_people_labels = [sp.display_label for sp in matched_speakers if sp.is_named]

    from app.services.folder_vault import list_real_story_broll_catalog, search_vault_montage_clips

    _target_aspect = "9:16" if orientation == "portrait" else ("1:1" if orientation == "square" else "16:9")
    existing_ai_broll_catalog = list_saved_ai_broll_catalog(
        broll_folder=broll_folder,
        working_folder=working_folder,
        aspect=_target_aspect,
        max_items=24,
    )
    real_camera_broll_catalog = list_real_story_broll_catalog(
        working_folder=working_folder,
        broll_folder=broll_folder,
        max_items=24,
    )

    payload = {
        "project_id": project_id,
        "master_cut_version": master_cut_version,
        "storyboard_version": storyboard_version,
        "identified_onscreen_speakers": [
            {"name": sp.person_name, "business_vertical": sp.business_vertical}
            for sp in matched_speakers
            if sp.is_named
        ],
        "style_profile": style_profile,
        "editing_intensity": editing_intensity,
        "visual_style_mode": visual_style_mode,
        "subtitle_mode": subtitle_mode,
        "orientation": orientation,
        "duration_sec": duration,
        "fps": fps,
        "resolution": resolution.model_dump(),
        "subtitles_enabled": subtitles_enabled,
        "audio_dynamics": audio_dynamics,
        "visual_face_presence_ratio": face_presence_ratio,
        "subject_background_separation": {
            "matting_clean": sep_check.matting_clean,
            "separation_score": sep_check.separation_score,
            "reason": sep_check.reason,
        },
        "preferred_behind_subject_skills": (
            [sid for sid in BEHIND_SUBJECT_SKILL_IDS if sid in candidate_ids] if sep_check.matting_clean else []
        ),
        "preferred_ae_fullscreen_skills": ae_ids if not sep_check.matting_clean else [],
        "silence_and_demo_gaps": silence_demo_gaps,
        "available_sfx_ids": list(AVAILABLE_SFX_IDS),
        "video_color_signature": {
            "primary_pop_hex": video_palette["hex"],
            "secondary_accent_hex": video_palette["secondary_hex"],
        },
        "media_pool": {"items": pool_items},
        "real_camera_broll_catalog": real_camera_broll_catalog,
        "existing_ai_broll_catalog": existing_ai_broll_catalog,
        "storyboard": format_compact_storyboard_for_director(storyboard),
        "stitched_transcript": format_compact_transcript_for_director(stitched_transcript),
        "tier2_manifests": tier2_manifests,
    }

    intensity_note = {
        "low": "LOW EDITING INTENSITY: Keep timeline clean & minimal (1 graphic every ~8s).",
        "medium": (
            "MEDIUM / COMMERCIAL AGENCY EDITING INTENSITY: Materialize EVERY storyboard beat's planned effects "
            "at crisp agency commercial cadence (~1 visual beat, behind-head graphic, kinetic title, or B-roll "
            "every 2.2-3.2s; NEVER leave more than 3.5s of bare talking head!)."
        ),
        "high": (
            "HIGH / VIRAL AGENCY EDITING INTENSITY: Materialize ALL storyboard planned effects PLUS dynamic camera "
            "zooms, behind-head badges/counters, & punchy commercial graphics every 1.8-2.6s across the full video!"
        ),
    }.get(editing_intensity, "")
    if visual_style_mode == "ai_all_combined":
        if sep_check.matting_clean:
            sep_guidance = (
                "IMPORTANT — USE FACE & BACKGROUND SEPARATION OFTEN: The speaker cleanly separates from the wall "
                f"(score={sep_check.separation_score:.2f}), so use `behind_subject` depth-separated skills "
                "(`ag_behind_head_badges`, `ag_bg_swap_price_counters`, `ag_curved_halo_text`, "
                "`ag_behind_head_google`, `lb_behind_head_word_tiles`, `ec_behind_head_disc`, "
                "`vl_gold_place_title`, `am_behind_head_glass`, `gy_slit_red_title`, `gy_clone_rise_split`) AND "
                "punchy commercial beats (`ag_hero_kinetic_text`, `ae_kinetic_title_slate`, "
                "`ae_split_stat_board`, `ag_phone_pov_zoom`, `lb_receipt_printer`) on ~55-65% of speaker beats!"
            )
        else:
            _deck_csv = ", ".join(f"`{sid}`" for sid in diverse_non_matting_deck[:14])
            sep_guidance = (
                f"CRITICAL — LOW FOREGROUND/BACKGROUND SEPARATION DETECTED ({sep_check.reason}): "
                "DO NOT USE ANY behind-the-head or subject-cutout skills (`behind_subject` track, `ag_behind_head_*`, "
                "`ec_behind_head_*`, `am_behind_head_*`, `lb_behind_head_*`, `vl_gold_place_title`, "
                "`gy_slit_red_title`, `gy_bw_plate_flicker`, `behind_subject_*`) because hair/body/chair will create "
                "messy cutouts! INSTEAD, rotate across THIS video's curated multi-suite non-matting skill deck "
                f"({_deck_csv}) — NEVER repeat the same white quote box or generic 'HOW IT WORKS' flowchart! "
                "Set `\"split_50_50\": true` on opaque cards whenever the speaker, child, family, or product "
                "should remain visible in the bottom/side 50% pane!"
            )
        style_note = (
            "AI ALL-COMBINED SMART POOL (DEFAULT — Genre-Aware Multi-Suite Selection + 50/50 Split-Screen): "
            f"{genre_profile.style_directive} "
            "You have access to EVERY installed suite (`ge_*`, `lb_*`, `ec_*`, `am_*`, `vl_*`, `ag_*`, `3d_*`, "
            "`ae_*`, `learned_*`, and core plugins). Rotate visually DISTINCT skills from this video's curated "
            f"fresh deck ({', '.join(diverse_non_matting_deck[:12])}) so every video in a batch looks unique! "
            "Analyze BOTH the visual framing/mood AND `audio_dynamics` to pick the best skill per beat. "
            f"{sep_guidance} Always pair major visual beats with a crisp synced SFX from `available_sfx_ids`."
        )
    elif visual_style_mode == "agency_pro":
        style_note = (
            "COMMERCIAL AGENCY PRO STYLE (Yuva FX Flagship Ad Look — Filmic Color Grade, Glowing Red & Amber): "
            "Alternate sculptural chest-band kinetic hero words (`ag_hero_kinetic_text`), behind-the-head visuals "
            "(`ag_behind_head_badges`, `ag_behind_head_google`, `ag_bg_swap_price_counters`, `ag_curved_halo_text`), "
            "POV smartphone zoom (`ag_phone_pov_zoom`), and full-screen explainers (`ag_radial_wheel_explainer`) "
            "every ~1.8-2.5s! Close the final 2.8-3.5s with `ag_branded_outro_card` and use literal Agency Foley "
            "SFX (`agency_ui_pop`, `agency_keyboard_type`, `agency_counter_ticks`, `agency_cash_snap`, "
            "`agency_whoosh_zoom`) over `agency_groove_bed`."
        )
    elif visual_style_mode == "eclipse_poster":
        style_note = (
            "ECLIPSE MOVING POSTERS STYLE (Black, Warm White/Grey & Crimson Red #d30d0f): "
            "Alternate real-color speaker behind-head scenes (`ec_behind_head_disc`, `ec_idea_bulb`) with "
            "high-contrast minimalist moving posters (`ec_poster_light`, `ec_poster_dark`, `ec_pie_timer`, "
            "`ec_3d_polyhedron`, `ec_marquee_scroll`, `ec_tv_eye_screen`, `ec_watch_hands`, `ec_slabs_reveal`, "
            "`ec_wheel_fan`, `ec_lamp_reveal`), and close the final 2.5-3.5s with `ec_red_eclipse`. "
            "Keep small_line + big_line crisp (1-3 lowercase words each) and use Eclipse SFX (`eclipse_whoosh`, "
            "`eclipse_thump`, `eclipse_bulb`, `eclipse_ticks`, `eclipse_boom`)."
        )
    elif visual_style_mode == "lightbox_editorial":
        style_note = (
            "LIGHTBOX EDITORIAL STYLE (Warm Paper #f2f2f2, Instrument Serif Italic, Glass & Signal Red #f0352b): "
            "Alternate behind-the-head staggered word tiles (`lb_behind_head_word_tiles`), Figma-style blue selection "
            "drag boxes (`lb_selection_drag_box`), frosted glass edge cards (`lb_glass_edge_card`), thermal receipt "
            "printer rolls (`lb_receipt_printer`), metallic chrome stopwatch timers (`lb_chrome_stopwatch`), cutout "
            "video-filled serif words (`lb_cutout_video_word`), and circle-wipe reveals (`lb_circle_wipe_split`). "
            "Use tactile Lightbox Foley SFX (`lb_paper`, `lb_pen`, `lb_label`, `lb_card`)."
        )
    elif visual_style_mode == "vlog_cinematic":
        style_note = (
            "VLOG EDITS CINEMATIC STYLE (Warm Violet/Amber Film LUT, Bodoni Moda Gold #f6b808 & Beat-Cut Rhythm): "
            "Open or mark chapters with typed monospace openers (`vl_typed_opener`) and gold Bodoni serif place "
            "titles (`vl_gold_place_title`), punctuate highlights with silhouette flash transitions "
            "(`vl_silhouette_flash`), translucent camcorder REC HUD (`vl_camcorder_rec`), tilted 3-card cascading "
            "PiP tiles (`vl_tile_cascade_pip`), and whip-pan motion blur cuts (`vl_whip_blur_cut`). "
            "Use real author-recorded Vlog Foley SFX (`vl_shutter_1`, `vl_flash`, `vl_glitch`, `vl_whip`, "
            "`vl_sub`, `vl_tick`, `vl_beep`)."
        )
    elif visual_style_mode == "amethyst_glass":
        style_note = (
            "AMETHYST GLASS STYLE (Pastel Lavender Posters, Condensed Bodoni Italic Violet & 3D Cycles Glass): "
            "Alternate real-color speaker behind-head lavender scenes (`am_behind_head_glass`) with 3D glass "
            "turntable posters (`am_glass_turntable_poster`), royal violet 3D stage reveals (`am_violet_stage`), "
            "exploded 3D glass stacks (`am_exploded_glass_stack`), violet hero silhouette rows "
            "(`am_hero_silhouette_row`), walking crowd perspectives (`am_walking_crowd_path`), anti-gravity glass "
            "collages/strikes (`am_antigravity_float_strike`), and glass cursor ripples (`am_cursor_click_ripple`). "
            "Use airy Amethyst SFX (`am_air_bloom`, `am_shimmer`, `am_boom`, `am_pop`) over `amethyst_ambient_bed`."
        )
    elif visual_style_mode == "gym_hype":
        style_note = (
            "GYM / HYPE EDITS STYLE (Teal-Green Crushed Blacks, Warm Skin Key, B&W Flicker & Crimson Anton): "
            "Open hooks with expanding slit red Anton titles (`gy_slit_red_title`), keep speaker full-color in front "
            "of flickering B&W plates (`gy_bw_plate_flicker`, `gy_sweep_bw_bands`, `gy_side_panels_outro`), "
            "punctuate drops with rise/clone splits (`gy_clone_rise_split`), 4-step white flash wipes "
            "(`gy_stepped_white_wipe`), white border punches (`gy_border_punch_focus`), and glowing silhouette "
            "flashes (`vl_silhouette_flash`). Use crisp shutter/static SFX (`gy_static`, `vl_shutter_1`, `vl_flash`)."
        )
    elif visual_style_mode == "fancy_colorful":
        style_note = (
            "FANCY & COLORFUL STYLE: Use vibrant multi-color palettes (`auto_rainbow` / `scene_adaptive`) "
            "and rich editorial/glass/neon presets!"
        )
    else:
        style_note = "SIMPLE & CLEAN STYLE: Use clean 1-3 word badges/pills and crisp readable styling."
    silence_gap_note = (
        "\n- SILENCE / LIVE DEMO GAP INTELLIGENCE: Check `silence_and_demo_gaps`! During ANY detected gap where "
        "`gap_kind == 'live_product_or_screen_demo'` (e.g. a car screen responding to a voice command, app demo, "
        "or hands showing a feature), DO NOT cover the live footage with B-roll or opaque full-screen cards! "
        "Instead place `ae_signal_flow_diagram` with `layout: 'hud_overlay'` visualizing the exact invisible chain "
        "(e.g. `['VOICE MIC', 'AI ENGINE', 'CAR SYSTEM', 'AC TURNED ON']`), a voice popup, or a crisp top-band pill "
        "(`ALL WINDOWS`), and end it as soon as the demo finishes. Conversely, during ON-CAMERA TALKING-HEAD feature "
        "explanations (when the speaker is visible describing a tangible feature like voice dashboard, touchscreen "
        "navigation, vehicle exterior, showroom, or ADAS), SHOW don't just label: include 2-4 crisp brand-accurate "
        "`b_roll_overlay` cutaways (avoiding warped micro-actions like close-up rolling door windows)."
        if silence_demo_gaps
        else (
            "\n- SHOW, DON'T JUST LABEL (B-ROLL DISCIPLINE): During ON-CAMERA talking-head feature explanations "
            "(voice dashboard, touchscreen navigation, vehicle exterior, showroom, product demo), include 2-4 crisp "
            "brand-accurate `b_roll_overlay` cutaways instead of leaving long talking-head stretches with tiny pills "
            "only. NEVER place `b_roll_overlay` or opaque full-screen cards over live on-camera product/screen demos "
            "(use non-blocking top HUDs/pills there instead), and avoid AI-distortion-prone mechanical micro-actions "
            "like close-up rolling car door windows."
        )
    )
    existing_broll_note = (
        "\n- REUSE EXISTING AI B-ROLL LIBRARY FIRST (₹0 & CONSISTENT QUALITY): Check `existing_ai_broll_catalog`! "
        "Whenever a saved AI video or AI image already matches a spoken sentence or visual concept in this video "
        "(especially across variations of the same shoot), REUSE it by setting "
        '`"reuse_library_file": "<exact file_name>"` inside that `b_roll` event\'s `parameters` (and matching '
        "`ai_prompt`) rather than inventing a brand-new unrelated visual metaphor! Never reuse the same file twice "
        "inside the SAME video."
        if existing_ai_broll_catalog
        else ""
    )
    max_story_breathers = 2 if duration <= 75.0 else 4
    story_breather_note = (
        f"\n- STORY-BREATHING REAL B-ROLL PAUSES ENABLED (MAX {max_story_breathers} IN THIS VIDEO): "
        "Check `real_camera_broll_catalog`! At emotional storytelling payoffs, celebrations, welcomes/arrivals, "
        "hugs, laughing reactions, cake cutting, waving hello, or real live demos, you MAY place 1 to "
        f"{max_story_breathers} Story-Breathing B-Roll Pause(s) (`b_roll_overlay` with "
        '`"clip_category": "story_breather"`, `"insert_mode": "cutaway_insert_pause_aroll"`, length `2.0-3.5s`) '
        "strictly at a clean sentence boundary so the voice pauses while real camera footage (1 hero clip or a "
        "2-3 shot micro-montage) plays with natural sound + music swell! STRICT RULE: ONLY use moments that "
        "match REAL clips in `real_camera_broll_catalog` — NEVER use AI images or AI videos for story breathers."
        if (enable_story_breather_pauses and real_camera_broll_catalog)
        else ""
    )
    pref_txt = f"\nLEARNED USER PREFERENCES:\n{learned_preferences_prompt}\n" if learned_preferences_prompt else ""

    base_prompt = (
        "Watch the stitched A-roll video and convert the approved StoryboardDocument into a complete, "
        "strictly schema-valid CompositionDocument using ONLY the provided Tier-2 Effect Manifests.\n"
        f"- {intensity_note}\n"
        f"- {style_note}{silence_gap_note}{existing_broll_note}{story_breather_note}{pref_txt}\n\n"
        f"```json\n{json.dumps(payload, ensure_ascii=False, separators=(',', ':'))}\n```"
    )

    with api_cost_context(project_id, "creative_director"):
        handle = ai.upload_media(a_roll_path, mime_type="video/mp4")
        last_errors: list[str] = []
        prompt_now = base_prompt

        try:
            for attempt in range(1, max_registry_retries + 1):
                comp = ai.generate_structured(
                    system_prompt=system_prompt,
                    user_prompt=prompt_now,
                    response_model=CompositionDocument,
                    model=settings.gemini_model_creative_director,
                    media=[handle],
                )
                comp = comp.model_copy(
                    update={
                        "project_id": project_id,
                        "composition_version": composition_version,
                        "master_cut_version": master_cut_version,
                        "storyboard_version": storyboard_version,
                        "fps": fps,
                        "resolution": resolution,
                    }
                )
                # Apply deterministic spatial & conflict solver
                solved = solve_composition_placement(comp, registry, visual_analysis)

                # Bind concrete User B-roll / project-folder B-roll / deeply researched AI B-roll clips
                # & sanitize all on-screen text parameters to clean English / Thanglish keywords!
                import tempfile

                import cv2

                # Build English word lookup so graphics snap directly onto the pronounced word timestamp!
                from app.core.caption_curator import build_english_subtitle_pages

                en_pages = build_english_subtitle_pages(stitched_transcript, min_words=3, max_words=7)
                en_words_flat = [wd for pg in en_pages for wd in pg["words"]]

                bound_events = []
                last_graphic_end = -99.0
                if editing_intensity == "high":
                    min_graphic_gap = 0.4
                    max_graphics = max(12, int(duration // 1.4))
                elif editing_intensity == "medium":
                    min_graphic_gap = 1.6 if duration >= 12.0 else 1.0
                    max_graphics = max(6, int(duration // 2.8))
                else:
                    min_graphic_gap = 7.0 if duration >= 15.0 else 3.0
                    max_graphics = max(2, int(duration // 8.5))
                kept_graphics = 0

                # Pin any CTA ("FOLLOW FOR MORE", product_launch_cta, subscribe_bell) strictly to final 4-5s!
                _CTA_IDS = {"product_launch_cta", "subscribe_bell", "follow_cta", "ge_cta_card"}
                augmented_events: list[CompositionEvent] = []
                for ev_raw in solved.events:
                    raw_text_blob = " ".join(
                        str(ev_raw.parameters.get(k) or "") for k in ("button_text", "headline", "title", "text")
                    ).upper()
                    is_cta_ev = ev_raw.effect_id in _CTA_IDS or any(
                        kw in raw_text_blob for kw in ("FOLLOW FOR MORE", "SUBSCRIBE NOW", "LINK IN BIO")
                    )
                    if is_cta_ev and duration >= 10.0 and ev_raw.start_sec < duration - 6.0:
                        cta_s = round(max(0.0, duration - 4.8), 3)
                        cta_e = min(round(duration, 3), round(max(cta_s + 1.2, duration - 0.15), 3))
                        ev_raw = ev_raw.model_copy(update={"start_sec": cta_s, "end_sec": cta_e})
                    augmented_events.append(ev_raw)
                if editing_intensity in ("medium", "high"):
                    from app.services.storyboard_agent import _populate_preview_params

                    _COMPACT_FALLBACK_ROTATION = (
                        [
                            "lb_behind_head_word_tiles",
                            "ag_behind_head_badges",
                            "am_glass_turntable_poster",
                            "ec_behind_head_disc",
                            "lb_glass_edge_card",
                            "vl_gold_place_title",
                            "ag_hero_kinetic_text",
                            "am_behind_head_glass",
                            "gy_slit_red_title",
                            "ag_curved_halo_text",
                            "lb_chrome_stopwatch",
                            "ag_bg_swap_price_counters",
                        ]
                        if visual_style_mode == "ai_all_combined"
                        else (
                            [
                                "ag_hero_kinetic_text",
                                "ag_behind_head_badges",
                                "ag_phone_pov_zoom",
                                "ag_behind_head_google",
                                "ag_radial_wheel_explainer",
                                "ag_bg_swap_price_counters",
                                "ag_curved_halo_text",
                            ]
                            if visual_style_mode == "agency_pro"
                            else (
                                [
                                    "ec_behind_head_disc",
                                    "ec_poster_light",
                                    "ec_poster_dark",
                                    "ec_idea_bulb",
                                    "ec_pie_timer",
                                    "ec_3d_polyhedron",
                                    "ec_marquee_scroll",
                                    "ec_tv_eye_screen",
                                    "ec_watch_hands",
                                    "ec_slabs_reveal",
                                    "ec_wheel_fan",
                                    "ec_lamp_reveal",
                                ]
                                if visual_style_mode == "eclipse_poster"
                                else (
                                    [
                                        "lb_behind_head_word_tiles",
                                        "lb_glass_edge_card",
                                        "lb_selection_drag_box",
                                        "lb_receipt_printer",
                                        "lb_chrome_stopwatch",
                                        "lb_cutout_video_word",
                                        "lb_circle_wipe_split",
                                    ]
                                    if visual_style_mode == "lightbox_editorial"
                                    else (
                                        [
                                            "vl_typed_opener",
                                            "vl_gold_place_title",
                                            "vl_camcorder_rec",
                                            "vl_tile_cascade_pip",
                                            "vl_silhouette_flash",
                                            "vl_whip_blur_cut",
                                        ]
                                        if visual_style_mode == "vlog_cinematic"
                                        else (
                                            [
                                                "am_glass_turntable_poster",
                                                "am_behind_head_glass",
                                                "am_violet_stage",
                                                "am_exploded_glass_stack",
                                                "am_hero_silhouette_row",
                                                "am_cursor_click_ripple",
                                                "am_antigravity_float_strike",
                                                "am_walking_crowd_path",
                                            ]
                                            if visual_style_mode == "amethyst_glass"
                                            else (
                                                [
                                                    "gy_slit_red_title",
                                                    "gy_bw_plate_flicker",
                                                    "gy_sweep_bw_bands",
                                                    "gy_clone_rise_split",
                                                    "gy_side_panels_outro",
                                                    "gy_stepped_white_wipe",
                                                    "gy_border_punch_focus",
                                                ]
                                                if visual_style_mode == "gym_hype"
                                                else [
                                                    "ge_clean_os",
                                                    "ge_caption_news",
                                                    "ge_swiss_grid",
                                                    "ge_step_deck",
                                                    "ge_result_card",
                                                    "glass_lower_third",
                                                    "simple_step_badge",
                                                ]
                                            )
                                        )
                                    )
                                )
                            )
                        )
                    )
                    _LIST_HEAVY_IDS = {
                        "neon_repo_list_card",
                        "split_showcase_list",
                        "check_list",
                        "glass_checklist_card",
                        "tier_list",
                        "timeline_roadmap",
                    }
                    last_filled_eid = ""

                    for sb_idx, sb_beat in enumerate(storyboard.beats):
                        if sb_beat.start_sec >= duration - 0.25:
                            continue
                        b_start = round(max(0.0, sb_beat.start_sec), 3)
                        b_end = round(min(duration, max(b_start + 0.8, sb_beat.end_sec)), 3)
                        if b_end <= b_start + 0.5:
                            continue
                        has_overlap = any(
                            ev_x.track in ("motion_graphics", "3d_objects", "b_roll", "video_fx", "behind_subject")
                            and ev_x.end_sec > b_start + 0.25
                            and ev_x.start_sec < b_end - 0.25
                            for ev_x in augmented_events
                        )
                        if not has_overlap and sb_beat.planned_effects:
                            pe0 = sb_beat.planned_effects[0]
                            chosen_eid = pe0.effect_id
                            reg_pe = registry.get(chosen_eid)
                            if reg_pe and (b_end - b_start) >= reg_pe.manifest.constraints.min_duration_sec:
                                def_p = _populate_preview_params(
                                    registry.apply_parameter_defaults(chosen_eid, {}),
                                    pe0,
                                    sb_beat,
                                )
                                # Avoid list cards without >=2 spoken items, zoom fillers on portrait talking-heads,
                                # and never repeat back-to-back!
                                has_nearby_zoom = chosen_eid in _ZOOM_EFFECT_IDS and (
                                    resolution.height > resolution.width
                                    or any(
                                        ev_x.effect_id in _ZOOM_EFFECT_IDS
                                        and ev_x.end_sec > b_start - 2.0
                                        and ev_x.start_sec < b_end + 2.0
                                        for ev_x in augmented_events
                                    )
                                )
                                # Check immediately preceding visual event so we NEVER repeat a skill back-to-back!
                                prev_visual_eids = [
                                    ev_x.effect_id
                                    for ev_x in sorted(augmented_events, key=lambda x: x.end_sec)
                                    if ev_x.track not in ("captions", "audio_fx") and ev_x.end_sec <= b_start + 0.35
                                ]
                                prev_eid = prev_visual_eids[-1] if prev_visual_eids else last_filled_eid
                                needs_swap = (
                                    has_nearby_zoom
                                    or (
                                        chosen_eid in _LIST_HEAVY_IDS
                                        and len(def_p.get("items") or def_p.get("steps") or []) < 2
                                    )
                                    or (chosen_eid in (last_filled_eid, prev_eid) and chosen_eid != "b_roll_overlay")
                                )
                                if needs_swap:
                                    for alt_eid in _COMPACT_FALLBACK_ROTATION:
                                        if alt_eid not in (last_filled_eid, prev_eid) and registry.get(alt_eid):
                                            chosen_eid = alt_eid
                                            reg_pe = registry.get(chosen_eid)
                                            def_p = _populate_preview_params(
                                                registry.apply_parameter_defaults(chosen_eid, {}),
                                                pe0,
                                                sb_beat,
                                            )
                                            break
                                if reg_pe:
                                    max_d = reg_pe.manifest.constraints.max_duration_sec
                                    eff_end = round(min(b_end, b_start + max_d), 3)
                                    last_filled_eid = chosen_eid
                                    augmented_events.append(
                                        CompositionEvent(
                                            event_id=f"evt_sb_fill_{sb_idx + 1:02d}",
                                            effect_id=chosen_eid,
                                            track=reg_pe.manifest.default_track,
                                            start_sec=b_start,
                                            end_sec=eff_end,
                                            position=EventPosition(anchor="top_band", x_norm=0.5, y_norm=0.16),
                                            parameters=def_p,
                                            justification=f"Storyboard {sb_beat.beat_id} ({editing_intensity})",
                                        )
                                    )
                    # Ensure long Reels (>=18s) never lack B-roll cutaways when AI/Storyboard skipped them!
                    existing_brolls = [e for e in augmented_events if e.track == "b_roll"]
                    if duration >= 18.0 and len(existing_brolls) < 2 and registry.get("b_roll_overlay"):
                        for frac_idx, frac in enumerate((0.28, 0.62), start=1):
                            b_s = round(duration * frac, 3)
                            b_e = round(min(duration - 5.2, b_s + 2.8), 3)
                            if b_e - b_s < 1.8:
                                continue
                            has_br_ov = any(
                                e.track == "b_roll" and e.end_sec > b_s - 2.0 and e.start_sec < b_e + 2.0
                                for e in augmented_events
                            )
                            if has_br_ov:
                                continue
                            near_sb = next(
                                (sb for sb in storyboard.beats if sb.start_sec <= b_s <= sb.end_sec),
                                None,
                            )
                            topic_txt = sanitize_onscreen_text(
                                (near_sb.english_summary if near_sb else "") or "modern lifestyle close up",
                                max_words=8,
                            )
                            augmented_events.append(
                                CompositionEvent(
                                    event_id=f"evt_auto_broll_{frac_idx:02d}",
                                    effect_id="b_roll_overlay",
                                    track="b_roll",
                                    start_sec=b_s,
                                    end_sec=b_e,
                                    position=EventPosition(anchor="full_frame", x_norm=0.5, y_norm=0.5),
                                    parameters={
                                        "search_keywords": topic_txt,
                                        "ai_prompt": (
                                            f"Photorealistic cinematic 9:16 B-roll depicting: {topic_txt}. "
                                            "Rich editorial lighting, shallow depth of field, zero text or watermarks."
                                        ),
                                        "art_style": "photorealistic",
                                    },
                                    justification="Auto pattern-interrupt B-roll (Vault or paid Gemini Image API).",
                                )
                            )
                    augmented_events.sort(key=lambda e: e.start_sec)

                is_rich_style = visual_style_mode != "simple_clean"
                default_pal = "auto_rainbow" if is_rich_style else "scene_adaptive"
                max_lbl_words = 5 if is_rich_style else 3

                scratch_broll = broll_cache_dir or a_roll_path.parent
                scratch_broll.mkdir(parents=True, exist_ok=True)
                # Never pick the A-roll itself as B-roll, never pick auto-segregated clips extracted from
                # THIS exact source video, and never repeat the same B-roll clip twice in one video!
                excluded_broll_paths: set[str] = {str(a_roll_path.resolve())}
                _src_slugs: set[str] = set()
                for _raw_nm in (video_title or "", a_roll_path.stem):
                    _slug = re.sub(r"[^a-z0-9]+", "_", str(_raw_nm).lower()).strip("_")
                    if _slug and len(_slug) >= 2:
                        _src_slugs.add(_slug)
                if working_folder is not None and working_folder.is_dir():
                    try:
                        vt_low = (video_title or "").strip().lower()
                        for wf_f in working_folder.iterdir():
                            if not wf_f.is_file():
                                continue
                            wf_stem_low = wf_f.stem.lower()
                            wf_slug = re.sub(r"[^a-z0-9]+", "_", wf_stem_low).strip("_")
                            if (vt_low and wf_stem_low == vt_low) or (wf_slug and wf_slug in _src_slugs):
                                excluded_broll_paths.add(str(wf_f.resolve()))
                    except Exception:  # noqa: BLE001
                        pass
                if broll_folder is not None and broll_folder.is_dir() and _src_slugs:
                    try:
                        for bf_f in broll_folder.iterdir():
                            if not bf_f.is_file():
                                continue
                            bf_low = bf_f.name.lower()
                            if any(bf_low.startswith(f"{sl}_broll_") for sl in _src_slugs):
                                excluded_broll_paths.add(str(bf_f.resolve()))
                    except Exception:  # noqa: BLE001
                        pass
                with tempfile.TemporaryDirectory(
                    prefix="broll_ref_",
                    dir=str(scratch_broll),
                    ignore_cleanup_errors=True,
                ) as ref_tmp:
                    ref_dir = Path(ref_tmp)
                    for ev in augmented_events:
                        if ev.track == "captions" and not subtitles_enabled:
                            continue

                        if ev.track in ("motion_graphics", "3d_objects"):
                            if kept_graphics >= max_graphics or (ev.start_sec - last_graphic_end) < min_graphic_gap:
                                continue

                        san_params = dict(ev.parameters)
                        if "palette" in san_params and san_params.get("palette") in (None, "", "auto_rainbow"):
                            san_params["palette"] = default_pal
                        if ev.track == "captions":
                            san_params["preset_style"] = (
                                "colorful_pop_pills"
                                if (
                                    visual_style_mode == "fancy_colorful"
                                    and san_params.get("preset_style") == "colorful_pop_pills"
                                )
                                else "broadcast_karaoke"
                            )
                            san_params["palette"] = "scene_adaptive"
                            if ev.effect_id == "dynamic_captions":
                                san_params["subtitle_mode"] = subtitle_mode

                        for str_k in (
                            "headline",
                            "title",
                            "text",
                            "subtitle",
                            "label",
                            "serif_keyword",
                            "highlight_line",
                            "button_text",
                            "root_label",
                            "left_branch",
                            "right_branch",
                            "left_label",
                            "right_label",
                            "message",
                        ):
                            if isinstance(san_params.get(str_k), str) and san_params[str_k].strip():
                                cleaned_v = (
                                    sanitize_onscreen_text(san_params[str_k], max_words=max_lbl_words).upper()
                                    if is_rich_style
                                    else simplify_for_five_year_old(san_params[str_k], max_words=3)
                                )
                                if cleaned_v:
                                    san_params[str_k] = cleaned_v
                        for list_k in ("items", "steps", "nodes"):
                            if isinstance(san_params.get(list_k), list):
                                san_params[list_k] = [
                                    (
                                        sanitize_onscreen_text(str(x), max_words=4).upper()
                                        if is_rich_style
                                        else simplify_for_five_year_old(str(x), max_words=3)
                                    )
                                    or str(x)
                                    for x in san_params[list_k][:5]
                                ]
                        # Sentiment Guard: NEVER put a red X (`bad`) badge on positive advice like "SOLVE PROBLEMS"!
                        if ev.effect_id == "simple_good_bad_pill":
                            pill_blob = " ".join(
                                str(san_params.get(k) or "") for k in ("label", "headline", "text", "title")
                            ).lower()
                            _neg_cues = (
                                "don't",
                                "dont",
                                "no ",
                                "avoid",
                                "never",
                                "mistake",
                                "duplicate",
                                "damage",
                                "bad",
                                "late",
                                "stop",
                                "wrong",
                                "risk",
                                "loss",
                                "fail",
                                "warning",
                                "myth",
                                "fake",
                                "harm",
                            )
                            has_neg = any(nc in pill_blob for nc in _neg_cues)
                            if not has_neg and (
                                san_params.get("sentiment") == "bad"
                                or san_params.get("variant") == "bad"
                                or san_params.get("is_good") is False
                            ):
                                if "sentiment" in san_params:
                                    san_params["sentiment"] = "good"
                                if "variant" in san_params:
                                    san_params["variant"] = "good"
                                if "is_good" in san_params:
                                    san_params["is_good"] = True

                        ev = ev.model_copy(update={"parameters": san_params})

                        # Snap motion-graphic start_sec directly to the pronounced topic keyword in the audio!
                        # Never pull a full-screen topic card backward into the PREVIOUS sentence!
                        if ev.track in ("motion_graphics", "3d_objects") and en_words_flat:
                            _generic_snap_words = {
                                "key",
                                "point",
                                "insight",
                                "pipeline",
                                "system",
                                "flow",
                                "card",
                                "demo",
                                "step",
                                "single",
                                "summary",
                                "info",
                                "live",
                                "smart",
                                "tech",
                                "feature",
                                "features",
                                "with",
                                "from",
                                "that",
                                "this",
                                "your",
                                "their",
                                "into",
                                "over",
                            }
                            kw_candidates = set()
                            for k_check in ("number", "stat_value", "headline", "title", "text", "label", "left_label"):
                                raw_v = str(san_params.get(k_check) or "")
                                for tok in raw_v.split():
                                    clean_t = re.sub(r"[^a-z0-9]", "", tok.lower())
                                    if (
                                        (len(clean_t) >= 3 or clean_t.isdigit())
                                        and clean_t not in _generic_snap_words
                                    ):
                                        kw_candidates.add(clean_t)
                            if kw_candidates:
                                is_topic_card = _is_fullscreen_opaque_ae(ev)
                                lookback_sec = 0.35 if is_topic_card else 1.4
                                lookahead_sec = 2.2 if is_topic_card else 1.5
                                near_words = [
                                    wd
                                    for wd in en_words_flat
                                    if (ev.start_sec - lookback_sec) <= wd["start_sec"] <= (ev.end_sec + lookahead_sec)
                                ]
                                for wd in near_words:
                                    wt = re.sub(r"[^a-z0-9]", "", str(wd["text"]).lower())
                                    if wt in kw_candidates:
                                        ev_dur = max(2.2, min(4.6, ev.end_sec - ev.start_sec))
                                        ns = round(max(0.0, float(wd["start_sec"]) - 0.08), 3)
                                        ne = round(min(duration, ns + ev_dur), 3)
                                        if ne - ns >= 1.2:
                                            ev = ev.model_copy(update={"start_sec": ns, "end_sec": ne})
                                        break

                        if ev.track in ("motion_graphics", "3d_objects"):
                            kept_graphics += 1
                            last_graphic_end = ev.end_sec

                        if ev.effect_id in ("b_roll_overlay", "split_broll_header") and not ev.parameters.get(
                            "resolved_path"
                        ):
                            kw = str(ev.parameters.get("search_keywords", "cinematic visual"))
                            # Pull researched `ai_image_prompt` from matching Storyboard beat if AI omitted `ai_prompt`
                            sb_prompt = ""
                            mid_sec = 0.5 * (ev.start_sec + ev.end_sec)
                            for sb_beat in storyboard.beats:
                                if sb_beat.start_sec - 0.5 <= mid_sec <= sb_beat.end_sec + 0.5:
                                    for pe in sb_beat.planned_effects:
                                        if pe.ai_image_prompt:
                                            sb_prompt = pe.ai_image_prompt
                                            break
                            ai_p = str(ev.parameters.get("ai_prompt") or "").strip() or sb_prompt or kw

                            # Only attach speaker reference frame for `lifestyle_vlog` personal shots;
                            # for explainer/topic videos, keep AI B-roll 100% focused on the researched domain subject!
                            ref_jpg: Path | None = None
                            if style_profile == "lifestyle_vlog":
                                try:
                                    cap = cv2.VideoCapture(str(a_roll_path))
                                    if cap.isOpened():
                                        cap.set(cv2.CAP_PROP_POS_MSEC, mid_sec * 1000.0)
                                        ok, frame = cap.read()
                                        cap.release()
                                        if ok and frame is not None:
                                            ref_jpg = ref_dir / f"ref_{ev.event_id}.jpg"
                                            cv2.imwrite(str(ref_jpg), frame, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
                                except Exception:  # noqa: BLE001
                                    ref_jpg = None

                            raw_cat = str(ev.parameters.get("clip_category") or "").strip().lower()
                            is_story_breather = bool(enable_story_breather_pauses and raw_cat == "story_breather")
                            story_breathers_used = sum(
                                1
                                for b_ev in bound_events
                                if b_ev.parameters.get("broll_source") == "vault_story_breather"
                            )
                            if is_story_breather:
                                # Strict Rule: Story-Breathing Pauses use REAL camera B-roll ONLY (NEVER AI!)
                                if story_breathers_used >= max_story_breathers:
                                    continue
                                req_pause_dur = max(1.8, min(3.8, float(ev.end_sec - ev.start_sec)))
                                want_montage = 3 if req_pause_dur >= 2.7 else 1
                                real_hits = search_vault_montage_clips(
                                    f"{kw} {ai_p}",
                                    working_folder=working_folder,
                                    broll_folder=broll_folder,
                                    active_speaker_face_ids=speaker_face_ids,
                                    active_speaker_people=speaker_people_labels,
                                    exclude_paths=excluded_broll_paths,
                                    round_broll_usage=round_broll_usage,
                                    max_clips=want_montage,
                                )
                                if not real_hits:
                                    # Zero matching real camera footage -> skip pause (never substitute AI!)
                                    continue
                                # Snap splice point to nearest clean sentence/clause boundary (+/- 0.65s)
                                splice_t = float(ev.start_sec)
                                if stitched_transcript:
                                    best_b_t: float | None = None
                                    best_b_dist = 0.65
                                    for _cl in stitched_transcript.clips:
                                        for _seg in _cl.translated_segments or []:
                                            d_end = abs(float(_seg.end_sec) - splice_t)
                                            if d_end < best_b_dist:
                                                best_b_dist = d_end
                                                best_b_t = float(_seg.end_sec)
                                    if best_b_t is not None and 0.8 <= best_b_t <= max(0.9, duration - 1.0):
                                        splice_t = round(best_b_t, 3)

                                per_shot_dur = round(
                                    max(0.95, min(req_pause_dur / float(len(real_hits)), 3.5)), 3
                                )
                                montage_specs: list[dict[str, Any]] = []
                                total_pause_dur = 0.0
                                for rh in real_hits:
                                    rh_path = Path(rh.file_path).resolve()
                                    excluded_broll_paths.add(str(rh_path))
                                    rh_st = max(0.0, float(rh.best_start_sec or 0.0))
                                    rh_avail = max(0.6, float(rh.duration_sec or per_shot_dur) - rh_st)
                                    shot_d = round(min(per_shot_dur, rh_avail), 3)
                                    aud_prof = str(rh.audio_profile or "silent").lower()
                                    shot_vol = (
                                        -8.0
                                        if (rh.has_audio and aud_prof in ("crowd_applause", "sfx_or_ambient", "music"))
                                        else -60.0
                                    )
                                    montage_specs.append(
                                        {
                                            "media_path": str(rh_path),
                                            "source_start_sec": rh_st,
                                            "duration_sec": shot_d,
                                            "audio_volume_db": shot_vol,
                                            "audio_profile": aud_prof,
                                        }
                                    )
                                    total_pause_dur += shot_d

                                first_m = montage_specs[0]
                                new_params = {
                                    **ev.parameters,
                                    "clip_category": "story_breather",
                                    "resolved_path": first_m["media_path"],
                                    "media_path": first_m["media_path"],
                                    "broll_source": "vault_story_breather",
                                    "broll_reused": False,
                                    "insert_mode": "cutaway_insert_pause_aroll",
                                    "broll_volume_db": float(first_m["audio_volume_db"]),
                                    "source_start_sec": float(first_m["source_start_sec"]),
                                    "montage_clips": montage_specs,
                                }
                                ev = ev.model_copy(
                                    update={
                                        "start_sec": splice_t,
                                        "end_sec": round(splice_t + max(1.2, total_pause_dur), 3),
                                        "parameters": new_params,
                                    }
                                )
                                bound_events.append(ev)
                                continue

                            # If story breathers are OFF, never allow a story_breather tag to pause A-roll!
                            if raw_cat == "story_breather" and not enable_story_breather_pauses:
                                ev = ev.model_copy(
                                    update={"parameters": {**ev.parameters, "insert_mode": "overlay_muted"}}
                                )

                            prefer_meme = (
                                raw_cat == "comedy_meme"
                                or (
                                    ev.parameters.get("insert_mode") == "cutaway_insert_pause_aroll"
                                    and raw_cat != "story_breather"
                                )
                                or any(
                                    tok in f"{kw} {ai_p}".lower()
                                    for tok in ("comedy", "meme", "funny", "vadivelu")
                                )
                            )
                            veo_budget_used = sum(
                                1
                                for b_ev in bound_events
                                if b_ev.parameters.get("broll_source") == "ai_veo_video"
                                and not b_ev.parameters.get("broll_reused")
                            )
                            # Extract the exact spoken transcript slice around this cutaway for cross-variation reuse!
                            _ev_spoken_parts: list[str] = []
                            for _cl in stitched_transcript.clips if stitched_transcript else []:
                                for _seg in _cl.translated_segments or []:
                                    if _seg.end_sec >= ev.start_sec - 0.8 and _seg.start_sec <= ev.end_sec + 0.8:
                                        _stxt = str(_seg.english_text or getattr(_seg, "text", "") or "").strip()
                                        if _stxt:
                                            _ev_spoken_parts.append(_stxt)
                                if not _ev_spoken_parts and _cl.words:
                                    _wtxt = " ".join(
                                        w.text
                                        for w in _cl.words
                                        if w.end_sec >= ev.start_sec - 0.8 and w.start_sec <= ev.end_sec + 0.8
                                    ).strip()
                                    if _wtxt:
                                        _ev_spoken_parts.append(_wtxt)
                            ev_spoken_transcript = " ".join(_ev_spoken_parts)[:240]
                            pref_lib_file = str(ev.parameters.get("reuse_library_file") or "").strip() or None

                            _brief_company = str((project_brief or {}).get("company_name") or "").strip()
                            _brief_vert = str((project_brief or {}).get("business_vertical") or "").strip()
                            _brand_ctx = " ".join(
                                [
                                    _brief_company,
                                    _brief_vert,
                                    str(video_title or ""),
                                    " ".join(
                                        str(seg.english_text or getattr(seg, "text", "") or "")
                                        for cl in (stitched_transcript.clips if stitched_transcript else [])
                                        for seg in (cl.translated_segments or [])[:8]
                                    )[:500]
                                    or " ".join(
                                        w.text
                                        for cl in (stitched_transcript.clips if stitched_transcript else [])
                                        for w in (cl.words or [])[:60]
                                    )[:500],
                                ]
                            ).strip()
                            _personal_fam_cues = (
                                "my baby",
                                "baby's",
                                "my daughter",
                                "my child",
                                "toddler",
                                "hanshika",
                                "hanvika",
                                "family",
                                "birthday",
                                "grandma",
                                "grandpa",
                                "my wife",
                                "my mom",
                                "my dad",
                                # Hindi & Hinglish personal family cues
                                "मेरा बच्चा",
                                "मेरी बेटी",
                                "मेरा बेटा",
                                "परिवार",
                                "जन्मदिन",
                                "बर्थडे",
                                "पापा",
                                "मम्मी",
                                "दादी",
                                "दादा",
                                "beti",
                                "beta",
                                "parivaar",
                                "janmadin",
                                "mummy",
                                "papa",
                                "dadi",
                                "dada",
                            )
                            _beat_is_personal_family = any(
                                cue in f"{kw} {ai_p} {ev_spoken_transcript}".lower() for cue in _personal_fam_cues
                            )
                            beat_allow_ai = eff_allow_paid_ai_broll and (not _beat_is_personal_family)
                            asset = resolve_broll_clip(
                                kw,
                                ai_prompt=ai_p,
                                art_style=str(ev.parameters.get("art_style", "photorealistic")),
                                user_broll_pool=pool_items,
                                project_raw_dir=project_raw_dir,
                                working_folder=working_folder,
                                broll_folder=broll_folder,
                                comedy_memes_folder=comedy_memes_folder,
                                prefer_comedy_meme=prefer_meme,
                                active_speaker_face_ids=speaker_face_ids,
                                active_speaker_people=speaker_people_labels,
                                cache_dir=broll_cache_dir,
                                reference_image_path=ref_jpg,
                                min_duration_sec=max(1.0, ev.end_sec - ev.start_sec),
                                width=resolution.width,
                                height=resolution.height,
                                allow_ai_generation=beat_allow_ai,
                                enable_veo_broll=bool(
                                    enable_veo_broll
                                    and genre_profile.allow_ai_generated_people_broll
                                    and veo_budget_used < 3
                                ),
                                theme_style_suffix=theme_pack.broll_style_suffix,
                                allow_procedural_fallback=False,
                                exclude_paths=excluded_broll_paths,
                                brand_context=_brand_ctx,
                                company_name=_brief_company,
                                spoken_transcript=ev_spoken_transcript,
                                preferred_library_file=pref_lib_file,
                                round_broll_usage=round_broll_usage,
                            )
                            if asset:
                                excluded_broll_paths.add(str(asset.path.resolve()))
                                if asset.image_path is not None:
                                    excluded_broll_paths.add(str(asset.image_path.resolve()))
                                eff_mode = str(ev.parameters.get("insert_mode") or asset.insert_mode or "overlay_muted")
                                new_params = {
                                    **ev.parameters,
                                    "resolved_path": str(asset.path),
                                    "media_path": str(asset.path),
                                    "broll_source": asset.source,
                                    "broll_reused": bool(asset.reused_from_library),
                                    "insert_mode": eff_mode,
                                    "broll_volume_db": float(ev.parameters.get("broll_volume_db", asset.volume_db)),
                                    "source_start_sec": float(
                                        ev.parameters.get("source_start_sec", asset.source_start_sec)
                                    ),
                                }
                                ev = ev.model_copy(update={"parameters": new_params})
                            else:
                                # No relevant B-roll matched -> skip cutaway to keep A-roll uninterrupted.
                                continue
                        bound_events.append(ev)

                # Remove jarring mid-video camera zoom punches on seated studio talking-heads
                bound_events = [e for e in bound_events if e.effect_id != "kinetic_zoom_punch"]

                # Optional 0-3s Split-Screen Hook Opener (like Video 2: top moving B-roll + title + red progress bar!)
                if (
                    enable_split_screen_hook
                    and duration >= 4.5
                    and not any(e.effect_id == "split_broll_header" and e.start_sec < 1.0 for e in bound_events)
                ):

                    def _is_raw_filename_like(txt: str) -> bool:
                        s = (txt or "").strip()
                        if not s:
                            return True
                        # Reject camera/copy filenames like "1203 (2)", "0042", "C0014", "MVI_0123", "clip_1"
                        alpha_chars = re.findall(r"[A-Za-z]", s)
                        if len(alpha_chars) < 3:
                            return True
                        if re.fullmatch(
                            r"(?:clip|vid|video|mov|img|cam|rec|file|copy|final|draft|mvi|dji|gx|c)[\s_\-#]*\d+(?:\s*\(\d+\))?",
                            s,
                            re.IGNORECASE,
                        ):
                            return True
                        return bool(
                            re.search(
                                r"(whatsapp|img[\s_\-]?\d|vid[\s_\-]?\d|mov[\s_\-]?\d|pxl[\s_\-]?\d|"
                                r"screen[\s_\-]?rec|dcim|20\d{2}[\s_\-]?\d{2}[\s_\-]?\d{2}|\b\d{2}\.\d{2}\.\d{2}\b|\(\d+\)\s*$)",
                                s,
                                re.IGNORECASE,
                            )
                        )

                    # NEVER leak raw camera/WhatsApp filenames into on-screen hook titles or B-roll search!
                    clean_topic = "" if _is_raw_filename_like(video_title) else video_title.strip()
                    sb_hook_kw = ""
                    sb_hook_sub = ""
                    for b_item in storyboard.beats[:3]:
                        b_summary = (
                            getattr(b_item, "english_summary", "")
                            or getattr(b_item, "caption_keywords", "")
                            or getattr(b_item, "creative_intent", "")
                        )
                        if not sb_hook_sub and b_summary:
                            cand_sub = sanitize_onscreen_text(b_summary, max_words=6)
                            if cand_sub and not _is_raw_filename_like(cand_sub):
                                sb_hook_sub = cand_sub
                        if not clean_topic and getattr(b_item, "caption_keywords", ""):
                            ck = sanitize_onscreen_text(b_item.caption_keywords, max_words=3)
                            if ck and not _is_raw_filename_like(ck):
                                clean_topic = ck
                        for pe in b_item.planned_effects:
                            if not sb_hook_kw and getattr(pe, "ai_image_prompt", ""):
                                sb_hook_kw = pe.ai_image_prompt
                            ost = str(getattr(pe, "on_screen_text", "") or "").strip()
                            if ost and not _is_raw_filename_like(ost) and not clean_topic:
                                clean_topic = sanitize_onscreen_text(ost, max_words=3)

                    opening_en = ""
                    if stitched_transcript.clips:
                        c0 = stitched_transcript.clips[0]
                        if c0.translated_segments:
                            opening_en = " ".join(
                                (sg.english_text or sg.text or "") for sg in c0.translated_segments[:2]
                            ).strip()
                        elif c0.english_translation:
                            opening_en = c0.english_translation[:140]
                        elif c0.words:
                            opening_en = " ".join(w.text for w in c0.words[:14])

                    if not clean_topic:
                        clean_topic = sanitize_onscreen_text(opening_en, max_words=3) or "MUST WATCH"
                    hook_title = (
                        sanitize_onscreen_text(clean_topic, max_words=3).upper().rstrip(",.;:-!? ") or "MUST WATCH"
                    )
                    hook_subtitle = sanitize_onscreen_text(
                        opening_en if opening_en else sb_hook_sub,
                        max_words=6,
                    ).rstrip(",;:- ")
                    if hook_subtitle.upper() == hook_title:
                        hook_subtitle = ""
                    hook_search = sb_hook_kw or f"{clean_topic} {opening_en[:80]}".strip() or "modern studio office"
                    hook_end = round(min(3.2, duration * 0.25), 3)
                    hook_asset = resolve_broll_clip(
                        hook_search[:100],
                        ai_prompt=f"cinematic establishing shot depicting {hook_search[:140]}",
                        user_broll_pool=pool_items,
                        project_raw_dir=project_raw_dir,
                        working_folder=working_folder,
                        broll_folder=broll_folder,
                        comedy_memes_folder=comedy_memes_folder,
                        cache_dir=broll_cache_dir,
                        min_duration_sec=hook_end,
                        width=max(2, resolution.width - (resolution.width % 2)),
                        height=max(2, int(resolution.height * 0.34) - (int(resolution.height * 0.34) % 2)),
                        allow_ai_generation=allow_paid_ai_broll,
                        enable_veo_broll=enable_veo_broll,
                        theme_style_suffix=theme_pack.broll_style_suffix,
                        allow_procedural_fallback=True,
                        brand_context=f"{video_title or ''} {opening_en[:300]}".strip(),
                        company_name=str((project_brief or {}).get("company_name") or "").strip(),
                        spoken_transcript=opening_en[:240],
                    )
                    if hook_asset:
                        # Avoid conflicting B-roll OR top-band motion graphics colliding with 0-3.2s split hook!
                        bound_events = [
                            e
                            for e in bound_events
                            if not (
                                e.track in ("b_roll", "motion_graphics", "behind_subject")
                                and e.start_sec < hook_end - 0.05
                            )
                        ]
                        bound_events.insert(
                            0,
                            CompositionEvent(
                                event_id="evt_split_screen_hook",
                                effect_id="split_broll_header",
                                track="b_roll",
                                start_sec=0.0,
                                end_sec=hook_end,
                                position=EventPosition(anchor="top_band", x_norm=0.5, y_norm=0.17),
                                parameters={
                                    "search_keywords": hook_search[:100],
                                    "headline": hook_title,
                                    "subtitle": hook_subtitle,
                                    "accent_color": theme_pack.hook_banner_accent_hex,
                                    "show_progress_bar": True,
                                    "light_leak_exit": theme_pack.transition_style == "light_leak_flash",
                                    "resolved_path": str(hook_asset.path),
                                },
                                justification="User-enabled 0-3s viral split-screen hook banner with real topic title.",
                            ),
                        )

                # Optional Animated `Follow -> Following` Compact Social CTA Pill (skipped on personal family vlogs!)
                if enable_follow_cta is False or not genre_profile.allow_social_cta:
                    bound_events = [e for e in bound_events if e.effect_id not in _CTA_IDS]
                elif enable_follow_cta is True and duration >= 4.0:
                    bound_events = [e for e in bound_events if e.effect_id not in _CTA_IDS]
                    cta_s = round(max(0.0, duration - 2.4), 3)
                    cta_e = round(min(duration, max(cta_s + 1.4, duration - 0.1)), 3)
                    # Trim or drop any motion graphic that would collide with the Follow CTA pill
                    trimmed_for_cta: list[CompositionEvent] = []
                    cta_cutoff = round(max(0.0, cta_s - 0.15), 3)
                    for ev_c in bound_events:
                        if (
                            ev_c.track in ("motion_graphics", "3d_objects", "behind_subject")
                            and ev_c.end_sec > cta_cutoff
                        ):
                            if cta_cutoff - ev_c.start_sec >= 0.85:
                                trimmed_for_cta.append(ev_c.model_copy(update={"end_sec": cta_cutoff}))
                            continue
                        trimmed_for_cta.append(ev_c)
                    bound_events = trimmed_for_cta
                    raw_handle = (
                        follow_handle.strip()
                        or (speaker_people_labels[0].split("—")[0].strip() if speaker_people_labels else "")
                        or (brand_profile_id or "")
                    )
                    if raw_handle:
                        slug_hdl = re.sub(r"[^a-zA-Z0-9._]+", "_", raw_handle.lower()).strip("_")
                        clean_handle = (
                            raw_handle if raw_handle.startswith("@") else (f"@{slug_hdl}" if slug_hdl else "")
                        )
                    else:
                        clean_handle = ""
                    bound_events.append(
                        CompositionEvent(
                            event_id="evt_social_follow_cta",
                            effect_id="product_launch_cta",
                            track="motion_graphics",
                            start_sec=cta_s,
                            end_sec=cta_e,
                            position=EventPosition(anchor="top_band", x_norm=0.5, y_norm=0.14),
                            parameters={
                                "button_text": "Follow",
                                "style_mode": "social_follow_pill",
                                "handle": clean_handle[:22],
                                "palette": "electric_cyan",
                            },
                            justification="User-enabled compact Follow -> Following CTA in face-safe upper zone.",
                        )
                    )

                # Signature Commercial Agency Pro Branded White Outro Card (ONLY when real brand contact exists!)
                if (
                    visual_style_mode == "agency_pro"
                    and genre_profile.allow_agency_outro
                    and duration >= 6.0
                    and registry.get("ag_branded_outro_card")
                    and not any(e.effect_id == "ag_branded_outro_card" for e in bound_events)
                ):
                    from app.services.brand_profiles import get_brand_profile

                    bp = get_brand_profile(brand_profile_id)
                    if bp and (bp.phone or bp.email or bp.website):
                        ag_end_s = round(max(0.0, duration - 2.8), 3)
                        ag_end_e = round(duration, 3)
                        bound_events = [
                            e
                            for e in bound_events
                            if not (e.track in ("b_roll", "behind_subject") and e.end_sec > ag_end_s + 0.1)
                        ]
                        bound_events.append(
                            CompositionEvent(
                                event_id="evt_agency_outro",
                                effect_id="ag_branded_outro_card",
                                track="motion_graphics",
                                start_sec=ag_end_s,
                                end_sec=ag_end_e,
                                position=EventPosition(anchor="center", x_norm=0.5, y_norm=0.5),
                                parameters={
                                    "brand_name": bp.name.upper(),
                                    "services": "VIDEO PRODUCTION|SOCIAL MEDIA|BRAND GROWTH",
                                    "phone": bp.phone or "",
                                    "email": bp.email or "",
                                    "website": bp.website or "",
                                    "tagline": bp.tagline or "",
                                    "accent_hex": "#E51A1A",
                                },
                                justification="Commercial Agency Pro branded closing card (verified brand info).",
                            )
                        )

                # Signature Eclipse Red Eclipse Finale on the final 2.8s when visual_style_mode == "eclipse_poster"
                if (
                    visual_style_mode == "eclipse_poster"
                    and duration >= 5.5
                    and registry.get("ec_red_eclipse")
                    and not any(e.effect_id == "ec_red_eclipse" for e in bound_events)
                ):
                    ec_end_s = round(max(0.0, duration - 2.8), 3)
                    ec_end_e = round(duration, 3)
                    bound_events = [
                        e
                        for e in bound_events
                        if not (e.track in ("b_roll", "behind_subject") and e.end_sec > ec_end_s + 0.1)
                    ]
                    bound_events.append(
                        CompositionEvent(
                            event_id="evt_eclipse_finale",
                            effect_id="ec_red_eclipse",
                            track="behind_subject",
                            start_sec=ec_end_s,
                            end_sec=ec_end_e,
                            position=EventPosition(anchor="center", x_norm=0.5, y_norm=0.5),
                            parameters={
                                "small_line": "",
                                "big_line": "",
                                "accent_hex": "#d30d0f",
                            },
                            justification="Signature Eclipse Red Eclipse solar corona closing beat.",
                        )
                    )

                # --- Cold-Viewer Story Context Header (0.0s - 5.2s, zero added runtime) ---
                # Auto-injected whenever the Short's AI-selected strategy uses a visual context banner
                # so first-time viewers understand WHO/WHERE/WHAT within 1 second without swiping away!
                if cold_viewer_context and registry.get("cold_viewer_context_banner") and duration >= 2.5:
                    cv_strategy = str(cold_viewer_context.get("context_strategy") or "native_clear").strip()
                    cv_loc = str(cold_viewer_context.get("opening_context_location") or "").strip()
                    cv_hl = str(cold_viewer_context.get("opening_context_headline") or "").strip()
                    cv_q = str(cold_viewer_context.get("opening_context_question") or "").strip()
                    cv_series = str(cold_viewer_context.get("series_label") or "").strip()
                    needs_banner = (
                        cv_strategy in ("context_banner_only", "anchor_plus_banner", "voiceover_bridge_plus_banner")
                        and bool(cv_hl or cv_q or cv_loc)
                    )
                    if needs_banner and not any(e.effect_id == "cold_viewer_context_banner" for e in bound_events):
                        banner_end = round(min(5.2, max(2.8, duration * 0.24)), 3)
                        # Push/trim any competing non-caption motion graphic during 0.0..banner_end so zero overlap!
                        deconflicted: list[CompositionEvent] = []
                        for ev_c in bound_events:
                            if ev_c.track in ("motion_graphics", "3d_objects") and ev_c.start_sec < banner_end - 0.15:
                                if ev_c.end_sec <= banner_end + 0.6:
                                    continue
                                ev_c = ev_c.model_copy(update={"start_sec": round(banner_end + 0.15, 3)})
                            deconflicted.append(ev_c)
                        bound_events = deconflicted
                        bound_events.insert(
                            0,
                            CompositionEvent(
                                event_id="evt_cold_viewer_context_banner",
                                effect_id="cold_viewer_context_banner",
                                track="motion_graphics",
                                start_sec=0.0,
                                end_sec=banner_end,
                                position=EventPosition(anchor="top_band", x_norm=0.5, y_norm=0.11),
                                parameters={
                                    "location_tag": cv_loc,
                                    "headline": cv_hl,
                                    "question": cv_q,
                                    "series_label": cv_series,
                                    "accent_color": studio_palette.accent_hex if studio_palette else "#f59e0b",
                                },
                                justification=(
                                    f"Cold-Viewer Clarity Header ({cv_strategy}): instant WHO/WHERE/WHAT context "
                                    "in 0.0s-5.2s with zero added duration."
                                ),
                            ),
                        )

                # Keep fullscreen B-roll clips crisp & uncluttered (no bulky text cards stacked over B-roll!)
                fs_broll_spans = [
                    (e.start_sec, e.end_sec)
                    for e in bound_events
                    if e.effect_id == "b_roll_overlay" and str(e.parameters.get("layout", "fullscreen")) != "top_card"
                ]
                if fs_broll_spans:
                    cleaned_bound: list[CompositionEvent] = []
                    for ev_b in bound_events:
                        if ev_b.track in ("motion_graphics", "3d_objects") and ev_b.effect_id not in _CTA_IDS:
                            overlaps_fs = any(
                                ev_b.start_sec < be - 0.15 and ev_b.end_sec > bs + 0.15 for bs, be in fs_broll_spans
                            )
                            if overlaps_fs:
                                continue
                        cleaned_bound.append(ev_b)
                    bound_events = cleaned_bound

                # Apply auto-detected Video Theme Pack (or explicit user subtitle preset) to ALL caption tracks!
                if subtitles_enabled and duration >= 0.6:
                    chosen_preset = (
                        subtitle_style_override
                        if subtitle_style_override
                        in ("cinematic_two_line", "cinematic_dual_font", "cinematic_word_highlight")
                        else theme_pack.caption_preset
                    )
                    themed_caption_params = {
                        "preset_style": chosen_preset,
                        "theme_id": theme_pack.theme_id,
                        "primary_font_role": theme_pack.primary_font_role,
                        "highlight_font_role": theme_pack.highlight_font_role,
                        "text_color": theme_pack.primary_color_hex,
                        "highlight_color": theme_pack.highlight_color_hex,
                        "glow_color": theme_pack.glow_color_hex,
                        "subtitle_mode": subtitle_mode,
                        "palette": "scene_adaptive",
                    }
                    has_caption = False
                    updated_for_caps: list[CompositionEvent] = []
                    for ev_c in bound_events:
                        if ev_c.track == "captions" and ev_c.effect_id == "dynamic_captions":
                            has_caption = True
                            ev_c = ev_c.model_copy(update={"parameters": {**ev_c.parameters, **themed_caption_params}})
                        elif ev_c.track == "captions":
                            has_caption = True
                        updated_for_caps.append(ev_c)
                    bound_events = updated_for_caps
                    if not has_caption:
                        is_port = resolution.height > resolution.width
                        bound_events.append(
                            CompositionEvent(
                                event_id="evt_en_subtitles",
                                effect_id="dynamic_captions",
                                track="captions",
                                start_sec=0.0,
                                end_sec=round(duration, 3),
                                position=EventPosition(
                                    anchor="lower_third", x_norm=0.5, y_norm=0.78 if is_port else 0.86
                                ),
                                parameters=themed_caption_params,
                                justification=f"Auto-themed ({theme_pack.theme_id}/{chosen_preset}) cinema subtitles.",
                            )
                        )

                # Proactively prevent behind-head graphic overlaps & front top pills stacking over behind-head titles!
                from app.services.visual_qa_gate import deduplicate_overlapping_visual_events

                bound_events = deduplicate_overlapping_visual_events(bound_events)

                # Guaranteed Live-Demo / Silence-Gap Signal Flow Pass:
                # ONLY when genre allows corporate/tech flowcharts AND the inferred flow is genuine (NOT generic)!
                if (
                    genre_profile.allow_corporate_flowcharts
                    and silence_demo_gaps
                    and registry.get("ae_signal_flow_diagram") is not None
                ):
                    for sg_i, sg in enumerate(silence_demo_gaps):
                        sg_s = float(sg.get("start_sec") or 0.0)
                        sg_e = float(sg.get("end_sec") or 0.0)
                        sg_dur = sg_e - sg_s
                        if sg_dur < 2.0:
                            continue
                        already_covered = any(
                            ev_x.effect_id == "ae_signal_flow_diagram"
                            and (min(ev_x.end_sec, sg_e) - max(ev_x.start_sec, sg_s)) >= sg_dur * 0.35
                            for ev_x in bound_events
                        )
                        if already_covered:
                            continue
                        broll_covered = any(
                            ev_x.track == "b_roll"
                            and (min(ev_x.end_sec, sg_e) - max(ev_x.start_sec, sg_s)) >= sg_dur * 0.5
                            for ev_x in bound_events
                        )
                        if broll_covered:
                            continue
                        flow_hl, flow_nodes = infer_contextual_flow_nodes(
                            f"{sg.get('preceding_speech', '')} {sg.get('following_speech', '')}".strip()
                        )
                        # NEVER deploy generic fallback "HOW IT WORKS | CORE IDEA" or "DIGITAL PROCESS FLOW"!
                        if flow_hl in ("HOW IT WORKS", "DIGITAL PROCESS FLOW"):
                            continue
                        is_live_demo = sg.get("gap_kind") == "live_product_or_screen_demo" or not bool(
                            sg.get("has_speaker_face_on_screen", True)
                        )
                        flow_layout = "hud_overlay" if is_live_demo else "fullscreen"
                        ev_s = round(max(0.2, sg_s - 0.25), 3)
                        ev_e = round(min(duration - 0.2, sg_e - 0.10), 3)
                        if ev_e - ev_s >= 1.8:
                            bound_events.append(
                                CompositionEvent(
                                    event_id=f"evt_live_demo_flow_{sg_i + 1:02d}",
                                    effect_id="ae_signal_flow_diagram",
                                    track="motion_graphics",
                                    start_sec=ev_s,
                                    end_sec=ev_e,
                                    position=EventPosition(
                                        anchor="top_band" if flow_layout == "hud_overlay" else "full_frame",
                                        x_norm=0.5,
                                        y_norm=0.16 if flow_layout == "hud_overlay" else 0.5,
                                    ),
                                    parameters={
                                        "headline": flow_hl,
                                        "layout": flow_layout,
                                        "nodes": flow_nodes,
                                        **({"split_50_50": True} if flow_layout == "fullscreen" else {}),
                                    },
                                    justification="Guaranteed live-demo / silence-gap After Effects signal flow HUD.",
                                )
                            )

                # Genre-Aware Rhythm Gap-Filler: uses this video's curated multi-suite non-matting deck
                # (139+ unlocked skills, rotated across videos!) instead of repeating 2-4 ae_* cards!
                if editing_intensity != "low" and duration >= 6.0:
                    # Personal/family vlogs breathe naturally (longer gap threshold so real moments shine!)
                    if genre_profile.genre == "personal_family_vlog":
                        gap_threshold = 4.6 if editing_intensity == "high" else 5.8
                    else:
                        gap_threshold = 2.7 if editing_intensity == "high" else 3.4
                    busy_windows = sorted(
                        (float(e.start_sec), float(e.end_sec))
                        for e in bound_events
                        if e.track not in ("captions", "audio_fx")
                    )
                    merged_busy: list[tuple[float, float]] = []
                    for bs, be in busy_windows:
                        if merged_busy and bs <= merged_busy[-1][1] + 0.15:
                            merged_busy[-1] = (merged_busy[-1][0], max(merged_busy[-1][1], be))
                        else:
                            merged_busy.append((bs, be))

                    bare_gaps: list[tuple[float, float]] = []
                    cursor_t = 1.35
                    end_limit = max(cursor_t, duration - 1.6)
                    for bs, be in merged_busy:
                        if bs - cursor_t >= gap_threshold:
                            bare_gaps.append((cursor_t, min(bs, end_limit)))
                        cursor_t = max(cursor_t, be)
                    if end_limit - cursor_t >= gap_threshold:
                        bare_gaps.append((cursor_t, end_limit))

                    gap_fill_skills = [
                        sid
                        for sid in diverse_non_matting_deck
                        if sid != "ae_signal_flow_diagram" and registry.get(sid) is not None
                    ]
                    if sep_check.matting_clean and genre_profile.genre != "personal_family_vlog":
                        gap_fill_skills = [
                            *[
                                sid
                                for sid in (
                                    "ag_behind_head_badges",
                                    "lb_behind_head_word_tiles",
                                    "ag_curved_halo_text",
                                )
                                if registry.get(sid) is not None
                            ],
                            *gap_fill_skills,
                        ]
                    va_frames_all = list(visual_analysis.frames) if (visual_analysis and visual_analysis.frames) else []

                    def _has_face_in_gap(t0: float, t1: float, frames: list[Any] = va_frames_all) -> bool:
                        if not frames:
                            return True
                        wf = [fr for fr in frames if t0 <= fr.timestamp_sec <= t1]
                        if not wf:
                            near = min(frames, key=lambda fr: abs(fr.timestamp_sec - (t0 + t1) * 0.5))
                            return bool(near.face_box_norm)
                        return sum(1 for fr in wf if fr.face_box_norm) >= max(1, (len(wf) + 1) // 2)

                    if gap_fill_skills:
                        from app.core.caption_curator import extract_important_english_words

                        all_segs = [
                            seg
                            for cl in (stitched_transcript.clips if stitched_transcript else [])
                            for seg in (cl.translated_segments or [])
                        ]
                        fill_idx = 0
                        for gs, ge in bare_gaps:
                            t_ptr = gs + 0.25
                            while ge - t_ptr >= 1.75:
                                ev_s = round(t_ptr, 2)
                                # Allow longer flow HUD during live silent demos so the sequence breathes!
                                is_silence_win = any(
                                    min(ge, sg["end_sec"]) - max(ev_s, sg["start_sec"]) >= 1.2
                                    for sg in silence_demo_gaps
                                )
                                win_len = 3.8 if is_silence_win else 2.25
                                ev_e = round(min(ge - 0.20, ev_s + win_len), 2)
                                if ev_e - ev_s < 1.5:
                                    break
                                has_face_now = _has_face_in_gap(ev_s, ev_e)
                                # Pull spoken keywords in this window (or preceding trigger if silent!)
                                win_parts = [
                                    str(seg.english_text or getattr(seg, "text", "") or "").strip()
                                    for seg in all_segs
                                    if float(seg.end_sec) >= ev_s and float(seg.start_sec) <= ev_e
                                ]
                                win_txt = " ".join(p for p in win_parts if p).strip()
                                if not win_txt and stitched_transcript:
                                    win_txt = " ".join(
                                        w.text
                                        for cl in stitched_transcript.clips
                                        for w in (cl.words or [])
                                        if float(w.end_sec) >= ev_s and float(w.start_sec) <= ev_e
                                    ).strip()
                                prev_trigger_parts = [
                                    str(seg.english_text or getattr(seg, "text", "") or "").strip()
                                    for seg in all_segs
                                    if float(seg.end_sec) <= ev_s + 0.5 and float(seg.end_sec) >= ev_s - 5.5
                                ]
                                prev_trigger_txt = " ".join(p for p in prev_trigger_parts[-2:] if p).strip()
                                if not prev_trigger_txt and stitched_transcript:
                                    prev_trigger_txt = " ".join(
                                        w.text
                                        for cl in stitched_transcript.clips
                                        for w in (cl.words or [])
                                        if float(w.end_sec) <= ev_s + 0.5 and float(w.end_sec) >= ev_s - 5.5
                                    ).strip()
                                _AE_STOP = {
                                    "this",
                                    "that",
                                    "these",
                                    "those",
                                    "about",
                                    "only",
                                    "why",
                                    "what",
                                    "when",
                                    "where",
                                    "which",
                                    "who",
                                    "with",
                                    "from",
                                    "into",
                                    "onto",
                                    "upon",
                                    "over",
                                    "they",
                                    "them",
                                    "their",
                                    "your",
                                    "yours",
                                    "will",
                                    "would",
                                    "could",
                                    "should",
                                    "have",
                                    "has",
                                    "had",
                                    "been",
                                    "were",
                                    "just",
                                    "very",
                                    "much",
                                    "many",
                                    "such",
                                    "more",
                                    "most",
                                    "some",
                                    "here",
                                    "there",
                                    "then",
                                    "than",
                                    "like",
                                    "know",
                                    "tell",
                                    "told",
                                    "share",
                                    "video",
                                    "things",
                                    "also",
                                    "because",
                                    "before",
                                    "after",
                                    "whether",
                                    "really",
                                    "actually",
                                    "basically",
                                    "please",
                                    "going",
                                    "being",
                                    "make",
                                    "made",
                                    "take",
                                    "give",
                                    "dont",
                                    "don't",
                                    "cant",
                                    "can't",
                                    "example",
                                    "show",
                                    "shows",
                                    "showing",
                                    "first",
                                    "second",
                                    "third",
                                    "using",
                                    "available",
                                    "hey",
                                }
                                raw_kw = extract_important_english_words(win_txt or video_title or "", max_words=6)
                                kw_words = [
                                    re.sub(r"[^A-Za-z0-9₹$%+.-]", "", w).strip(".,?!")
                                    for w in raw_kw
                                    if re.sub(r"[^A-Za-z0-9]", "", w).lower() not in _AE_STOP
                                    and len(re.sub(r"[^A-Za-z0-9]", "", w)) >= 3
                                ]
                                main_kw = (kw_words[0] if kw_words else "REALITY").upper()[:12]
                                sub_kw = (kw_words[1] if len(kw_words) > 1 else "STRATEGY").upper()[:12]
                                third_kw = (kw_words[2] if len(kw_words) > 2 else "CLARITY").upper()[:12]

                                # Build a clean, grammatically complete 3-6 word phrase from spoken text!
                                def _clean_clause(txt: str, stop: set[str] = _AE_STOP) -> str:
                                    clauses = [
                                        c.strip() for c in re.split(r"[.?!,;]+", txt or "") if len(c.strip()) >= 8
                                    ]
                                    best = (
                                        max(
                                            clauses,
                                            key=lambda c: sum(
                                                1 for w in c.split() if re.sub(r"[^a-z]", "", w.lower()) not in stop
                                            ),
                                        )
                                        if clauses
                                        else (txt or "")
                                    )
                                    words_c = [w.strip(".,;:-") for w in best.split() if w.strip(".,;:-")]
                                    while len(words_c) > 3 and words_c[0].lower() in (
                                        "so",
                                        "and",
                                        "but",
                                        "or",
                                        "in",
                                        "because",
                                        "if",
                                        "well",
                                    ):
                                        words_c.pop(0)
                                    words_c = words_c[:6]
                                    while (
                                        len(words_c) > 2
                                        and words_c[-1].lower().strip(".,;:-!?") in _DANGLING_TRAILING_WORDS
                                    ):
                                        words_c.pop()
                                    return " ".join(words_c).strip()

                                clean_phrase = _clean_clause(win_txt) or f"{main_kw} {sub_kw}".title()
                                m_real_num = re.search(r"([$₹]\s?\d[\d,]*|\d[\d,.]*\s?%|\b\d+\s?[xX]\b)", win_txt or "")

                                # Pick next unused diverse skill from this video's curated multi-suite deck!
                                chosen_sid = gap_fill_skills[fill_idx % len(gap_fill_skills)]
                                # NEVER force corporate signal flow on personal vlogs or non-tech shots!
                                if (
                                    genre_profile.allow_corporate_flowcharts
                                    and (is_silence_win or not has_face_now)
                                    and registry.get("ae_signal_flow_diagram")
                                ):
                                    _cand_hl, _ = infer_contextual_flow_nodes(f"{prev_trigger_txt} {win_txt}".strip())
                                    if _cand_hl not in ("HOW IT WORKS", "DIGITAL PROCESS FLOW"):
                                        chosen_sid = "ae_signal_flow_diagram"
                                if not has_face_now and chosen_sid in (
                                    "ag_behind_head_badges",
                                    "lb_behind_head_word_tiles",
                                    "ag_curved_halo_text",
                                ):
                                    chosen_sid = next(
                                        (s for s in diverse_non_matting_deck if s != "ae_signal_flow_diagram"),
                                        "glass_lower_third",
                                    )
                                # Skip stat cards when no real number was spoken & list cards without >=2 clauses!
                                if (
                                    chosen_sid
                                    in ("ae_split_stat_board", "big_number_pop", "donut_ring_stat", "kpi_stat_card")
                                    and not m_real_num
                                ):
                                    chosen_sid = diverse_non_matting_deck[
                                        (fill_idx + 3) % len(diverse_non_matting_deck)
                                    ]
                                elif chosen_sid in ("ae_step_timeline_card", "ge_step_deck", "check_list"):
                                    sub_clauses = [
                                        _clean_clause(c)
                                        for c in re.split(r"[.?!,;]+", win_txt or "")
                                        if len(c.strip().split()) >= 2
                                    ]
                                    sub_clauses = [c for c in sub_clauses if len(c) >= 6][:3]
                                    if len(sub_clauses) < 2:
                                        chosen_sid = diverse_non_matting_deck[
                                            (fill_idx + 5) % len(diverse_non_matting_deck)
                                        ]
                                fill_idx += 1

                                if chosen_sid == "ae_signal_flow_diagram":
                                    flow_hl, flow_nodes = infer_contextual_flow_nodes(
                                        f"{prev_trigger_txt} {win_txt}".strip()
                                    )
                                    # NEVER emit generic "HOW IT WORKS | CORE IDEA" or "DIGITAL PROCESS FLOW"!
                                    if flow_hl in ("HOW IT WORKS", "DIGITAL PROCESS FLOW"):
                                        chosen_sid = next(
                                            (
                                                s
                                                for s in diverse_non_matting_deck
                                                if s not in ("ae_signal_flow_diagram", "ag_branded_outro_card")
                                            ),
                                            "ae_kinetic_title_slate",
                                        )
                                if chosen_sid == "ae_signal_flow_diagram":
                                    f_track = "motion_graphics"
                                    flow_hl, flow_nodes = infer_contextual_flow_nodes(
                                        f"{prev_trigger_txt} {win_txt}".strip()
                                    )
                                    flow_layout = (
                                        "hud_overlay" if (not has_face_now or is_silence_win) else "fullscreen"
                                    )
                                    f_pos = EventPosition(
                                        anchor="top_band" if flow_layout == "hud_overlay" else "full_frame",
                                        x_norm=0.5,
                                        y_norm=0.16 if flow_layout == "hud_overlay" else 0.5,
                                    )
                                    f_params = {
                                        "headline": flow_hl,
                                        "layout": flow_layout,
                                        "nodes": flow_nodes,
                                        **({"split_50_50": True} if flow_layout == "fullscreen" else {}),
                                    }
                                elif chosen_sid in (
                                    "ag_behind_head_badges",
                                    "lb_behind_head_word_tiles",
                                    "ag_curved_halo_text",
                                ):
                                    f_track = "behind_subject"
                                    f_pos = EventPosition(anchor="behind_subject", x_norm=0.5, y_norm=0.32)
                                    f_params = (
                                        {"left_label": main_kw, "right_label": sub_kw}
                                        if chosen_sid == "ag_behind_head_badges"
                                        else (
                                            {"word": main_kw[:10], "mode": "word"}
                                            if chosen_sid == "lb_behind_head_word_tiles"
                                            else {"arc_text": f"{main_kw} {sub_kw}"[:13], "chest_word": third_kw[:10]}
                                        )
                                    )
                                else:
                                    reg_g = registry.get(chosen_sid)
                                    f_track = reg_g.manifest.default_track if reg_g else "motion_graphics"
                                    if f_track in ("captions", "b_roll", "behind_subject"):
                                        f_track = "motion_graphics"
                                    sub_clauses_g = [
                                        _clean_clause(c).upper()[:28]
                                        for c in re.split(r"[.?!,;]+", win_txt or "")
                                        if len(c.strip().split()) >= 2
                                    ]
                                    wants_50 = is_event_opaque_fullscreen(
                                        CompositionEvent(
                                            event_id="_probe",
                                            effect_id=chosen_sid,
                                            track=f_track,
                                            start_sec=ev_s,
                                            end_sec=ev_e,
                                            position=EventPosition(anchor="top_band", x_norm=0.5, y_norm=0.16),
                                            parameters={},
                                        )
                                    )
                                    f_pos = EventPosition(
                                        anchor="full_frame" if wants_50 else "top_band",
                                        x_norm=0.5,
                                        y_norm=0.5 if wants_50 else 0.16,
                                    )
                                    f_params = build_params_for_diverse_skill(
                                        chosen_sid,
                                        registry,
                                        headline=clean_phrase,
                                        kicker=main_kw if len(main_kw) >= 4 else "",
                                        subtitle=sub_kw.title() if sub_kw != main_kw else "",
                                        items=[c for c in sub_clauses_g if len(c) >= 6][:3],
                                        stat_value=m_real_num.group(0).strip() if m_real_num else None,
                                        accent_hex=chosen_studio_palette.accent_hex,
                                        split_50_50=wants_50,
                                    )

                                bound_events.append(
                                    CompositionEvent(
                                        event_id=f"evt_rhythm_fill_{fill_idx:02d}",
                                        effect_id=chosen_sid,
                                        track=f_track,
                                        start_sec=ev_s,
                                        end_sec=ev_e,
                                        position=f_pos,
                                        parameters=f_params,
                                        justification="Commercial rhythm gap-filler preventing bare talking-head drag.",
                                    )
                                )
                                t_ptr = ev_e + 1.15
                        bound_events = deduplicate_overlapping_visual_events(bound_events)

                # Deterministic Global + Per-Window Matting & Subject-Motion Guard:
                # Whenever global separation is poor OR no neural matte is installed OR an individual cutout's
                # time window has dark/messy background OR moving head/subject, convert that cutout into a
                # crisp After Effects full-screen motion graphic so there are ZERO ragged matting artifacts!
                _ae_swap_pool = [
                    sid
                    for sid in (
                        "ae_kinetic_title_slate",
                        "ae_editorial_quote_card",
                        "ae_split_stat_board",
                        "ae_step_timeline_card",
                    )
                    if registry.get(sid) is not None
                ]
                _cutout_ids = set(BEHIND_SUBJECT_SKILL_IDS) | {
                    "behind_subject_carousel",
                    "behind_subject_pip",
                    "backdrop_word",
                    "frame_break",
                    "shadow_puppet",
                }
                if _ae_swap_pool:
                    _ae_rot = 0
                    _no_cutout_events: list[CompositionEvent] = []
                    for ev in bound_events:
                        reg_item = registry.get(ev.effect_id)
                        req_mask = bool(
                            reg_item is not None and reg_item.manifest.visual_requirements.requires_subject_mask
                        )
                        is_cutout = (
                            ev.track == "behind_subject"
                            or ev.position.anchor == "behind_subject"
                            or bool((ev.parameters or {}).get("place_behind_speaker"))
                            or ev.effect_id in _cutout_ids
                            or req_mask
                        )
                        if not is_cutout or ev.track in ("captions", "b_roll", "audio_sfx", "transition"):
                            _no_cutout_events.append(ev)
                            continue

                        # Even if global sep_check passed, verify THIS specific time window for local
                        # background separation AND head/subject stability!
                        if sep_check.matting_clean:
                            _win_sep = assess_window_matting_safety(
                                a_roll_path,
                                ev.start_sec,
                                ev.end_sec,
                                visual_analysis=visual_analysis,
                                require_neural_model=True,
                            )
                            if _win_sep.matting_clean:
                                _no_cutout_events.append(ev)
                                continue

                        ep = dict(ev.parameters or {})
                        ep.pop("place_behind_speaker", None)
                        raw_hl = str(
                            ep.get("headline")
                            or ep.get("hero_word")
                            or ep.get("word")
                            or ep.get("arc_text")
                            or ep.get("title")
                            or ep.get("query")
                            or ep.get("text")
                            or ep.get("left_label")
                            or ""
                        ).strip()
                        if (
                            not raw_hl
                            or raw_hl.upper() in _GENERIC_CUTOUT_PLACEHOLDERS
                            or (len(raw_hl.split()) == 1 and raw_hl.upper() in {"SETUP", "COMPLETE", "STEP", "DEMO"})
                        ):
                            _all_tr_segs = [
                                seg
                                for cl in (stitched_transcript.clips if stitched_transcript else [])
                                for seg in (cl.translated_segments or [])
                            ]
                            _w_parts = [
                                str(seg.english_text or getattr(seg, "text", "") or "").strip()
                                for seg in _all_tr_segs
                                if float(seg.end_sec) >= ev.start_sec and float(seg.start_sec) <= ev.end_sec
                            ]
                            _w_joined = " ".join(p for p in _w_parts if p).strip()
                            if not _w_joined and stitched_transcript:
                                _w_joined = " ".join(
                                    w.text
                                    for cl in stitched_transcript.clips
                                    for w in (cl.words or [])
                                    if float(w.end_sec) >= ev.start_sec and float(w.start_sec) <= ev.end_sec
                                ).strip()
                            if _w_joined:
                                _cl_list = [c.strip() for c in re.split(r"[.?!,;]+", _w_joined) if len(c.strip()) >= 8]
                                _best_cl = _cl_list[0] if _cl_list else _w_joined
                                _hl_words = [w.strip(".,;:-") for w in _best_cl.split() if w.strip(".,;:-")]
                                while len(_hl_words) > 4 and _hl_words[0].lower() in {
                                    "can",
                                    "be",
                                    "is",
                                    "are",
                                    "so",
                                    "and",
                                    "but",
                                    "to",
                                    "that",
                                }:
                                    _hl_words.pop(0)
                                _hl_words = _hl_words[:6]
                                while len(_hl_words) > 2 and _hl_words[-1].lower() in _DANGLING_TRAILING_WORDS:
                                    _hl_words.pop()
                                raw_hl = " ".join(_hl_words).strip(".,;:-")
                            if not raw_hl:
                                raw_hl = sanitize_onscreen_text(video_title or "REAL STRATEGY", max_words=4)
                        raw_sub = str(
                            ep.get("subtitle")
                            or ep.get("subline")
                            or ep.get("micro_label")
                            or ep.get("kicker")
                            or ep.get("bottom_line")
                            or ep.get("chest_word")
                            or ""
                        ).strip()
                        if raw_sub.upper() == raw_hl.upper() or raw_sub.upper() in _GENERIC_CUTOUT_PLACEHOLDERS:
                            raw_sub = ""
                        raw_items = ep.get("items") or ep.get("steps")
                        m_num = re.search(
                            r"([$₹]\s?\d[\d,]*|\d[\d,.]*\s?%|\b\d+\s?[xX]\b)",
                            f"{raw_hl} {raw_sub} {ep.get('price_left', '')} {ep.get('price_right', '')}",
                        )

                        # Rotate across this video's multi-suite non-matting deck instead of repeating 2 ae_* cards!
                        _stat_ids = ("ae_split_stat_board", "big_number_pop", "donut_ring_stat", "kpi_stat_card")
                        swap_deck = [
                            s
                            for s in diverse_non_matting_deck
                            if s not in ("ae_signal_flow_diagram", "ag_branded_outro_card")
                            and (m_num or s not in _stat_ids)
                            and (
                                (isinstance(raw_items, list) and len(raw_items) >= 2)
                                or s not in ("ae_step_timeline_card", "ge_step_deck", "check_list")
                            )
                        ] or _ae_swap_pool
                        new_sid = swap_deck[_ae_rot % len(swap_deck)]
                        reg_new = registry.get(new_sid)
                        new_track = reg_new.manifest.default_track if reg_new else "motion_graphics"
                        if new_track in ("captions", "b_roll", "behind_subject"):
                            new_track = "motion_graphics"
                        wants_split = is_event_opaque_fullscreen(
                            CompositionEvent(
                                event_id="_probe_swap",
                                effect_id=new_sid,
                                track=new_track,
                                start_sec=ev.start_sec,
                                end_sec=ev.end_sec,
                                position=EventPosition(anchor="top_band", x_norm=0.5, y_norm=0.16),
                                parameters={},
                            )
                        )
                        new_params = build_params_for_diverse_skill(
                            new_sid,
                            registry,
                            headline=raw_hl,
                            kicker=raw_sub[:24] if raw_sub else "",
                            subtitle=raw_sub[:42] if raw_sub else "",
                            items=[str(x)[:28] for x in raw_items[:3]] if isinstance(raw_items, list) else [],
                            stat_value=m_num.group(0).strip() if m_num else None,
                            accent_hex=chosen_studio_palette.accent_hex,
                            split_50_50=wants_split,
                        )
                        _ae_rot += 1
                        _no_cutout_events.append(
                            ev.model_copy(
                                update={
                                    "effect_id": new_sid,
                                    "track": new_track,
                                    "position": EventPosition(
                                        anchor="full_frame" if wants_split else "top_band",
                                        x_norm=0.5,
                                        y_norm=0.5 if wants_split else 0.16,
                                    ),
                                    "parameters": new_params,
                                }
                            )
                        )
                    bound_events = _no_cutout_events

                # Merge back-to-back duplicate signal flow HUDs on the same live demo, protect live product/screen demos
                # from fake B-roll or opaque cards, keep speaker visible on frame 1, and hook frame 1 cleanly!
                bound_events = merge_consecutive_signal_flow_events(bound_events)
                bound_events = protect_live_product_demo_windows(
                    bound_events,
                    visual_analysis,
                    registry,
                    stitched_transcript=stitched_transcript,
                )
                bound_events = ensure_punchy_opening_hook(bound_events, duration)
                bound_events = enforce_speaker_visibility_breathing(bound_events, registry)

                # Guard against stacked zooms or any camera zoom pushing the speaker's face into subtitles/text
                bound_events = sanitize_camera_zoom_events(
                    bound_events,
                    visual_analysis=visual_analysis,
                    width=resolution.width,
                    height=resolution.height,
                    subtitles_enabled=subtitles_enabled,
                )

                # Genre Safety, Phrase Coherence, Fake-Contact Blocking & Automatic 50/50 Split-Screen Upgrade!
                from app.services.brand_profiles import get_brand_profile

                _bp_check = get_brand_profile(brand_profile_id)
                _has_real_contact = bool(_bp_check and (_bp_check.phone or _bp_check.email or _bp_check.website))
                _all_tr_for_coh = [
                    seg
                    for cl in (stitched_transcript.clips if stitched_transcript else [])
                    for seg in (cl.translated_segments or [])
                ]
                _all_words_for_coh = [
                    w
                    for cl in (stitched_transcript.clips if stitched_transcript else [])
                    for w in (cl.words or [])
                ]

                def _spoken_in_span(
                    t0: float,
                    t1: float,
                    segs: list[Any] = _all_tr_for_coh,
                    words_fb: list[Any] = _all_words_for_coh,
                ) -> str:
                    txt_s = " ".join(
                        str(s.english_text or getattr(s, "text", "") or "")
                        for s in segs
                        if float(s.end_sec) >= t0 - 0.5 and float(s.start_sec) <= t1 + 0.5
                    ).strip()
                    if txt_s:
                        return txt_s
                    return " ".join(
                        str(w.text or "")
                        for w in words_fb
                        if float(w.end_sec) >= t0 - 0.5 and float(w.start_sec) <= t1 + 0.5
                    ).strip()

                # Detect live show-and-tell / laptop / product demo windows so 50/50 split & B-roll NEVER cover them!
                from app.services.aroll_crisp_cleaner import detect_show_and_tell_windows_from_visual_analysis

                _protected_demo_wins = detect_show_and_tell_windows_from_visual_analysis(visual_analysis)

                bound_events = filter_and_upgrade_events_for_genre_and_coherence(
                    bound_events,
                    genre_profile,
                    spoken_window_fn=_spoken_in_span,
                    has_real_brand_contact=_has_real_contact,
                    protected_demo_windows=_protected_demo_wins,
                )
                if round_skill_counts is not None:
                    for _ev_u in bound_events:
                        if _ev_u.track not in ("captions", "b_roll", "audio_fx"):
                            round_skill_counts[_ev_u.effect_id] = int(round_skill_counts.get(_ev_u.effect_id, 0)) + 1

                # Sanitize event params against manifest & strip leaked names, filler kickers, & unverified handles
                _allowed_handle = str((project_brief or {}).get("social_handle") or follow_handle or "").strip()
                _brief_co_kicker = str((project_brief or {}).get("company_name") or "").strip().upper()[:20]
                sanitized_events: list[CompositionEvent] = []
                for ev in bound_events:
                    raw_p = dict(ev.parameters or {})
                    if ev.track != "captions":
                        for txt_k in (
                            "headline",
                            "title",
                            "subtitle",
                            "subline",
                            "kicker",
                            "badge",
                            "label",
                            "text",
                            "top_line",
                            "bottom_line",
                            "hero_word",
                        ):
                            if isinstance(raw_p.get(txt_k), str) and raw_p[txt_k].strip():
                                stripped_v = strip_leaked_skill_names(raw_p[txt_k])
                                if stripped_v:
                                    raw_p[txt_k] = stripped_v
                        # Replace weak filler kickers ('THATS', 'SURE', 'TEST', 'SHOW') with clean brand/insight label
                        for k_key in ("kicker", "badge"):
                            kv = str(raw_p.get(k_key) or "").strip()
                            if kv and kv.upper() in _FILLER_KICKER_WORDS:
                                raw_p[k_key] = _brief_co_kicker or "KEY INSIGHT"
                        # Never show a guessed/invented @handle unless user explicitly entered social_handle!
                        if not _allowed_handle:
                            for h_key in ("handle", "username", "author_handle"):
                                if isinstance(raw_p.get(h_key), str) and raw_p[h_key].strip().startswith("@"):
                                    raw_p[h_key] = ""
                    clean_p = registry.sanitize_event_parameters(ev.effect_id, raw_p)
                    sanitized_events.append(ev.model_copy(update={"parameters": clean_p}))

                kept_ids = {e.event_id for e in sanitized_events}
                pruned_sfx = [
                    s for s in solved.audio_mix.sfx_events if not s.linked_event_id or s.linked_event_id in kept_ids
                ]
                auto_sfx = auto_populate_composition_sfx(
                    sanitized_events,
                    pruned_sfx,
                    registry,
                    audio_dynamics=audio_dynamics,
                )
                eff_music = choose_auto_music_bed(
                    sanitized_events,
                    visual_style_mode=visual_style_mode,
                    existing_track_id=solved.audio_mix.music_track_id,
                    audio_dynamics=audio_dynamics,
                )
                # Lock every single event's color parameters to the ONE chosen ColorHunt studio palette
                _pal_harmonized_events = []
                for _ev in sanitized_events:
                    _ep = dict(_ev.parameters or {})
                    if "accent_hex" in _ep:
                        _ep["accent_hex"] = chosen_studio_palette.accent_hex
                    if "accent_color" in _ep:
                        _ep["accent_color"] = chosen_studio_palette.accent_hex
                    if "highlight_color" in _ep:
                        _ep["highlight_color"] = chosen_studio_palette.highlight_hex
                    if "glow_color" in _ep:
                        _ep["glow_color"] = chosen_studio_palette.accent_hex
                    if "word_color" in _ep:
                        _ep["word_color"] = chosen_studio_palette.accent_hex
                    if "gold_hex" in _ep:
                        _ep["gold_hex"] = chosen_studio_palette.accent_hex
                    if "wall_hex" in _ep:
                        _ep["wall_hex"] = chosen_studio_palette.primary_hex
                    _pal_harmonized_events.append(_ev.model_copy(update={"parameters": _ep}))
                sanitized_events = _pal_harmonized_events

                # Enforce comfortable reading-speed & sentence-covering durations (both Autopilot & Tab-by-Tab!)
                from app.services.skill_diversity_engine import enforce_readable_skill_durations

                sanitized_events = enforce_readable_skill_durations(
                    sanitized_events,
                    total_duration_sec=duration,
                    stitched_transcript=stitched_transcript,
                )

                # Optional $0 Local GPU LLM Creative Polish Pass (Pass 2: guided by Cloud Aesthetic DNA + acquired telemetry)
                solved = solved.model_copy(update={"events": sanitized_events})
                solved, local_gpu_polish_meta = refine_composition_with_local_gpu_llm(
                    solved,
                    dna=aesthetic_dna,
                    registry=registry,
                    total_duration_sec=duration,
                    video_title=video_title,
                    audio_dynamics=audio_dynamics,
                    transcript_excerpt=" ".join(tr_blob_parts)[:360],
                )

                solved = solved.model_copy(
                    update={
                        "adaptive_style": {
                            "theme_id": theme_pack.theme_id,
                            "visual_style_mode": visual_style_mode,
                            "aesthetic_dna_id": aesthetic_dna.dna_id,
                            "aesthetic_dna_name": aesthetic_dna.display_name,
                            "aesthetic_motion_feel": aesthetic_dna.motion_feel,
                            "aesthetic_texture": aesthetic_dna.texture_style,
                            "local_gpu_deck_curator": local_curator_meta,
                            "local_gpu_creative_polish": local_gpu_polish_meta,
                            "audio_energy": str(audio_dynamics.get("energy_profile") or "balanced_conversational"),
                            "bpm": float(audio_dynamics.get("bpm") or 0.0),
                            "matting_clean": sep_check.matting_clean,
                            "separation_score": sep_check.separation_score,
                            "separation_reason": sep_check.reason,
                            **chosen_studio_palette.to_adaptive_dict(),
                        },
                        "audio_mix": solved.audio_mix.model_copy(
                            update={
                                "music_track_id": eff_music,
                                "music_base_db": min(-16.0, max(-20.0, float(solved.audio_mix.music_base_db or -17.5))),
                                "sfx_events": auto_sfx,
                            }
                        ),
                    }
                )

                # Attach 6-Axis Skill Morph profiles (frames, icon-chain lines, Vector Vault props, 3D extrusion)
                # with cross-video rotation so every edit looks structurally distinct!
                from app.core.skill_morph_engine import assign_composition_morph_profiles

                _batch_morph_idx = sum(int(v) for v in (round_skill_counts or {}).values()) // 3
                solved = assign_composition_morph_profiles(
                    solved,
                    genre=genre_profile.genre,
                    round_morph_index=_batch_morph_idx,
                    stitched_transcript=stitched_transcript,
                )

                # Strict manifest JSON Schema check across every event
                reg_errors = registry.validate_composition(solved, total_duration_sec=duration)
                if reg_errors:
                    # Local GPU Pass 3 ($0): repair schema/duration errors locally before paying for a Cloud video retry!
                    repaired_doc, _repair_meta = repair_composition_validation_errors_locally(
                        solved,
                        reg_errors=reg_errors,
                        registry=registry,
                        total_duration_sec=duration,
                    )
                    if repaired_doc is not None:
                        solved = repaired_doc
                        reg_errors = []
                if not reg_errors:
                    record_aesthetic_dna_usage(
                        aesthetic_dna,
                        project_id=project_id,
                        video_title=video_title,
                        used_effects=[e.effect_id for e in solved.events if e.track != "captions"],
                    )
                    return solved

                # On final attempt, drop only the individual invalid non-caption events instead of aborting the video!
                if attempt >= max_registry_retries:
                    valid_only = [
                        ev for ev in solved.events if not registry.validate_event(ev, total_duration_sec=duration)
                    ]
                    if valid_only:
                        valid_ids = {e.event_id for e in valid_only}
                        return solved.model_copy(
                            update={
                                "events": valid_only,
                                "audio_mix": solved.audio_mix.model_copy(
                                    update={
                                        "sfx_events": [
                                            s
                                            for s in solved.audio_mix.sfx_events
                                            if not s.linked_event_id or s.linked_event_id in valid_ids
                                        ]
                                    }
                                ),
                            }
                        )

                last_errors = reg_errors
                if attempt < max_registry_retries:
                    prompt_now = (
                        f"{base_prompt}\n\n"
                        f"ATTEMPT {attempt} FAILED EFFECT MANIFEST VALIDATION:\n"
                        + "\n".join(f"- {e}" for e in reg_errors)
                        + "\nFix every parameter/duration error and return valid JSON."
                    )
        finally:
            ai.cleanup_media(handle)

    raise AIValidationError(
        "Creative Director failed effect manifest validation after retries:\n" + "\n".join(last_errors)
    )
