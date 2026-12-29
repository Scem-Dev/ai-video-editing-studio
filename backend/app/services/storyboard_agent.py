"""Stage 4A AI Storyboarding Agent: bilingual beat analysis, domain-researched B-roll, & 3-frame animated previews."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw

from app.ai import AIProvider, get_ai_provider
from app.config import get_settings
from app.core.caption_curator import (
    extract_important_english_words,
    sanitize_onscreen_text,
    simplify_for_five_year_old,
)
from app.core.cost_tracker import api_cost_context
from app.core.render_primitives import (
    EffectRenderContext,
    alpha_composite_bgr_over_rgba,
    draw_rounded_card,
    ease_out_back,
    fit_font,
    hex_to_rgba,
)
from app.schemas.composition import CompositionEvent, EventPosition
from app.schemas.storyboard import PlannedEffectSpec, StoryboardBeat, StoryboardDocument
from app.schemas.transcript import TranscriptDocument
from app.schemas.visual_analysis import VisualAnalysisDocument
from app.services.effect_registry import EffectRegistry
from app.services.multilingual_understanding import ensure_stitched_clause_translations

PROMPT_PATH = Path(__file__).resolve().parent.parent / "ai" / "prompts" / "storyboard_agent.md"


def _draw_simulated_broll_preview(
    frame_bgr: np.ndarray,
    progress: float,
    *,
    effect_id: str,
    headline: str,
    ai_prompt: str,
) -> np.ndarray:
    """Render a realistic animated B-roll split/top-card visual preview on the storyboard frame (zero API cost)."""
    h, w = frame_bgr.shape[:2]
    is_portrait = h > w
    enter = ease_out_back(min(1.0, progress * 3.8))
    out = frame_bgr.copy()

    card_w = int(w * (0.88 if is_portrait else 0.46)) if effect_id == "b_roll_overlay" else w
    card_h = int(h * (0.38 if is_portrait else 0.44))
    x1 = (w - card_w) // 2
    y1 = 0 if effect_id == "split_broll_header" else max(14, int(h * 0.065 - (1.0 - enter) * 38))
    x2, y2 = x1 + card_w, y1 + card_h

    # Stylized cinematic gradient + subtle zoomed background plate representing the AI B-roll cutaway
    ov = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    dr = ImageDraw.Draw(ov, "RGBA")
    accent = (245, 158, 11, 240)
    draw_rounded_card(
        dr,
        (x1, y1, x2, y2),
        fill=(14, 22, 38, 238),
        outline=accent,
        radius=0 if effect_id == "split_broll_header" else 24,
        width=3,
    )

    # Subtle animated diagonal light sweep inside the B-roll preview window
    sweep_x = int(x1 + (card_w * 0.75) * progress)
    dr.polygon(
        [
            (sweep_x, y1 + 4),
            (min(x2 - 4, sweep_x + int(card_w * 0.22)), y1 + 4),
            (sweep_x - 30, y2 - 4),
            (max(x1 + 4, sweep_x - int(card_w * 0.22)), y2 - 4),
        ],
        fill=(56, 189, 248, 32),
    )

    base_dim = min(w, h)
    badge = "AI B-ROLL CUTAWAY PREVIEW"
    f_b = fit_font(dr, badge, card_w - 48, int(base_dim * 0.024), bold=True)
    dr.rounded_rectangle((x1 + 22, y1 + 18, x1 + 260, y1 + 48), radius=8, fill=(245, 158, 11, 230))
    dr.text((x1 + 32, y1 + 23), badge, font=f_b, fill=(12, 16, 24, 255))

    clean_title = (sanitize_onscreen_text(headline, max_words=5) or "VISUAL SCENE").upper()
    f_t = fit_font(dr, clean_title, card_w - 48, int(base_dim * 0.046), bold=True)
    dr.text((x1 + 24, y1 + int(card_h * 0.36)), clean_title[:34], font=f_t, fill=(255, 255, 255, 255))

    prompt_snip = (ai_prompt or "Domain-specific cinematic B-roll visual").strip()
    for line_idx, chunk in enumerate([prompt_snip[:54], prompt_snip[54:108]]):
        if not chunk.strip():
            continue
        f_p = fit_font(dr, chunk, card_w - 48, int(base_dim * 0.025), bold=False)
        dr.text(
            (x1 + 24, y1 + int(card_h * 0.58) + line_idx * int(base_dim * 0.036)),
            chunk.strip(),
            font=f_p,
            fill=(203, 213, 225, 240),
        )

    return alpha_composite_bgr_over_rgba(out, ov)


def _populate_preview_params(defaults: dict[str, Any], pe, beat: StoryboardBeat) -> dict[str, Any]:
    params = dict(defaults)
    raw_txt = (
        pe.on_screen_text or pe.trigger_word or beat.caption_keywords or beat.english_summary or beat.spoken_text
    ).strip()
    pipe_items = [sanitize_onscreen_text(x, max_words=5) for x in raw_txt.split("|") if x.strip()]
    pipe_items = [x for x in pipe_items if x]

    clean_head = pipe_items[0] if pipe_items else (sanitize_onscreen_text(raw_txt, max_words=5) or "KEY POINT")
    clean_sub = sanitize_onscreen_text(beat.english_summary or pe.intent_note, max_words=8)

    for key in ("headline", "title", "text", "root_label", "message", "stat_value"):
        if key in params:
            if key == "stat_value":
                import re

                m_num = re.search(r"\d[\d,.+%xX-]*", raw_txt)
                params[key] = m_num.group(0) if m_num else clean_head[:14].upper()
            else:
                params[key] = clean_head[:32].upper()
    if "subtitle" in params and clean_sub:
        params["subtitle"] = clean_sub[:44]
    if "highlight_line" in params:
        params["highlight_line"] = (pipe_items[1] if len(pipe_items) >= 2 else clean_sub[:26]).upper()
    if "items" in params:
        if len(pipe_items) >= 2:
            params["items"] = pipe_items[:5]
        else:
            # Never leave dummy manifest placeholder rows ("Hook Fast", "Crisp Cuts", etc.)!
            clauses = [
                sanitize_onscreen_text(c, max_words=4)
                for c in (beat.english_summary or beat.spoken_text or "").replace(",", "|").replace(".", "|").split("|")
                if c.strip()
            ]
            clauses = [c for c in clauses if len(c) >= 3]
            params["items"] = clauses[:4] if len(clauses) >= 2 else []
    if "steps" in params:
        params["steps"] = pipe_items[:4] if len(pipe_items) >= 2 else []
    if "left_branch" in params and len(pipe_items) >= 2:
        params["left_branch"] = pipe_items[0][:20]
        params["right_branch"] = pipe_items[1][:20]
    if "left_label" in params and len(pipe_items) >= 2:
        params["left_label"] = pipe_items[0][:18]
        params["right_label"] = pipe_items[1][:18]
    return params


def _render_beat_frame_at_progress(
    base_frame: np.ndarray,
    progress: float,
    frame_idx: int,
    beat: StoryboardBeat,
    registry: EffectRegistry,
    stitched_transcript: TranscriptDocument | None,
    visual_analysis: VisualAnalysisDocument | None,
    *,
    subtitles_enabled: bool = True,
    subtitle_mode: str = "english_clause",
) -> np.ndarray:
    frame = base_frame.copy()
    h, w = frame.shape[:2]
    is_portrait = h > w
    ctx = EffectRenderContext(
        width=w,
        height=h,
        fps=30.0,
        duration_sec=max(beat.end_sec, 1.0),
        visual_analysis=visual_analysis,
        stitched_transcript=stitched_transcript,
        subtitle_mode=subtitle_mode,
    )

    zone_anchors = {
        "top_band": (0.5, 0.16),
        "lower_third": (0.5, 0.74 if is_portrait else 0.84),
        "left_third": (0.5 if is_portrait else 0.20, 0.16 if is_portrait else 0.44),
        "right_third": (0.5 if is_portrait else 0.80, 0.16 if is_portrait else 0.44),
        "behind_subject": (0.5, 0.28),
        "full_frame": (0.5, 0.5),
    }
    ax, ay = zone_anchors.get(beat.best_safe_zone, (0.5, 0.16 if is_portrait else 0.42))

    overlay_pairs: list[tuple[CompositionEvent, Any]] = []
    for pe_idx, pe in enumerate(beat.planned_effects):
        if pe.effect_id in ("b_roll_overlay", "split_broll_header"):
            frame = _draw_simulated_broll_preview(
                frame,
                progress,
                effect_id=pe.effect_id,
                headline=pe.on_screen_text or beat.caption_keywords or beat.english_summary,
                ai_prompt=pe.ai_image_prompt or pe.intent_note,
            )
            continue

        reg = registry.get(pe.effect_id)
        if not reg:
            continue
        mod = registry.load_python_renderer(pe.effect_id)
        defaults = _populate_preview_params(registry.apply_parameter_defaults(pe.effect_id, {}), pe, beat)
        ev = CompositionEvent(
            event_id=f"prev_{beat.beat_id}_{pe_idx}",
            effect_id=pe.effect_id,
            track=reg.manifest.default_track,
            start_sec=beat.start_sec,
            end_sec=beat.end_sec,
            position=EventPosition(
                anchor=beat.best_safe_zone if beat.best_safe_zone in zone_anchors else "top_band",
                x_norm=ax,
                y_norm=ay,
            ),
            parameters=defaults,
        )
        try:
            if mod is not None and hasattr(mod, "apply_frame"):
                frame = mod.apply_frame(frame, progress, frame_idx, ev, ctx)
            else:
                overlay_pairs.append((ev, mod))
        except Exception:  # noqa: BLE001
            continue

    # Render readable 3-7 word English subtitle preview ONLY when `subtitles_enabled` is True
    cap_mod = registry.load_python_renderer("dynamic_captions")
    has_explicit_captions = any(
        pe.effect_id in ("dynamic_captions", "glass_editorial_captions", "kinetic_dual_font_captions")
        for pe in beat.planned_effects
    )
    if subtitles_enabled and cap_mod and hasattr(cap_mod, "draw_overlay_rgba") and not has_explicit_captions:
        overlay_pairs.append(
            (
                CompositionEvent(
                    event_id=f"prev_{beat.beat_id}_cap",
                    effect_id="dynamic_captions",
                    track="captions",
                    start_sec=beat.start_sec,
                    end_sec=beat.end_sec,
                    position=EventPosition(anchor="lower_third", x_norm=0.5, y_norm=0.76 if is_portrait else 0.86),
                    parameters={
                        "preset_style": "broadcast_karaoke",
                        "subtitle_mode": subtitle_mode,
                        "palette": "scene_adaptive",
                        "highlight_color": "#facc15",
                        "text_color": "#ffffff",
                        "font_scale": 1.0,
                        "fallback_phrase": beat.english_summary or beat.caption_keywords,
                    },
                ),
                cap_mod,
            )
        )

    if overlay_pairs:
        ctx.current_frame_bgr = frame
        canvas = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        for ev, mod in overlay_pairs:
            try:
                if mod is not None and hasattr(mod, "draw_overlay_rgba"):
                    mod.draw_overlay_rgba(canvas, progress, frame_idx, ev, ctx)
                else:
                    # Fallback styled card if plugin is Remotion-only
                    dr = ImageDraw.Draw(canvas, "RGBA")
                    cw, ch = int(w * (0.84 if is_portrait else 0.36)), int(min(w, h) * 0.16)
                    x1, y1 = (w - cw) // 2, int(h * 0.12)
                    draw_rounded_card(
                        dr,
                        (x1, y1, x1 + cw, y1 + ch),
                        fill=(15, 23, 42, 235),
                        outline=hex_to_rgba("#f59e0b"),
                        radius=20,
                    )
                    lbl = str(ev.parameters.get("headline") or ev.effect_id.replace("_", " ").upper())[:32]
                    f = fit_font(dr, lbl, cw - 40, int(min(w, h) * 0.042), bold=True)
                    dr.text((x1 + 20, y1 + ch // 2 - 14), lbl, font=f, fill=(255, 255, 255, 255))
            except Exception:  # noqa: BLE001
                continue
        frame = alpha_composite_bgr_over_rgba(frame, canvas)

    return frame


def render_storyboard_previews(
    storyboard: StoryboardDocument,
    registry: EffectRegistry,
    stitched_transcript: TranscriptDocument | None = None,
    visual_analysis: VisualAnalysisDocument | None = None,
    previews_dir: Path | None = None,
    *,
    subtitles_enabled: bool = True,
    subtitle_mode: str = "english_clause",
    visual_style_mode: str = "ai_all_combined",
) -> StoryboardDocument:
    """Render 3 progressive animation frames (`Entrance 20%`, `Mid-Motion 55%`, `Full Card 88%`) per Storyboard beat."""
    updated_beats: list[StoryboardBeat] = []
    stages = [(0.20, 6, "f1"), (0.55, 16, "f2"), (0.88, 26, "f3")]
    is_rich_mode = visual_style_mode != "simple_clean"
    max_w_ost = 5 if is_rich_mode else 3

    for idx, beat in enumerate(storyboard.beats):
        enriched_effects = []
        for pe in beat.planned_effects:
            if not subtitles_enabled and pe.effect_id in (
                "dynamic_captions",
                "glass_editorial_captions",
                "kinetic_dual_font_captions",
            ):
                continue
            reg = registry.get(pe.effect_id)
            raw_ost = pe.on_screen_text or pe.trigger_word or beat.caption_keywords
            if "|" in raw_ost:
                parts = [
                    (
                        sanitize_onscreen_text(x, max_words=3).upper()
                        if is_rich_mode
                        else simplify_for_five_year_old(x, max_words=2)
                    )
                    for x in raw_ost.split("|")
                    if x.strip()
                ]
                clean_ost = " | ".join(p for p in parts if p)
            elif is_rich_mode:
                clean_ost = sanitize_onscreen_text(raw_ost, max_words=max_w_ost).upper()
            else:
                clean_ost = simplify_for_five_year_old(raw_ost, max_words=3)
            anim_desc = pe.animation_description.strip() or (
                f"{reg.manifest.name}: {reg.manifest.ai_summary}" if reg else f"Animated {pe.effect_id}"
            )
            enriched_effects.append(
                pe.model_copy(
                    update={
                        "on_screen_text": clean_ost or pe.on_screen_text,
                        "animation_description": anim_desc,
                    }
                )
            )
        clean_cap = simplify_for_five_year_old(
            beat.caption_keywords or beat.english_summary or beat.spoken_text, max_words=max_w_ost
        )
        beat_clean = beat.model_copy(
            update={
                "planned_effects": enriched_effects,
                "caption_keywords": clean_cap,
            }
        )

        prev_path = beat_clean.preview_image_path
        motion_paths: list[str] = []
        if beat_clean.keyframe_path and Path(beat_clean.keyframe_path).is_file():
            raw_p = Path(beat_clean.keyframe_path)
            base_bgr = cv2.imread(str(raw_p))
            if base_bgr is not None:
                target_dir = previews_dir or raw_p.parent
                target_dir.mkdir(parents=True, exist_ok=True)
                for prog_val, f_num, suffix in stages:
                    out_jpg = target_dir / f"{beat_clean.beat_id}_vprev_{idx + 1:02d}_{suffix}.jpg"
                    rendered_bgr = _render_beat_frame_at_progress(
                        base_bgr,
                        prog_val,
                        f_num,
                        beat_clean,
                        registry,
                        stitched_transcript,
                        visual_analysis,
                        subtitles_enabled=subtitles_enabled,
                        subtitle_mode=subtitle_mode,
                    )
                    cv2.imwrite(str(out_jpg), rendered_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
                    motion_paths.append(str(out_jpg))
                if motion_paths:
                    prev_path = motion_paths[-1]

        updated_beats.append(
            beat_clean.model_copy(
                update={
                    "preview_image_path": prev_path,
                    "motion_preview_paths": motion_paths,
                }
            )
        )
    return storyboard.model_copy(update={"beats": updated_beats})


def _extract_beat_keyframe(video_path: Path, timestamp_sec: float, out_jpg: Path) -> str | None:
    if not video_path.is_file():
        return None
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return None
    try:
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        target_frame = max(0, int(round(timestamp_sec * fps)))
        cap.set(cv2.CAP_PROP_POS_FRAMES, target_frame)
        ok, frame = cap.read()
        if not ok:
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ok, frame = cap.read()
        if not ok:
            return None
        h, w = frame.shape[:2]
        max_dim = 560
        if max(w, h) > max_dim:
            scale = max_dim / float(max(w, h))
            frame = cv2.resize(frame, (max(2, int(round(w * scale))), max(2, int(round(h * scale)))))
        out_jpg.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out_jpg), frame, [int(cv2.IMWRITE_JPEG_QUALITY), 84])
        return str(out_jpg)
    finally:
        cap.release()


def _partition_candidate_beats(
    stitched_transcript: TranscriptDocument,
    visual_analysis: VisualAnalysisDocument | None,
    a_roll_path: Path,
    keyframes_dir: Path | None,
    duration_sec: float,
    *,
    editing_intensity: str = "medium",
) -> list[dict[str, Any]]:
    """Segment stitched transcript into intensity-tuned narrative beats paired with telemetry."""
    clip = stitched_transcript.clips[0] if stitched_transcript.clips else None
    words = clip.words if clip else []
    trans_spans = clip.translated_segments if clip else []
    raw_groups: list[tuple[float, float, str]] = []
    max_beat_span = 2.6 if editing_intensity == "high" else (3.6 if editing_intensity == "medium" else 5.0)
    min_sent_span = 1.1 if editing_intensity == "high" else 1.4

    if words:
        buf = []
        for idx, w in enumerate(words):
            buf.append(w)
            span = buf[-1].end_sec - buf[0].start_sec
            ends_sentence = w.text.rstrip().endswith((".", "!", "?"))
            if (ends_sentence and span >= min_sent_span) or span >= max_beat_span or idx == len(words) - 1:
                text = " ".join(tok.text for tok in buf).strip()
                raw_groups.append((buf[0].start_sec, max(buf[-1].end_sec, buf[0].start_sec + 0.5), text))
                buf = []
    else:
        step = max(2.0, duration_sec / max(1, min(4, int(duration_sec / 2.5))))
        cur = 0.0
        while cur < duration_sec - 0.3:
            end_s = min(duration_sec, cur + step)
            raw_groups.append((cur, end_s, f"Visual beat {len(raw_groups) + 1}"))
            cur = end_s

    is_portrait = bool(visual_analysis and visual_analysis.height > visual_analysis.width)
    candidates: list[dict[str, Any]] = []
    for idx, (s_sec, e_sec, spoken) in enumerate(raw_groups):
        upcoming = raw_groups[idx + 1][2] if idx + 1 < len(raw_groups) else ""
        mid = 0.5 * (s_sec + e_sec)
        framing = "medium_closeup"
        best_zone = "top_band" if is_portrait else "right_third"
        if visual_analysis and visual_analysis.frames:
            nearest = min(visual_analysis.frames, key=lambda f: abs(f.timestamp_sec - mid))
            framing = nearest.framing
            for sz in nearest.safe_zones:
                if is_portrait and sz.zone in ("left_third", "right_third"):
                    continue
                best_zone = sz.zone
                break

        en_parts = [
            sp.english_text
            for sp in trans_spans
            if sp.end_sec >= s_sec + 0.1 and sp.start_sec <= e_sec - 0.1 and sp.english_text
        ]
        en_meaning = " ".join(en_parts).strip()
        kw_hint = " ".join(extract_important_english_words(en_meaning or spoken, max_words=4)).upper()

        kf_path: str | None = None
        if keyframes_dir is not None:
            kf_path = _extract_beat_keyframe(a_roll_path, mid, keyframes_dir / f"beat_{idx + 1:02d}.jpg")

        candidates.append(
            {
                "beat_id": f"beat_{idx + 1:02d}",
                "start_sec": round(s_sec, 3),
                "end_sec": round(min(duration_sec, e_sec), 3),
                "spoken_text": spoken,
                "english_meaning": en_meaning or sanitize_onscreen_text(spoken, max_words=10),
                "suggested_caption_keywords": kw_hint,
                "upcoming_cue": upcoming,
                "framing": framing,
                "best_safe_zone": best_zone,
                "keyframe_path": kf_path,
            }
        )
    return candidates


def _pick_auto_preset_for_beat(
    beat_idx: int,
    text_source: str,
    visual_style_mode: str,
    valid_ids: set[str],
    learned_ids: list[str],
) -> str:
    """Select a diverse, colorful, context-matched effect ID when medium/high editing fills a beat."""
    import re

    has_num = bool(re.search(r"\d+", text_source))
    all_combined_pool = [
        *learned_ids,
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
        "ge_clean_os",
        "donut_ring_stat",
    ]
    fancy_pool = [
        *learned_ids,
        "lb_behind_head_word_tiles",
        "ge_metric_pulse",
        "ag_behind_head_badges",
        "ge_clean_os",
        "ec_behind_head_disc",
        "ge_result_card",
        "colorful_meter_bar",
        "am_behind_head_glass",
        "ge_step_deck",
        "donut_ring_stat",
        "ge_caption_news",
        "vs_split_pill",
        "glass_lower_third",
        "tegaki_handwriting_note",
    ]
    simple_pool = [
        "big_number_pop",
        "simple_good_bad_pill",
        "simple_step_badge",
        "rough_circle_highlight",
        "rough_marker_underline",
        "arrow_change_badge",
        "colorful_meter_bar",
    ]
    if has_num:
        cand_num = (
            "ag_bg_swap_price_counters"
            if visual_style_mode == "ai_all_combined" and "ag_bg_swap_price_counters" in valid_ids
            else ("donut_ring_stat" if visual_style_mode != "simple_clean" else "big_number_pop")
        )
        if cand_num in valid_ids:
            return cand_num

    chosen_src = (
        all_combined_pool
        if visual_style_mode == "ai_all_combined"
        else (simple_pool if visual_style_mode == "simple_clean" else fancy_pool)
    )
    pool = [eid for eid in chosen_src if eid in valid_ids]
    if not pool:
        pool = sorted(valid_ids)
    return pool[beat_idx % len(pool)]


def generate_storyboard(
    *,
    project_id: str,
    master_cut_version: int,
    a_roll_path: Path,
    stitched_transcript: TranscriptDocument,
    registry: EffectRegistry,
    visual_analysis: VisualAnalysisDocument | None = None,
    visual_analysis_version: int | None = None,
    keyframes_dir: Path | None = None,
    style_profile: str = "auto",
    media_pool: dict[str, Any] | None = None,
    subtitles_enabled: bool = True,
    subtitle_mode: str = "english_clause",
    editing_intensity: str = "medium",
    visual_style_mode: str = "ai_all_combined",
    learned_preferences_prompt: str = "",
    provider: AIProvider | None = None,
) -> StoryboardDocument:
    """Analyze bilingual spoken/upcoming words + safe-zone telemetry + Tier-1 Effects Index."""
    settings = get_settings()
    ai = provider or get_ai_provider()
    bilingual_st = ensure_stitched_clause_translations(stitched_transcript, provider=ai)
    system_prompt = PROMPT_PATH.read_text(encoding="utf-8")

    duration = (
        visual_analysis.duration_sec
        if visual_analysis
        else (bilingual_st.clips[0].duration_sec if bilingual_st.clips else 4.0)
    )
    vid_w = visual_analysis.width if visual_analysis else 1080
    vid_h = visual_analysis.height if visual_analysis else 1920
    orientation = "portrait_9_16" if vid_h > vid_w else "landscape_16_9"

    candidates = _partition_candidate_beats(
        bilingual_st,
        visual_analysis,
        a_roll_path,
        keyframes_dir,
        duration,
        editing_intensity=editing_intensity,
    )
    from app.services.hybrid_creative_copilot import format_compact_tier1_catalog

    tier1_index = format_compact_tier1_catalog(registry)

    intensity_directive = {
        "low": (
            "LOW / MINIMAL EDITING: Plan motion graphics sparingly—only on top 20-30% thesis moments (>=7s apart)."
        ),
        "medium": ("MEDIUM / BALANCED EDITING: Plan an engaging motion graphic, zoom, or B-roll every 3.5-5 seconds."),
        "high": (
            "HIGH / VIRAL RETENTION EDITING: Plan rich motion graphics, dynamic camera punch-ins, B-roll cutaways, "
            "or callouts on ALMOST EVERY BEAT (every 2-3s) so visual energy stays super engaging!"
        ),
    }.get(editing_intensity, "")

    if visual_style_mode == "ai_all_combined":
        style_directive = (
            "AI ALL-COMBINED SMART POOL (Visual + Audio Driven, Frequent Face-Background Separation): "
            "Choose the best skill from ALL suites (`ag_*`, `ec_*`, `lb_*`, `vl_*`, `am_*`, `gy_*`, `ge_*`, "
            "`learned_*`, and core plugins) based on each beat's visual scene and vocal/audio energy. "
            "FREQUENTLY use face-and-background separation (`behind_subject`) skills (`lb_behind_head_word_tiles`, "
            "`ag_behind_head_badges`, `ag_behind_head_google`, `ag_bg_swap_price_counters`, `ag_curved_halo_text`, "
            "`ec_behind_head_disc`, `vl_gold_place_title`, `am_behind_head_glass`, `gy_slit_red_title`, "
            "`gy_bw_plate_flicker`, `gy_sweep_bw_bands`, `gy_clone_rise_split`) on ~45-55% of speaker beats so "
            "bold text and graphics layer seamlessly BETWEEN the speaker and background."
        )
    elif visual_style_mode == "simple_clean":
        style_directive = (
            "SIMPLE & CLEAN KID-FRIENDLY STYLE: Favor crisp 1-3 word pills & badges (`big_number_pop`, "
            "`simple_good_bad_pill`, `simple_step_badge`, `rough_circle_highlight`, `arrow_change_badge`)."
        )
    else:
        style_directive = (
            f"RICH EDITORIAL STYLE ({visual_style_mode}): Favor high-impact presets matching `{visual_style_mode}`, "
            "frequently using `behind_subject` face-separated graphics whenever the speaker is on screen."
        )

    from app.services.creative_director import detect_speech_silence_gaps
    from app.services.hybrid_creative_copilot import (
        build_aesthetic_dna_prompt_block,
        select_fresh_aesthetic_dna,
    )

    silence_gaps = detect_speech_silence_gaps(
        bilingual_st,
        duration,
        visual_analysis=visual_analysis,
        min_gap_sec=1.5,
    )
    tr_sample = " ".join(
        (c.get("english_meaning") or c.get("spoken_text") or "") for c in candidates[:6]
    )
    aesthetic_dna, banned_recent_dna = select_fresh_aesthetic_dna(
        project_id=project_id,
        transcript_excerpt=tr_sample,
    )
    dna_block = build_aesthetic_dna_prompt_block(aesthetic_dna, banned_recent_dna, registry=registry)
    payload = {
        "project_id": project_id,
        "master_cut_version": master_cut_version,
        "visual_analysis_version": visual_analysis_version,
        "style_profile": style_profile,
        "editing_intensity": editing_intensity,
        "visual_style_mode": visual_style_mode,
        "aesthetic_dna": {
            "dna_id": aesthetic_dna.dna_id,
            "display_name": aesthetic_dna.display_name,
            "motion_feel": aesthetic_dna.motion_feel,
            "accent_hex": aesthetic_dna.accent_hex,
            "hero_effects": list(aesthetic_dna.hero_effects),
        },
        "orientation": orientation,
        "resolution": {"width": vid_w, "height": vid_h},
        "duration_sec": duration,
        "media_pool": media_pool or {"items": []},
        "silence_and_demo_gaps": silence_gaps,
        "candidate_beats": [
            {k: v for k, v in c.items() if k != "keyframe_path"} for c in candidates
        ],
        "tier1_effects_index_format": "id|category|track|summary|tags",
        "tier1_effects_index": tier1_index,
    }
    gap_directive = (
        "\n- SILENCE & LIVE DEMO GAPS: Inspect `silence_and_demo_gaps` while watching the video! "
        "Whenever a speech pause (`>= 1.5s`) shows a live product/screen/app/car demo "
        "(`gap_kind == 'live_product_or_screen_demo'`), DO NOT cover the live demo with unrelated/repeated B-roll "
        "— plan `ae_signal_flow_diagram` to illustrate the invisible step-by-step system chain happening on screen "
        "(e.g. VOICE MIC -> AI ENGINE -> CAR SYSTEM -> AC ON)!"
        if silence_gaps
        else ""
    )
    pref_block = (
        f"\n\nLEARNED USER EDITING PREFERENCES:\n{learned_preferences_prompt}\n" if learned_preferences_prompt else ""
    )
    user_prompt = (
        "Watch the stitched A-roll video and analyze the bilingual dialogue beats (`spoken_text` + `english_meaning`) "
        "alongside the compact Tier-1 Effects Index (`id|category|track|summary|tags`).\n"
        f"- {intensity_directive}\n"
        f"- {style_directive}"
        f"{gap_directive}"
        f"\n\n{dna_block}"
        f"{pref_block}\n\n"
        f"```json\n{json.dumps(payload, ensure_ascii=False, separators=(',', ':'))}\n```"
    )

    with api_cost_context(project_id, "storyboard"):
        storyboard = ai.analyze_video_structured(
            video_path=a_roll_path,
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            response_model=StoryboardDocument,
            model=settings.gemini_model_storyboard,
        )

    valid_ids = {item.id for item in registry.list_effects()}
    learned_ids = [eid for eid in sorted(valid_ids) if eid.startswith(("learned_", "trend_"))]
    kf_by_beat = {c["beat_id"]: c["keyframe_path"] for c in candidates}
    en_by_beat = {c["beat_id"]: c["english_meaning"] for c in candidates}
    cleaned_beats = []
    last_graphic_end = -99.0

    if editing_intensity == "high":
        min_graphic_gap = 0.4
        max_per_beat = 2
        auto_fill_every_n = 1
    elif editing_intensity == "medium":
        min_graphic_gap = 1.6 if duration >= 12.0 else (1.0 if duration >= 6.0 else 0.0)
        max_per_beat = 1
        auto_fill_every_n = 2
    else:
        min_graphic_gap = 7.0 if duration >= 15.0 else 3.5
        max_per_beat = 1
        auto_fill_every_n = 999

    _cta_ids = {"product_launch_cta", "subscribe_bell", "follow_cta", "ge_cta_card"}
    auto_broll_count = 0

    for b_idx, beat in enumerate(storyboard.beats):
        valid_planned = [pe for pe in beat.planned_effects if pe.effect_id in valid_ids]
        kept_planned: list[PlannedEffectSpec] = []
        graphics_in_beat = 0
        is_ending_beat = beat.end_sec >= max(0.0, duration - 6.0)
        for pe in valid_planned:
            # Never allow CTA buttons ("FOLLOW FOR MORE") in the middle of the story!
            is_cta = pe.effect_id in _cta_ids or any(
                kw in (pe.on_screen_text or "").upper() for kw in ("FOLLOW FOR MORE", "SUBSCRIBE NOW", "LINK IN BIO")
            )
            if is_cta and duration >= 10.0 and not is_ending_beat:
                continue
            reg_item = registry.get(pe.effect_id)
            if not reg_item:
                continue
            tr_name = reg_item.manifest.default_track
            if tr_name in ("motion_graphics", "3d_objects"):
                if graphics_in_beat >= max_per_beat or (beat.start_sec - last_graphic_end) < min_graphic_gap:
                    continue
                graphics_in_beat += 1
                last_graphic_end = beat.end_sec
            kept_planned.append(pe)

        en_txt = beat.english_summary or en_by_beat.get(beat.beat_id, "") or beat.spoken_text
        # Guarantee Medium & High modes deliver lively pattern interrupts (alternating graphics + B-roll)!
        if (
            not kept_planned
            and editing_intensity in ("medium", "high")
            and (beat.end_sec - beat.start_sec) >= 1.2
            and (b_idx % auto_fill_every_n == 0)
            and (beat.start_sec - last_graphic_end) >= min_graphic_gap
        ):
            use_broll_cutaway = (
                duration >= 16.0
                and b_idx >= 1
                and not is_ending_beat
                and auto_broll_count < 3
                and (b_idx % 4 == 2)
                and "b_roll_overlay" in valid_ids
            )
            if use_broll_cutaway:
                auto_broll_count += 1
                clean_topic = sanitize_onscreen_text(en_txt, max_words=8) or "modern lifestyle technology"
                kept_planned.append(
                    PlannedEffectSpec(
                        effect_id="b_roll_overlay",
                        placement="full_frame",
                        on_screen_text=sanitize_onscreen_text(en_txt, max_words=3).upper(),
                        ai_image_prompt=(
                            f"Editorial photorealistic vertical scene illustrating: {clean_topic}. "
                            "Dramatic cinematic lighting, shallow depth of field, crisp subject focus, zero text."
                        ),
                        animation_description="Cinematic B-roll visual cutaway with smooth Ken Burns camera motion",
                        intent_note=f"Auto-enriched B-roll pattern interrupt ({editing_intensity})",
                    )
                )
            else:
                chosen_id = _pick_auto_preset_for_beat(b_idx, en_txt, visual_style_mode, valid_ids, learned_ids)
                reg_chosen = registry.get(chosen_id)
                kept_planned.append(
                    PlannedEffectSpec(
                        effect_id=chosen_id,
                        placement="auto_safe_zone",
                        on_screen_text=sanitize_onscreen_text(
                            en_txt, max_words=4 if visual_style_mode == "fancy_colorful" else 3
                        ).upper(),
                        animation_description=(
                            reg_chosen.manifest.ai_summary if reg_chosen else f"Dynamic {chosen_id} visual highlight"
                        ),
                        intent_note=f"Auto-enriched for {editing_intensity} intensity ({visual_style_mode})",
                    )
                )
            last_graphic_end = beat.end_sec

        cleaned_beats.append(
            beat.model_copy(
                update={
                    "english_summary": en_txt,
                    "planned_effects": kept_planned,
                    "planned_sfx": (beat.planned_sfx[:2] if editing_intensity == "high" else beat.planned_sfx[:1])
                    if kept_planned
                    else [],
                    "keyframe_path": beat.keyframe_path or kf_by_beat.get(beat.beat_id),
                }
            )
        )

    result_sb = storyboard.model_copy(
        update={
            "project_id": project_id,
            "master_cut_version": master_cut_version,
            "visual_analysis_version": visual_analysis_version,
            "beats": cleaned_beats,
        }
    )
    return render_storyboard_previews(
        result_sb,
        registry=registry,
        stitched_transcript=bilingual_st,
        visual_analysis=visual_analysis,
        previews_dir=keyframes_dir,
        subtitles_enabled=subtitles_enabled,
        subtitle_mode=subtitle_mode,
        visual_style_mode=visual_style_mode,
    )
