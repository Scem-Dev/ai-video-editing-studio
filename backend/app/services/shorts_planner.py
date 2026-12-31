"""Multi-Short Planner AI Service: extracts maximum 1m (60s), 2m (120s), and 3m (180s) complete-story videos."""

from __future__ import annotations

import json
import re
from pathlib import Path

from app.ai import AIProvider, get_ai_provider
from app.config import get_settings
from app.core.cost_tracker import api_cost_context
from app.schemas.script import ScriptSegment
from app.schemas.shorts import DurationTier, PlannedShortVideo, ShortsPlanDocument
from app.schemas.transcript import TranscriptDocument
from app.services.multilingual_understanding import (
    deduplicate_repetitive_segments,
    ensure_bilingual_transcript,
)

PROMPT_PATH = Path(__file__).resolve().parent.parent / "ai" / "prompts" / "shorts_planner.md"


def _compute_total_speech_sec(transcript: TranscriptDocument) -> float:
    total = 0.0
    for clip in transcript.clips:
        silent = sum(s.duration_sec for s in clip.silences)
        total += max(0.0, clip.duration_sec - silent)
    return round(total, 2)


def _compute_tier_targets(total_speech_sec: float, clip_count: int) -> dict[str, int]:
    """Compute aggressive per-tier extraction targets so long shoots yield max 1m, 2m, and 3m stories."""
    mins = max(1.0, total_speech_sec / 60.0)
    n_1m = max(3, min(18, int(round(mins * 1.15)) + min(4, clip_count)))
    n_2m = max(2, min(10, int(round(mins * 0.55)) + (1 if mins >= 3.0 else 0)))
    n_3m = max(1, min(6, int(round(mins * 0.30)))) if mins >= 2.1 else 0
    return {"1_min": n_1m, "2_min": n_2m, "3_min": n_3m}


def _short_signature(short: PlannedShortVideo) -> tuple[str, ...]:
    """Build a coarse timestamp fingerprint to skip exact-duplicate cuts while allowing hook/content remixes."""
    sig: list[str] = [short.duration_tier]
    for seg in short.segments:
        if not seg.included:
            continue
        sel = next((t for t in seg.takes if t.take_id == seg.selected_take_id), seg.takes[0])
        sig.append(f"{sel.asset_id}:{round(sel.start_sec / 2.0)}-{round(sel.end_sec / 2.0)}")
    return tuple(sig)


def _resolve_tier_and_cap(
    declared_tier: str | None,
    est_dur: float,
    *,
    multi_tier_auto: bool,
    fallback_max_sec: int,
) -> tuple[DurationTier, int]:
    if not multi_tier_auto:
        if fallback_max_sec <= 60:
            return "1_min", fallback_max_sec
        if fallback_max_sec <= 90:
            return "1_5_min", fallback_max_sec
        if fallback_max_sec <= 120:
            return "2_min", fallback_max_sec
        return "3_min", fallback_max_sec

    if declared_tier == "1_min" and est_dur <= 64.0:
        return "1_min", 60
    if declared_tier == "1_5_min" and est_dur <= 95.0:
        return "1_5_min", 90
    if declared_tier == "2_min" and est_dur <= 126.0:
        return "2_min", 120
    if declared_tier == "3_min":
        return "3_min", 180

    if est_dur <= 62.0:
        return "1_min", 60
    if est_dur <= 122.0:
        return "2_min", 120
    return "3_min", 180


def _trim_segments_preserving_story_bounds(
    segments: list[ScriptSegment],
    seg_durations: list[float],
    cap_sec: int,
) -> tuple[list[ScriptSegment], float]:
    """Ensure Short stays within `cap_sec` while preserving Starting setup (#0) & Ending payoff (last)."""
    total = sum(seg_durations)
    if total <= cap_sec * 1.03 or len(segments) <= 2:
        return segments, total

    indices = list(range(len(segments)))
    # Drop late-middle tangent cuts (preserving opening #0, setup #1 when possible, and final payoff)
    while len(indices) > 2 and sum(seg_durations[i] for i in indices) > cap_sec:
        drop_pos = len(indices) - 2
        indices.pop(drop_pos)

    kept = [segments[i].model_copy(update={"order": new_ord}) for new_ord, i in enumerate(indices)]
    kept_dur = sum(seg_durations[i] for i in indices)
    return kept, kept_dur


def _merge_near_adjacent_same_clip_segments(
    segments: list[ScriptSegment],
    *,
    max_gap_sec: float = 2.2,
) -> list[ScriptSegment]:
    """Merge tiny unnecessary jump-cuts (<2.2s apart on the same source clip) into smooth continuous runs."""
    if len(segments) <= 1:
        return segments
    merged: list[ScriptSegment] = [segments[0]]
    for seg in segments[1:]:
        prev = merged[-1]
        p_sel = next((t for t in prev.takes if t.take_id == prev.selected_take_id), None)
        c_sel = next((t for t in seg.takes if t.take_id == seg.selected_take_id), None)
        if (
            p_sel is not None
            and c_sel is not None
            and p_sel.asset_id == c_sel.asset_id
            and -0.25 <= (c_sel.start_sec - p_sel.end_sec) <= max_gap_sec
            and c_sel.end_sec > p_sel.end_sec
        ):
            new_end = round(c_sel.end_sec, 3)
            new_takes = [
                t.model_copy(update={"end_sec": new_end}) if t.take_id == p_sel.take_id else t for t in prev.takes
            ]
            combined_txt = f"{prev.text.strip()} {seg.text.strip()}".strip()
            combined_en = f"{prev.english_translation.strip()} {seg.english_translation.strip()}".strip()
            merged[-1] = prev.model_copy(
                update={
                    "takes": new_takes,
                    "text": combined_txt,
                    "english_translation": combined_en,
                }
            )
        else:
            merged.append(seg)
    return [s.model_copy(update={"order": i}) for i, s in enumerate(merged)]


def _extend_segment_to_sentence_end(
    seg: ScriptSegment,
    clips_by_asset: dict[str, object],
    *,
    hard_max_end_sec: float | None = None,
    max_extend_sec: float = 4.5,
    tail_cushion_sec: float = 0.20,
    snap_start: bool = False,
) -> ScriptSegment:
    """Snap start/end cleanly to sentence boundaries + breath tail so words & endings are NEVER clipped."""
    sel = next((t for t in seg.takes if t.take_id == seg.selected_take_id), None)
    if sel is None:
        return seg
    clip_tr = clips_by_asset.get(sel.asset_id)
    words = getattr(clip_tr, "words", None) or []
    max_dur = float(getattr(clip_tr, "duration_sec", 0.0) or 0.0)
    if not words or max_dur <= 0.1:
        return seg
    cap_end = min(max_dur, hard_max_end_sec) if hard_max_end_sec is not None else max_dur

    new_start = sel.start_sec
    prefix_texts: list[str] = []
    if snap_start:
        first_idx = next((i for i, w in enumerate(words) if w.end_sec >= sel.start_sec - 0.05), None)
        if first_idx is not None and first_idx > 0:
            # Walk back up to 0.9s to start cleanly after previous sentence punctuation or pause
            for back_i in range(first_idx - 1, max(-1, first_idx - 6), -1):
                pw = words[back_i]
                if pw.text.rstrip().endswith((".", "!", "?", "।", "॥")):
                    break
                if sel.start_sec - pw.start_sec > 0.9:
                    break
                if words[back_i + 1].start_sec - pw.end_sec >= 0.45:
                    break
                new_start = max(0.0, pw.start_sec - 0.08)
                prefix_texts.insert(0, pw.text)

    inside = [w for w in words if w.start_sec >= new_start - 0.1 and w.end_sec <= sel.end_sec + 0.15]
    if not inside:
        return seg

    new_end = sel.end_sec
    extra_texts: list[str] = []
    last_idx = next((i for i, w in enumerate(words) if w.id == inside[-1].id), None)
    already_punctuated = inside[-1].text.rstrip().endswith((".", "!", "?", "।", "॥"))
    if not already_punctuated:
        if last_idx is not None:
            for j, nxt in enumerate(words[last_idx + 1 :], start=last_idx + 1):
                if nxt.end_sec - sel.end_sec > max_extend_sec:
                    break
                if nxt.end_sec > cap_end:
                    break
                if nxt.start_sec - new_end >= 0.75:
                    break
                next_word_after = words[j + 1] if (j + 1) < len(words) else None
                tail_lim = cap_end
                if next_word_after is not None and next_word_after.start_sec > nxt.end_sec:
                    tail_lim = min(tail_lim, max(nxt.end_sec + 0.05, next_word_after.start_sec - 0.06))
                new_end = min(tail_lim, nxt.end_sec + tail_cushion_sec)
                extra_texts.append(nxt.text)
                if nxt.text.rstrip().endswith((".", "!", "?", "।", "॥")):
                    break
    else:
        # Add clean tail breath cushion WITHOUT ever grabbing the start of the next sentence ("So...", "Next...")!
        tail_lim = cap_end
        if last_idx is not None and (last_idx + 1) < len(words):
            nxt_after = words[last_idx + 1]
            if nxt_after.start_sec > inside[-1].end_sec:
                tail_lim = min(tail_lim, max(inside[-1].end_sec + 0.05, nxt_after.start_sec - 0.06))
        new_end = min(tail_lim, max(min(sel.end_sec, tail_lim), inside[-1].end_sec + tail_cushion_sec))

    if abs(new_start - sel.start_sec) <= 0.03 and abs(new_end - sel.end_sec) <= 0.04:
        return seg
    updated_takes = [
        t.model_copy(update={"start_sec": round(new_start, 3), "end_sec": round(new_end, 3)})
        if t.take_id == sel.take_id
        else t
        for t in seg.takes
    ]
    new_txt = " ".join([*prefix_texts, seg.text.strip(), *extra_texts]).strip()
    return seg.model_copy(update={"takes": updated_takes, "text": new_txt})


def _extend_final_segment_to_sentence_end(
    segments: list[ScriptSegment],
    clips_by_asset: dict[str, object],
) -> list[ScriptSegment]:
    """Merge jarring micro-jumps & ensure NO segment start or ending chops mid-word/mid-clause."""
    if not segments:
        return segments
    smoothed = _merge_near_adjacent_same_clip_segments(segments, max_gap_sec=2.2)
    out: list[ScriptSegment] = []
    for idx, seg in enumerate(smoothed):
        is_first = idx == 0
        is_last = idx == len(smoothed) - 1
        hard_cap: float | None = None
        if not is_last:
            sel = next((t for t in seg.takes if t.take_id == seg.selected_take_id), None)
            nxt_seg = smoothed[idx + 1]
            nxt_sel = next((t for t in nxt_seg.takes if t.take_id == nxt_seg.selected_take_id), None)
            if sel and nxt_sel and sel.asset_id == nxt_sel.asset_id and nxt_sel.start_sec > sel.end_sec:
                hard_cap = max(sel.end_sec, nxt_sel.start_sec - 0.12)
        out.append(
            _extend_segment_to_sentence_end(
                seg,
                clips_by_asset,
                hard_max_end_sec=hard_cap,
                max_extend_sec=5.0 if is_last else 3.2,
                tail_cushion_sec=0.45 if is_last else 0.22,
                snap_start=is_first,
            )
        )
    return out


_VAGUE_OPENING_RE = re.compile(
    r"^\s*(?:so|and|but|then|this|that|they|it|here|there|actually|basically|meanwhile|"
    r"if\s+it|what\s+action|no\s+water|there\s+are\s+no\s+tokens|know\s+where\s+my\s+spot|"
    r"here\s+at\s+gate|as\s+soon\s+as\s+i\s+arrived|many\s+people\s+here)\b",
    re.IGNORECASE,
)


def _audit_and_enrich_cold_viewer_clarity(
    short: PlannedShortVideo,
    trimmed_segs: list[ScriptSegment],
    *,
    est_dur: float,
) -> dict[str, Any]:
    """Deterministic Cold-Viewer Clarity safety net: guarantees no Short ships with unexplained cold pronouns."""
    first_seg = trimmed_segs[0] if trimmed_segs else None
    open_en = ""
    if first_seg is not None:
        open_en = (first_seg.english_translation or first_seg.text or "").strip()
    if not open_en:
        open_en = (short.opening_setup or short.hook_line or "").strip()

    strategy = short.context_strategy
    clarity = float(short.cold_viewer_clarity_score)
    headline = (short.opening_context_headline or "").strip()
    location = (short.opening_context_location or "").strip()
    question = (short.opening_context_question or "").strip()
    rationale = (short.context_strategy_rationale or "").strip()
    missing = list(short.missing_context_facts or [])
    anchor_prepended = bool(short.anchor_clip_prepended) or any(
        "anchor" in (s.point_label or "").lower() for s in trimmed_segs[:1]
    )

    # Catch Shorts marked `native_clear` whose spoken opening actually starts with vague/unexplained references
    looks_vague = bool(_VAGUE_OPENING_RE.search(open_en)) or len(missing) > 0
    if strategy == "native_clear" and (looks_vague or clarity < 7.8):
        strategy = "anchor_plus_banner" if anchor_prepended else "context_banner_only"
        clarity = min(clarity, 6.8)
        if not rationale:
            rationale = (
                "Opening audio relies on prior shoot context — pinned 0-5s Context Banner ensures "
                "first-time viewers understand WHO/WHERE/WHAT instantly with zero added runtime."
            )

    # Guarantee crisp visual context headline whenever a non-native strategy is chosen
    if strategy != "native_clear" and not headline:
        raw_hl = (short.title or short.topic_summary or short.opening_setup or "").strip()
        words = [w for w in raw_hl.split() if w][:9]
        headline = " ".join(words)

    if not rationale:
        if strategy == "native_clear":
            rationale = "Spoken opening establishes WHO/WHERE/WHAT within the first 6 seconds."
        elif strategy == "anchor_clip_prepend":
            rationale = "Prepended a 3-5s establishing line from earlier in the shoot so the audio is self-contained."
        elif strategy == "anchor_plus_banner":
            rationale = "Combined a 3-5s establishing anchor clip with a pinned 0-5s context banner for maximum clarity."
        elif strategy == "voiceover_bridge_plus_banner":
            rationale = (
                "No establishing anchor line exists in raw clips — paired a 3s speaker-voice intro bridge "
                "with a 0-5s opening context banner."
            )
        else:
            rationale = "Pinned a 0-5s documentary context header so strangers grasp the story in 1 second with 0s added length."

    return {
        "cold_viewer_clarity_score": round(max(0.0, min(10.0, clarity)), 1),
        "missing_context_facts": missing[:5],
        "context_strategy": strategy,
        "context_strategy_rationale": rationale,
        "opening_context_location": location[:48],
        "opening_context_headline": headline[:88],
        "opening_context_question": question[:96],
        "anchor_clip_prepended": anchor_prepended,
    }


def _clamp_shorts_plan(
    plan: ShortsPlanDocument,
    transcript: TranscriptDocument,
    *,
    total_speech_sec: float,
) -> ShortsPlanDocument:
    durations = {clip.asset_id: clip.duration_sec for clip in transcript.clips}
    clips_by_asset = {clip.asset_id: clip for clip in transcript.clips}
    cleaned_shorts: list[PlannedShortVideo] = []

    for short in plan.shorts:
        valid_segments: list[ScriptSegment] = []
        seg_durs: list[float] = []
        for seg_idx, seg in enumerate(short.segments):
            valid_takes = []
            for take in seg.takes:
                max_dur = durations.get(take.asset_id)
                if max_dur is None or max_dur <= 0.05:
                    continue
                s_in = max(0.0, min(take.start_sec, max_dur - 0.05))
                s_out = max(s_in + 0.05, min(take.end_sec, max_dur))
                valid_takes.append(take.model_copy(update={"start_sec": round(s_in, 3), "end_sec": round(s_out, 3)}))
            if not valid_takes:
                continue
            sel_id = seg.selected_take_id
            if sel_id not in {t.take_id for t in valid_takes}:
                sel_id = valid_takes[0].take_id
            sel_take = next(t for t in valid_takes if t.take_id == sel_id)
            dur = max(0.05, sel_take.end_sec - sel_take.start_sec)
            seg_durs.append(dur)
            valid_segments.append(
                seg.model_copy(update={"order": seg_idx, "takes": valid_takes, "selected_take_id": sel_id})
            )

        if valid_segments:
            deduped_valid = deduplicate_repetitive_segments(valid_segments)
            deduped_durs = []
            for seg in deduped_valid:
                sel_take = next(t for t in seg.takes if t.take_id == seg.selected_take_id)
                deduped_durs.append(max(0.05, sel_take.end_sec - sel_take.start_sec))
            raw_sum = sum(deduped_durs)
            tier, tier_cap = _resolve_tier_and_cap(
                short.duration_tier,
                raw_sum,
                multi_tier_auto=plan.multi_tier_auto,
                fallback_max_sec=plan.max_duration_sec,
            )
            trimmed_segs, est_dur = _trim_segments_preserving_story_bounds(
                deduped_valid,
                deduped_durs,
                tier_cap,
            )
            trimmed_segs = _extend_final_segment_to_sentence_end(trimmed_segs, clips_by_asset)
            est_dur = sum(
                max(0.05, t.end_sec - t.start_sec)
                for s in trimmed_segs
                for t in s.takes
                if t.take_id == s.selected_take_id
            )
            # Re-check tier after trimming in case a 92s cut trimmed cleanly into <=60s
            tier, tier_cap = _resolve_tier_and_cap(
                tier,
                est_dur,
                multi_tier_auto=plan.multi_tier_auto,
                fallback_max_sec=plan.max_duration_sec,
            )

            hook_txt = short.hook_line.strip() or trimmed_segs[0].text.strip()
            setup_txt = short.opening_setup.strip() or hook_txt
            mid_segs = trimmed_segs[1:-1] if len(trimmed_segs) >= 3 else trimmed_segs[:1]
            mid_txt = short.middle_story.strip() or " ".join(s.text.strip() for s in mid_segs)[:160]
            payoff_txt = short.closing_payoff.strip() or trimmed_segs[-1].text.strip()
            arc_txt = short.story_arc_summary.strip() or (
                f"Start: {setup_txt[:42]} → Middle: {mid_txt[:48]} → End: {payoff_txt[:42]}"
            )
            # Strict Anti-Fragment Filter: drop ultra-thin (<18s), low-clarity (<5.0) fragments with no context bridge
            raw_has_bridge = bool(
                (short.opening_context_headline or "").strip()
                or (short.opening_context_question or "").strip()
                or short.anchor_clip_prepended
                or (short.voiceover_bridge_script_spoken or "").strip()
            )
            if est_dur < 18.0 and float(short.cold_viewer_clarity_score) < 5.0 and not raw_has_bridge:
                continue

            clarity_updates = _audit_and_enrich_cold_viewer_clarity(short, trimmed_segs, est_dur=est_dur)

            cleaned_shorts.append(
                short.model_copy(
                    update={
                        "short_id": f"short_{len(cleaned_shorts) + 1:02d}",
                        "duration_tier": tier,
                        "tier_max_sec": tier_cap,
                        "hook_line": hook_txt,
                        "opening_setup": setup_txt,
                        "middle_story": mid_txt,
                        "closing_payoff": payoff_txt,
                        "story_arc_summary": arc_txt,
                        "estimated_duration_sec": round(max(0.5, est_dur), 2),
                        "segments": trimmed_segs,
                        **clarity_updates,
                    }
                )
            )

    # Deduplicate exact-identical timestamp cuts (keeping hook remixes & multi-tier cuts!), then sort 1m -> 2m -> 3m
    seen_sigs: set[tuple[str, ...]] = set()
    unique_shorts: list[PlannedShortVideo] = []
    for sh in cleaned_shorts:
        sig = _short_signature(sh)
        if sig in seen_sigs:
            continue
        seen_sigs.add(sig)
        unique_shorts.append(sh)

    tier_rank = {"1_min": 0, "1_5_min": 1, "2_min": 2, "3_min": 3}
    unique_shorts.sort(
        key=lambda s: (
            tier_rank.get(s.duration_tier, 0),
            -round(
                0.45 * s.completeness_score + 0.35 * s.retention_score + 0.20 * s.cold_viewer_clarity_score,
                2,
            ),
        )
    )
    # Auto-assign clean series part labels when 3+ 1-min Shorts share the same shoot and lack explicit labels
    one_min_count = sum(1 for s in unique_shorts if s.duration_tier == "1_min")
    part_counter = 0
    final_shorts: list[PlannedShortVideo] = []
    for idx, s in enumerate(unique_shorts):
        series_lbl = (s.series_label or "").strip()
        if not series_lbl and one_min_count >= 3 and s.duration_tier == "1_min":
            part_counter += 1
            series_lbl = f"Part {part_counter}"
        final_shorts.append(
            s.model_copy(update={"short_id": f"short_{idx + 1:02d}", "series_label": series_lbl})
        )

    return plan.model_copy(
        update={
            "total_raw_speech_sec": total_speech_sec,
            "shorts": final_shorts,
        }
    )


def generate_shorts_plan(
    transcript: TranscriptDocument,
    transcript_version: int,
    *,
    num_shorts: int | None = None,
    max_duration_sec: int = 180,
    multi_tier_auto: bool | None = None,
    clip_visual_intel: list[dict] | None = None,
    learned_preferences_prompt: str = "",
    project_brief: dict[str, str] | None = None,
    provider: AIProvider | None = None,
) -> ShortsPlanDocument:
    """Extract MAXIMUM complete-story videos across 1m (60s), 2m (120s), & 3m (180s), allowing hook/content remixes."""
    settings = get_settings()
    ai = provider or get_ai_provider()
    enriched_tr = ensure_bilingual_transcript(transcript, provider=ai)
    system_prompt = PROMPT_PATH.read_text(encoding="utf-8")
    total_speech_sec = _compute_total_speech_sec(enriched_tr)
    target_count = int(num_shorts) if (num_shorts is not None and num_shorts > 0) else 0

    # Default to multi-tier (Max 1m + Max 2m + Max 3m together) whenever Auto count is chosen unless explicitly false
    use_multi_tier = multi_tier_auto if multi_tier_auto is not None else (target_count == 0 and max_duration_sec >= 120)
    effective_max_sec = 180 if use_multi_tier else max_duration_sec
    tier_targets = _compute_tier_targets(total_speech_sec, len(enriched_tr.clips))

    payload = {
        "project_id": enriched_tr.project_id,
        "transcript_version": transcript_version,
        "target_short_count": target_count,
        "multi_tier_auto": use_multi_tier,
        "tier_target_minimums": tier_targets if use_multi_tier else {},
        "total_raw_speech_sec": total_speech_sec,
        "max_duration_sec": effective_max_sec,
        "clips": [c.model_dump(mode="json") for c in enriched_tr.clips],
        "clip_visual_intelligence": clip_visual_intel or [],
    }

    if use_multi_tier:
        t1, t2, t3 = tier_targets["1_min"], tier_targets["2_min"], tier_targets["3_min"]
        t3_note = (
            f"AND at least {t3} rich 3-Min (`duration_tier='3_min'`, 125–180s) deep-dive master stories"
            if t3 > 0
            else "and 3-Min (`duration_tier='3_min'`, <=180s) deep-dives if footage supports them"
        )
        count_instruction = (
            f"MAXIMUM STORY EXTRACTION MODE: Analyze the ENTIRE shoot ({total_speech_sec:.1f}s speech across "
            f"{len(transcript.clips)} clip(s)) and extract the MAXIMUM possible number of standalone complete-story "
            f"videos across ALL THREE duration buckets together: "
            f"aim for at least {t1} crisp 1-Min (`duration_tier='1_min'`, 28–60s) Reels, "
            f"at least {t2} complete 2-Min (`duration_tier='2_min'`, 65–120s) Videos, {t3_note}! "
            "INTENTIONAL REUSE IS ENCOURAGED: you MAY freely reuse overlapping footage across different videos "
            "(e.g., same winning hook + different proof/content, same story + alternative sharper hook, and both "
            "tight 1-min single-point cuts + full 2-min/3-min master arcs) to maximize total publishable videos!"
        )
    elif target_count == 0:
        count_instruction = (
            f"MAXIMUM STORY EXTRACTION MODE: Analyze the ENTIRE shoot ({total_speech_sec:.1f}s speech across "
            f"{len(transcript.clips)} clip(s)) and extract the MAXIMUM number of standalone complete-story videos "
            f"(each strictly <= {effective_max_sec}s). Reusing hooks or core content in fresh combinations across "
            "different videos is encouraged!"
        )
    else:
        count_instruction = (
            f"Analyze the ENTIRE shoot and plan up to {target_count} standalone complete-story videos "
            f"(each strictly <= {effective_max_sec}s). Reusing hooks or shared context across videos is allowed."
        )

    brief = {k: str(v).strip() for k, v in (project_brief or {}).items() if str(v or "").strip()}
    brief_block = (
        "\nMANDATORY PROJECT BRIEF "
        "(use these EXACT spellings for titles, hooks, and brand references — NEVER misspell!):\n"
        + "\n".join(f"- {k.replace('_', ' ').title()}: {v}" for k, v in brief.items())
        + "\n"
        if brief
        else ""
    )
    pref_block = f"\nLEARNED USER PREFERENCES:\n{learned_preferences_prompt}\n" if learned_preferences_prompt else ""
    user_prompt = (
        f"{count_instruction} "
        "Use `clip_visual_intelligence` (`shot_type`, `subjects`, `emotions`, `learned_facts`) alongside transcripts "
        "so multi-person interactions and reaction shots are included naturally. "
        "Every single video MUST be crystal-clear as a complete story with an appropriate Starting (`opening_setup`), "
        "cohesive Middle Story (`middle_story`), and resolved Ending (`closing_payoff`) within its time limit. "
        "CRITICAL OPENING HOOK RULE: NEVER start a variation mid-thought, with an orphan answer fragment, or "
        "with an unresolved pronoun/demonstrative reference (e.g., NEVER open cold with 'So, we already have "
        "that feature.', 'Definitely not me.', 'Plus, I won't...', 'Because of this...', or 'That's why...') "
        "without keeping the preceding setup question/sentence so frame 1 makes 100% standalone sense to a cold viewer! "
        "CRITICAL: Inventory all logical points in `key_points_covered` first—if a multi-point list is discussed "
        "(even in Tamil/Hindi/Tanglish/Hinglish where Point #1 omits 'First'), NEVER keep Points #2/#3 while "
        f"missing Point #1! Eliminate repetitive phrasing inside a single video and trim throat-clearing openers."
        f"{brief_block}{pref_block}\n\n"
        f"```json\n{json.dumps(payload, ensure_ascii=False, indent=2)}\n```"
    )

    with api_cost_context(enriched_tr.project_id, "shorts_planner"):
        plan = ai.generate_structured(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            response_model=ShortsPlanDocument,
            model=settings.gemini_model_script_director,
        )

    # Pass-2 Automatic Story Expansion (cheap Flex Flash!): if multi-tier Auto returned fewer stories than the shoot
    # can support (or left 1m/2m/3m buckets under-filled), mine missed stories + hook/content remixes automatically!
    is_mock_ai = ai.__class__.__name__ == "MockAIProvider" or settings.ai_provider.lower() == "mock"
    if use_multi_tier and target_count == 0 and not is_mock_ai and total_speech_sec >= 120.0:
        cur_1m = sum(1 for s in plan.shorts if s.duration_tier == "1_min")
        cur_2m = sum(1 for s in plan.shorts if s.duration_tier in ("1_5_min", "2_min"))
        cur_3m = sum(1 for s in plan.shorts if s.duration_tier == "3_min")
        need_1m = max(0, tier_targets["1_min"] - cur_1m)
        need_2m = max(0, tier_targets["2_min"] - cur_2m)
        need_3m = max(0, tier_targets["3_min"] - cur_3m)
        if (need_1m + need_2m + need_3m) >= 3 or (tier_targets["3_min"] > 0 and cur_3m == 0):
            already_summary = [
                {
                    "title": s.title,
                    "tier": s.duration_tier,
                    "hook": s.hook_line[:90],
                    "dur_sec": s.estimated_duration_sec,
                }
                for s in plan.shorts
            ]
            already_json = json.dumps(already_summary, ensure_ascii=False)
            expand_prompt = (
                "PASS-2 MAXIMUM STORY EXTRACTION (GAP-FILLER & REMIX MINER):\n"
                f"Pass 1 already produced {len(plan.shorts)} video(s): {already_json}\n"
                f"We STILL need MORE distinct complete-story videos from this {total_speech_sec:.0f}s shoot:\n"
                f"- Add up to {max(2, need_1m)} MORE `1_min` (28–60s) Reels (mine untouched speakers/tips/stats, "
                "AND create hook/content remixes like 'same hook + new example' or 'same story + sharper hook')!\n"
                f"- Add up to {max(1, need_2m)} MORE `2_min` (65–120s) complete multi-point Videos!\n"
                + (
                    f"- Add up to {max(1, need_3m)} MORE `3_min` (125–180s) deep-dive full-arc Videos!\n"
                    if tier_targets["3_min"] > 0
                    else ""
                )
                + "Return ONLY the NEW additional videos (do not duplicate identical Pass-1 cuts). "
                "Every video must use real transcript timestamps and a complete Start -> Middle -> Ending.\n\n"
                f"```json\n{json.dumps(payload, ensure_ascii=False, indent=2)}\n```"
            )
            try:
                with api_cost_context(enriched_tr.project_id, "shorts_planner"):
                    extra_plan = ai.generate_structured(
                        system_prompt=system_prompt,
                        user_prompt=expand_prompt,
                        response_model=ShortsPlanDocument,
                        model=settings.gemini_model_storyboard,
                    )
                if extra_plan.shorts:
                    plan = plan.model_copy(
                        update={
                            "shorts": [*plan.shorts, *extra_plan.shorts],
                            "planning_notes": (
                                f"{plan.planning_notes} | Pass-2 expansion added {len(extra_plan.shorts)} "
                                "additional 1m/2m/3m stories & hook remixes."
                            ).strip(" |"),
                        }
                    )
            except Exception:  # noqa: BLE001
                pass

    plan = plan.model_copy(
        update={
            "project_id": enriched_tr.project_id,
            "transcript_version": transcript_version,
            "target_short_count": target_count,
            "multi_tier_auto": use_multi_tier,
            "max_duration_sec": effective_max_sec,
        }
    )
    return _clamp_shorts_plan(plan, enriched_tr, total_speech_sec=total_speech_sec)
