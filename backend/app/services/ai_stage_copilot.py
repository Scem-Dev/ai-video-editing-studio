"""Interactive AI Co-Pilot for Stage 2 (Script & Multi-Short Edits) & Stage 4A (Storyboard + Reference Style Edits).

Supports natural-language prompts + reference images/videos across stages:
- Stage 2 examples:
  * "there is a point where he talks about networking, add that to the first video and bring it under 1 min"
  * "when the speaker asks for Yuvaraj, include the clip that covers him at that point"
  * "remove the space where the speaker repeats 'yaare kekanum yaare kekanum' in tamil, one time is enough"
- Stage 4A examples:
  * "change beat 2 to a glowing neon comparison card like this uploaded reference image and remember this style"
  * "make animations much more colorful and energetic across all beats"
"""

from __future__ import annotations

import json
import re
import uuid
from pathlib import Path
from typing import Any

from app.ai import AIProvider, get_ai_provider
from app.config import get_settings
from app.core.caption_curator import sanitize_onscreen_text, transliterate_word_to_phonetic_latin
from app.core.cost_tracker import api_cost_context
from app.core.storage import StorageManager
from app.schemas.script import ScriptProposalDocument, ScriptSegment, TakeOption
from app.schemas.shorts import PlannedShortVideo, ShortsPlanDocument
from app.schemas.storyboard import PlannedEffectSpec, StoryboardBeat, StoryboardDocument
from app.schemas.transcript import TranscriptDocument
from app.schemas.visual_analysis import VisualAnalysisDocument
from app.services.clip_intelligence import query_and_enrich_clip_intelligence
from app.services.effect_registry import EffectRegistry
from app.services.multilingual_understanding import ensure_bilingual_transcript
from app.services.skill_evolution import (
    get_active_preferences_prompt,
    record_learned_preference,
    record_skill_usage,
    synthesize_learned_graphic_skill,
)
from app.services.storyboard_agent import render_storyboard_previews


def _canonical_phonetic(token: str) -> str:
    """Fuzzy-normalize Tamil/Hindi/English phonetic spellings (`yaare` == `yaarai`, `kekanum` == `kaetkanum`)."""
    lat = transliterate_word_to_phonetic_latin(token).lower()
    s = re.sub(r"[^a-z0-9]", "", lat)
    s = (
        s.replace("aa", "a")
        .replace("ee", "i")
        .replace("oo", "u")
        .replace("ae", "e")
        .replace("ai", "e")
        .replace("tk", "k")
        .replace("kk", "k")
        .replace("tt", "t")
        .replace("pp", "p")
        .replace("nn", "n")
        .replace("mm", "m")
        .replace("ll", "l")
    )
    return re.sub(r"([a-z])\1+", r"\1", s)


def _parse_duration_limit_from_prompt(prompt: str) -> float | None:
    low = prompt.lower()
    m_sec = re.search(r"(?:under|within|below|max|less than)\s*(\d+(?:\.\d+)?)\s*(?:sec|secs|second|seconds|s)\b", low)
    if m_sec:
        return max(15.0, min(180.0, float(m_sec.group(1))))
    m_min = re.search(r"(?:under|within|below|max|less than|in)\s*(\d+(?:\.\d+)?)\s*(?:min|mins|minute|minutes)\b", low)
    if m_min:
        return max(15.0, min(180.0, float(m_min.group(1)) * 60.0))
    return None


def _detect_repeated_spans_in_transcript(
    transcript: TranscriptDocument,
    prompt: str,
) -> tuple[list[str], list[tuple[str, float, float]]]:
    """Locate repeated spoken Tamil/Hindi/English phrase words & time spans (`(asset_id, start_sec, end_sec)`)."""
    low_p = prompt.lower()
    wants_dedup = any(
        kw in low_p
        for kw in ("repeat", "repeats", "repeated", "twice", "one time", "once", "remove the space", "duplicate")
    )
    if not wants_dedup:
        return [], []

    # Extract quoted target phrase if user wrote e.g. "yaare kekanum"
    quoted = re.findall(r"[\"']([^\"']{3,80})[\"']", prompt)
    target_keys: list[str] = []
    if quoted:
        raw_q_words = quoted[0].split()
        raw_keys = [_canonical_phonetic(w) for w in raw_q_words if _canonical_phonetic(w)]
        # If user typed the doubled phrase `"yaare kekanum yaare kekanum"`, reduce to base phrase `"yaare kekanum"`!
        half = len(raw_keys) // 2
        if half >= 1 and raw_keys[:half] == raw_keys[half : half * 2]:
            target_keys = raw_keys[:half]
        else:
            target_keys = raw_keys

    excluded_ids: list[str] = []
    cut_holes: list[tuple[str, float, float]] = []

    for clip in transcript.clips:
        words = clip.words
        if len(words) < 2:
            continue
        canon = [_canonical_phonetic(w.text) for w in words]

        if target_keys:
            k_len = len(target_keys)
            occ_indices: list[int] = []
            i = 0
            while i <= len(words) - k_len:
                window = canon[i : i + k_len]
                # Exact or prefix/edit-1 match on canonical phonetic tokens
                matches_all = all(
                    w_c == t_c or (len(w_c) >= 3 and len(t_c) >= 3 and (w_c[:3] == t_c[:3]))
                    for w_c, t_c in zip(window, target_keys, strict=False)
                )
                if matches_all:
                    occ_indices.append(i)
                    i += k_len
                else:
                    i += 1
            # Keep the first occurrence; mark back-to-back or nearby duplicate occurrences (`<= 12s` apart) for removal!
            if len(occ_indices) >= 2:
                anchor_end = words[occ_indices[0] + k_len - 1].end_sec
                for dup_i in occ_indices[1:]:
                    dup_start = words[dup_i].start_sec
                    dup_end = words[dup_i + k_len - 1].end_sec
                    if dup_start - anchor_end <= 14.0:
                        for wi in range(dup_i, dup_i + k_len):
                            excluded_ids.append(words[wi].id)
                        cut_holes.append((clip.asset_id, dup_start, dup_end))
                        anchor_end = dup_end
        else:
            # Generic consecutive 2-to-4 word immediate stutter/repeat finder
            for n_sz in (4, 3, 2):
                i = 0
                while i <= len(words) - 2 * n_sz:
                    first = canon[i : i + n_sz]
                    second = canon[i + n_sz : i + 2 * n_sz]
                    if all(len(x) >= 2 for x in first) and first == second:
                        dup_s = words[i + n_sz].start_sec
                        dup_e = words[i + 2 * n_sz - 1].end_sec
                        if dup_s - words[i + n_sz - 1].end_sec <= 2.5:
                            for wi in range(i + n_sz, i + 2 * n_sz):
                                excluded_ids.append(words[wi].id)
                            cut_holes.append((clip.asset_id, dup_s, dup_e))
                            i += 2 * n_sz
                            continue
                    i += 1

    return sorted(set(excluded_ids)), cut_holes


def _carve_holes_from_segments(
    segments: list[ScriptSegment],
    cut_holes: list[tuple[str, float, float]],
    transcript: TranscriptDocument,
) -> list[ScriptSegment]:
    """Surgically split or trim `ScriptSegment` takes around repeated-phrase `cut_holes`."""
    if not cut_holes:
        return segments

    words_by_asset = {c.asset_id: c.words for c in transcript.clips}
    new_segments: list[ScriptSegment] = []

    for seg in segments:
        sel = next((t for t in seg.takes if t.take_id == seg.selected_take_id), seg.takes[0])
        overlapping = [
            (hs, he)
            for (aid, hs, he) in cut_holes
            if aid == sel.asset_id and he > sel.start_sec + 0.04 and hs < sel.end_sec - 0.04
        ]
        if not overlapping:
            new_segments.append(seg)
            continue

        # Carve out every repeated hole from `[sel.start_sec, sel.end_sec]`
        intervals = [(sel.start_sec, sel.end_sec)]
        for hs, he in sorted(overlapping):
            next_iv: list[tuple[float, float]] = []
            for st, en in intervals:
                if he <= st or hs >= en:
                    next_iv.append((st, en))
                else:
                    if hs - st >= 0.20:
                        next_iv.append((st, round(hs - 0.02, 3)))
                    if en - he >= 0.20:
                        next_iv.append((round(he + 0.02, 3), en))
            intervals = next_iv

        for part_idx, (pst, pen) in enumerate(intervals):
            c_words = [
                w.text
                for w in words_by_asset.get(sel.asset_id, [])
                if pst - 0.05 <= 0.5 * (w.start_sec + w.end_sec) <= pen + 0.05
            ]
            sub_txt = " ".join(c_words).strip() or seg.text
            tid = sel.take_id if part_idx == 0 else f"{sel.take_id}_clean{part_idx + 1}"
            sid = seg.segment_id if part_idx == 0 else f"{seg.segment_id}_p{part_idx + 1}"
            new_take = sel.model_copy(update={"take_id": tid, "start_sec": round(pst, 3), "end_sec": round(pen, 3)})
            new_segments.append(
                seg.model_copy(
                    update={
                        "segment_id": sid,
                        "selected_take_id": tid,
                        "text": sub_txt,
                        "takes": [new_take],
                    }
                )
            )

    return [s.model_copy(update={"order": idx}) for idx, s in enumerate(new_segments)]


def _segment_duration(seg: ScriptSegment) -> float:
    if not seg.included:
        return 0.0
    tk = next((t for t in seg.takes if t.take_id == seg.selected_take_id), seg.takes[0])
    return max(0.0, tk.end_sec - tk.start_sec)


def _enforce_duration_budget_on_segments(
    segments: list[ScriptSegment],
    max_sec: float,
    protected_segment_ids: set[str],
) -> list[ScriptSegment]:
    """Bring total included segment duration <= `max_sec` while protecting hook, payoff, and newly added clips!"""
    total = sum(_segment_duration(s) for s in segments)
    if total <= max_sec:
        return segments

    out = list(segments)
    # Protect index 0 (opening hook), index -1 (closing payoff), and explicitly added segments
    for idx in range(len(out) - 2, 0, -1):
        if total <= max_sec:
            break
        seg = out[idx]
        if not seg.included or seg.segment_id in protected_segment_ids:
            continue
        dur = _segment_duration(seg)
        out[idx] = seg.model_copy(update={"included": False})
        total -= dur

    # If still slightly over `max_sec` (e.g. only 2 long segments), trim the longest non-protected take slightly
    if total > max_sec and out:
        excess = total - max_sec
        for idx, seg in enumerate(out):
            if not seg.included:
                continue
            tk = next((t for t in seg.takes if t.take_id == seg.selected_take_id), seg.takes[0])
            dur = tk.end_sec - tk.start_sec
            if dur - excess >= 2.0:
                trimmed = tk.model_copy(update={"end_sec": round(tk.end_sec - excess, 3)})
                out[idx] = seg.model_copy(
                    update={"takes": [trimmed if t.take_id == tk.take_id else t for t in seg.takes]}
                )
                break

    return [s.model_copy(update={"order": i}) for i, s in enumerate(out)]


def _ensure_matched_clips_present(
    segments: list[ScriptSegment],
    intel_matches: list[dict[str, Any]],
    asset_durations: dict[str, float],
    prompt: str,
) -> tuple[list[ScriptSegment], set[str]]:
    """Ensure top clip-intelligence match requested by user ('add/include ...') is present in `segments`."""
    low = prompt.lower()
    wants_add = any(w in low for w in ("add", "include", "missing", "bring", "cover", "insert", "put"))
    added_ids: set[str] = set()
    if not wants_add or not intel_matches:
        return segments, added_ids

    for match in intel_matches[:2]:
        aid = str(match["asset_id"])
        ms = float(match["start_sec"])
        me = float(match["end_sec"])
        max_d = asset_durations.get(aid, me)
        ms = max(0.0, min(ms, max(0.0, max_d - 0.2)))
        me = max(ms + 0.2, min(me, max_d))

        already = any(
            s.included
            and any(
                t.asset_id == aid and t.end_sec > ms + 0.3 and t.start_sec < me - 0.3
                for t in s.takes
                if t.take_id == s.selected_take_id
            )
            for s in segments
        )
        if already:
            continue

        seg_id = f"seg_ai_{uuid.uuid4().hex[:6]}"
        take_id = f"tk_ai_{uuid.uuid4().hex[:6]}"
        summary_txt = str(match.get("summary") or "Added clip segment")
        new_seg = ScriptSegment(
            segment_id=seg_id,
            order=max(0, len(segments) - 1),
            take_group_id=f"grp_{seg_id}",
            selected_take_id=take_id,
            point_label=f"Added: {', '.join(match.get('matched_terms', [])[:2]).title() or 'Requested Clip'}",
            text=summary_txt,
            english_translation=summary_txt,
            takes=[
                TakeOption(
                    take_id=take_id,
                    asset_id=aid,
                    start_sec=round(ms, 3),
                    end_sec=round(me, 3),
                    rank=1,
                    quality_score=0.95,
                    flags=[],
                    reason=f"Added from clip intelligence for user prompt: {prompt[:80]}",
                )
            ],
            included=True,
        )
        # Insert right before closing payoff if >=2 segments, else append
        insert_pos = max(1, len(segments) - 1) if len(segments) >= 2 else len(segments)
        segments = [*segments[:insert_pos], new_seg, *segments[insert_pos:]]
        added_ids.add(seg_id)
        break

    return [s.model_copy(update={"order": i}) for i, s in enumerate(segments)], added_ids


def _resolve_target_short_indices(
    shorts: list[PlannedShortVideo], prompt: str, target_short_id: str | None
) -> list[int]:
    if not shorts:
        return []
    if target_short_id and target_short_id != "all":
        for idx, sh in enumerate(shorts):
            if sh.short_id == target_short_id:
                return [idx]
    low = prompt.lower()
    picked: list[int] = []
    if re.search(r"\b(?:first|1st|short\s*1|video\s*1)\b", low):
        picked.append(0)
    if re.search(r"\b(?:second|2nd|short\s*2|video\s*2)\b", low) and len(shorts) > 1:
        picked.append(1)
    if re.search(r"\b(?:third|3rd|short\s*3|video\s*3)\b", low) and len(shorts) > 2:
        picked.append(2)
    return picked if picked else [0]


def apply_script_ai_prompt(
    *,
    project_id: str,
    prompt: str,
    transcript: TranscriptDocument,
    assets: list[Any],
    shorts_plan: ShortsPlanDocument | None = None,
    script_proposal: ScriptProposalDocument | None = None,
    target_short_id: str | None = None,
    reference_paths: list[Path] | None = None,
    remember_preference: bool = True,
    storage: StorageManager | None = None,
    provider: AIProvider | None = None,
) -> dict[str, Any]:
    """Edit `ShortsPlanDocument` and/or `ScriptProposalDocument` via natural language + deep clip intelligence!"""
    settings = get_settings()
    ai = provider or get_ai_provider()
    store = storage or StorageManager()
    bilingual_tr = ensure_bilingual_transcript(transcript, provider=ai)
    asset_durations = {c.asset_id: float(c.duration_sec or 0.0) for c in bilingual_tr.clips}
    for a in assets:
        if getattr(a, "duration_sec", None):
            asset_durations[a.id] = float(a.duration_sec)

    # 1. Query & self-update per-clip visual/speech intelligence store
    intel_result = query_and_enrich_clip_intelligence(
        project_id=project_id,
        query=prompt,
        assets=assets,
        transcript=bilingual_tr,
        storage=store,
        provider=ai,
    )
    excluded_word_ids, cut_holes = _detect_repeated_spans_in_transcript(bilingual_tr, prompt)
    dur_cap = _parse_duration_limit_from_prompt(prompt)
    learned_prefs = get_active_preferences_prompt(stage="script")

    if remember_preference and any(
        w in prompt.lower()
        for w in ("always", "never", "one time is enough", "dont repeat", "don't repeat", "keep under")
    ):
        record_learned_preference(prompt, stage="script")

    updated_shorts_plan: ShortsPlanDocument | None = None
    updated_proposal: ScriptProposalDocument | None = None
    summary_notes: list[str] = []

    # 2A. Edit Multi-Short Plan if active
    if shorts_plan and shorts_plan.shorts:
        target_indices = _resolve_target_short_indices(shorts_plan.shorts, prompt, target_short_id)
        new_shorts = list(shorts_plan.shorts)

        for t_idx in target_indices:
            sh = new_shorts[t_idx]
            segs = list(sh.segments)

            # Optional Gemini structured refinement first when live AI is enabled
            if ai.__class__.__name__ != "MockAIProvider" and settings.ai_provider.lower() != "mock":
                handles = []
                try:
                    with api_cost_context(project_id, "script_copilot"):
                        for rp in (reference_paths or [])[:2]:
                            if rp and Path(rp).is_file():
                                ext = Path(rp).suffix.lower()
                                mime = "video/mp4" if ext in (".mp4", ".mov", ".webm") else "image/jpeg"
                                handles.append(ai.upload_media(Path(rp), mime_type=mime))
                        sys_p = (
                            "You are an expert bilingual Tamil/Hindi/English Short-Form Story Editor. "
                            "Modify the given `PlannedShortVideo` strictly following the user's editing request, "
                            "using ONLY real `asset_id` and `[start_sec, end_sec]` timestamps from the raw clips and "
                            "clip intelligence matches. Preserve a clear opening hook, middle, and closing payoff."
                        )
                        usr_payload = {
                            "user_edit_request": prompt,
                            "duration_limit_sec": dur_cap or sh.tier_max_sec,
                            "learned_preferences": learned_prefs,
                            "target_short": sh.model_dump(mode="json"),
                            "clip_intelligence_matches": intel_result["matches"][:10],
                            "raw_clips": [
                                {
                                    "asset_id": c.asset_id,
                                    "duration_sec": c.duration_sec,
                                    "english_translation": c.english_translation,
                                    "translated_segments": [
                                        s.model_dump(mode="json") for s in c.translated_segments[:40]
                                    ],
                                }
                                for c in bilingual_tr.clips
                            ],
                        }
                        usr_json = json.dumps(usr_payload, ensure_ascii=False, indent=2)
                        ai_sh = ai.generate_structured(
                            system_prompt=sys_p,
                            user_prompt=f"Apply user script edit:\n```json\n{usr_json}\n```",
                            response_model=PlannedShortVideo,
                            model=settings.gemini_model_script_director,
                            media=handles if handles else None,
                            max_retries=2,
                        )
                        segs = list(ai_sh.segments)
                        sh = ai_sh.model_copy(update={"short_id": sh.short_id})
                except Exception:  # noqa: BLE001
                    pass
                finally:
                    for h_i in handles:
                        ai.cleanup_media(h_i)

            # Deterministic surgical guarantees: add matched missing clip, carve repeated phrase holes, clamp duration!
            segs, added_ids = _ensure_matched_clips_present(segs, intel_result["matches"], asset_durations, prompt)
            segs = _carve_holes_from_segments(segs, cut_holes, bilingual_tr)
            if dur_cap is not None:
                segs = _enforce_duration_budget_on_segments(segs, dur_cap, added_ids)

            est_dur = round(max(0.5, sum(_segment_duration(s) for s in segs)), 2)
            tier_max = int(dur_cap) if dur_cap is not None else sh.tier_max_sec
            tier_lbl: Any = (
                "1_min"
                if tier_max <= 65
                else ("1_5_min" if tier_max <= 95 else ("2_min" if tier_max <= 125 else "3_min"))
            )
            new_shorts[t_idx] = sh.model_copy(
                update={
                    "segments": segs,
                    "estimated_duration_sec": est_dur,
                    "tier_max_sec": max(15, min(180, tier_max)),
                    "duration_tier": tier_lbl,
                }
            )
            summary_notes.append(
                f"Updated '{sh.title}' -> {len([s for s in segs if s.included])} segments ({est_dur:.1f}s)"
            )

        updated_shorts_plan = shorts_plan.model_copy(
            update={
                "shorts": new_shorts,
                "planning_notes": f"{shorts_plan.planning_notes} | AI Edit: {prompt[:120]}".strip(" |"),
            }
        )

    # 2B. Also update single-timeline `ScriptProposalDocument` if present
    if script_proposal is not None:
        p_segs = list(script_proposal.segments)
        p_segs, added_p = _ensure_matched_clips_present(p_segs, intel_result["matches"], asset_durations, prompt)
        p_segs = _carve_holes_from_segments(p_segs, cut_holes, bilingual_tr)
        if dur_cap is not None:
            p_segs = _enforce_duration_budget_on_segments(p_segs, dur_cap, added_p)
        updated_proposal = script_proposal.model_copy(update={"segments": p_segs})
        if not summary_notes:
            est_p = round(sum(_segment_duration(s) for s in p_segs), 2)
            summary_notes.append(
                f"Updated script proposal -> {len([s for s in p_segs if s.included])} segments ({est_p:.1f}s)"
            )

    if excluded_word_ids:
        summary_notes.append(f"Removed {len(excluded_word_ids)} repeated word(s)")

    return {
        "updated_shorts_plan": updated_shorts_plan,
        "updated_proposal": updated_proposal,
        "excluded_word_ids": excluded_word_ids,
        "clip_intelligence_matches": intel_result["matches"],
        "newly_learned_clip_facts": intel_result["newly_learned_facts"],
        "summary": "; ".join(summary_notes) or "Applied AI script edit.",
    }


def apply_storyboard_ai_prompt(
    *,
    project_id: str,
    prompt: str,
    storyboard: StoryboardDocument,
    stitched_transcript: TranscriptDocument | None,
    visual_analysis: VisualAnalysisDocument | None,
    registry: EffectRegistry,
    assets: list[Any] | None = None,
    raw_transcript: TranscriptDocument | None = None,
    target_beat_id: str | None = None,
    reference_paths: list[Path] | None = None,
    create_reusable_skill: bool = True,
    subtitles_enabled: bool = True,
    subtitle_mode: str = "english_clause",
    editing_intensity: str = "medium",
    visual_style_mode: str = "ai_all_combined",
    previews_dir: Path | None = None,
    storage: StorageManager | None = None,
    provider: AIProvider | None = None,
) -> dict[str, Any]:
    """Edit Storyboard animations/styles via prompt + optional reference image/video, synthesizing reusable skills!"""
    settings = get_settings()
    ai = provider or get_ai_provider()
    store = storage or StorageManager()

    valid_refs = [Path(p) for p in (reference_paths or []) if p and Path(p).is_file()]
    created_skill: dict[str, Any] | None = None

    # 1. If user attached a reference image/video OR asked to create/remember a new custom animation card style,
    #    synthesize a real Zero-Touch `effects_registry/learned_<slug>/` plugin!
    style_keywords = (
        "style",
        "card",
        "like this",
        "reference",
        "neon",
        "glass",
        "fancy",
        "colorful",
        "badge",
        "banner",
        "custom",
    )
    if create_reusable_skill and (valid_refs or any(k in prompt.lower() for k in style_keywords)):
        created_skill = synthesize_learned_graphic_skill(
            prompt=prompt,
            reference_paths=valid_refs,
            project_id=project_id,
            registry=registry,
            provider=ai,
        )

    record_learned_preference(prompt, stage="storyboard")

    # 2. If user asked about clip content/subjects/lighting, update `clip_intel` as well
    if assets:
        query_and_enrich_clip_intelligence(
            project_id=project_id,
            query=prompt,
            assets=assets,
            transcript=raw_transcript or stitched_transcript,
            storage=store,
            provider=ai,
        )

    tier1_index = [item.model_dump(mode="json") for item in registry.get_tier1_index()]
    valid_ids = {item.id for item in registry.list_effects()}
    learned_prefs = get_active_preferences_prompt(stage="storyboard")

    updated_beats: list[StoryboardBeat] = list(storyboard.beats)
    ai_applied = False

    if ai.__class__.__name__ != "MockAIProvider" and settings.ai_provider.lower() != "mock":
        handles = []
        try:
            with api_cost_context(project_id, "storyboard_copilot"):
                for rp in valid_refs[:2]:
                    ext = rp.suffix.lower()
                    mime = "video/mp4" if ext in (".mp4", ".mov", ".webm") else "image/jpeg"
                    handles.append(ai.upload_media(rp, mime_type=mime))
                sys_p = (
                    "You are an AI Motion Graphics & Storyboard Director. Update the `StoryboardDocument` strictly "
                    "according to the user's prompt and any attached reference image/video.\n"
                    "- Use ONLY `effect_id`s present in `tier1_effects_index`.\n"
                    "- If `newly_created_skill_id` is provided, apply it on the targeted beat(s)!\n"
                    "- Keep exact `beat_id`, `start_sec`, `end_sec`, and `keyframe_path` unchanged unless splitting."
                )
                usr_payload = {
                    "user_prompt": prompt,
                    "target_beat_id": target_beat_id or "all",
                    "newly_created_skill_id": created_skill["effect_id"] if created_skill else None,
                    "editing_intensity": editing_intensity,
                    "visual_style_mode": visual_style_mode,
                    "learned_preferences": learned_prefs,
                    "current_storyboard": storyboard.model_dump(mode="json"),
                    "tier1_effects_index": tier1_index,
                }
                sb_json = json.dumps(usr_payload, ensure_ascii=False, indent=2)
                ai_sb = ai.generate_structured(
                    system_prompt=sys_p,
                    user_prompt=f"Update storyboard beats:\n```json\n{sb_json}\n```",
                    response_model=StoryboardDocument,
                    model=settings.gemini_model_storyboard,
                    media=handles if handles else None,
                    max_retries=2,
                )
                kf_map = {b.beat_id: b.keyframe_path for b in storyboard.beats}
                updated_beats = [
                    b.model_copy(
                        update={
                            "keyframe_path": b.keyframe_path or kf_map.get(b.beat_id),
                            "planned_effects": [pe for pe in b.planned_effects if pe.effect_id in valid_ids],
                        }
                    )
                    for b in ai_sb.beats
                ]
                ai_applied = True
        except Exception:  # noqa: BLE001
            ai_applied = False
        finally:
            for h_i in handles:
                ai.cleanup_media(h_i)

    # Deterministic application when in Mock mode or ensuring `created_skill` is visibly applied on target beat(s)
    chosen_eid = (
        created_skill["effect_id"]
        if created_skill
        else ("glass_lower_third" if "lower" in prompt.lower() else "neon_repo_list_card")
    )
    if chosen_eid not in valid_ids:
        chosen_eid = next(iter(valid_ids))

    if not ai_applied or created_skill:
        final_beats: list[StoryboardBeat] = []
        for idx, b in enumerate(updated_beats):
            matches_target = (target_beat_id in (None, "", "all") and (not ai_applied or idx == 0)) or (
                b.beat_id == target_beat_id
            )
            if matches_target and (not ai_applied or not any(pe.effect_id == chosen_eid for pe in b.planned_effects)):
                ost = sanitize_onscreen_text(
                    b.english_summary or b.caption_keywords or b.spoken_text, max_words=4
                ).upper()
                new_pe = PlannedEffectSpec(
                    effect_id=chosen_eid,
                    placement="auto_safe_zone",
                    on_screen_text=ost or "HIGHLIGHT",
                    animation_description=f"Custom style edit: {prompt[:110]}",
                    intent_note=prompt[:120],
                )
                final_beats.append(b.model_copy(update={"planned_effects": [new_pe, *b.planned_effects[:1]]}))
            else:
                final_beats.append(b)
        updated_beats = final_beats

    used_eids = [pe.effect_id for b in updated_beats for pe in b.planned_effects]
    record_skill_usage(used_eids)

    edited_sb = storyboard.model_copy(update={"beats": updated_beats})
    rendered_sb = render_storyboard_previews(
        edited_sb,
        registry=registry,
        stitched_transcript=stitched_transcript,
        visual_analysis=visual_analysis,
        previews_dir=previews_dir,
        subtitles_enabled=subtitles_enabled,
        subtitle_mode=subtitle_mode,
        visual_style_mode=visual_style_mode,
    )
    return {
        "storyboard": rendered_sb,
        "created_skill": created_skill,
    }
