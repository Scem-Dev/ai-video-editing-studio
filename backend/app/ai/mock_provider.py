"""Deterministic offline MockAIProvider for automated tests and zero-quota local runs."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from app.ai.base import AIProvider, UploadedMediaHandle

FILLER_WORDS = {"um", "uh", "erm", "like", "you know", "basically"}


def _normalize_sentence(text: str) -> str:
    cleaned = re.sub(r"[^\w\s]", "", text.lower(), flags=re.UNICODE)
    words = [w for w in cleaned.split() if w not in FILLER_WORDS]
    return " ".join(words)


def _token_similarity(a: str, b: str) -> float:
    sa = set(_normalize_sentence(a).split())
    sb = set(_normalize_sentence(b).split())
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / float(len(sa | sb))


def _build_mock_script_proposal(payload: dict[str, Any]) -> dict[str, Any]:
    """Deterministically group sentences into take groups, filter fillers, and rank repeated takes."""
    project_id = payload.get("project_id", "proj_mock")
    transcript_version = int(payload.get("transcript_version", 1))
    clips = payload.get("clips", [])

    utterances: list[dict[str, Any]] = []
    for clip in clips:
        asset_id = clip["asset_id"]
        words = clip.get("words", [])
        if not words:
            continue
        buf: list[dict[str, Any]] = []
        for idx, w in enumerate(words):
            if buf:
                gap = float(w["start_sec"]) - float(buf[-1]["end_sec"])
                ends_sentence = buf[-1]["text"].rstrip().endswith((".", "!", "?", "।", "॥"))
                if gap > 0.65 or ends_sentence:
                    utterances.append({"asset_id": asset_id, "words": buf})
                    buf = []
            buf.append(w)
            if idx == len(words) - 1 and buf:
                utterances.append({"asset_id": asset_id, "words": buf})

    groups: list[list[dict[str, Any]]] = []
    for utt in utterances:
        text = " ".join(w["text"] for w in utt["words"]).strip()
        norm = _normalize_sentence(text)
        if not norm:
            continue
        utt["text"] = text
        utt["start_sec"] = float(utt["words"][0]["start_sec"])
        utt["end_sec"] = max(float(utt["words"][-1]["end_sec"]), utt["start_sec"] + 0.1)

        matched = False
        if groups and _token_similarity(groups[-1][-1]["text"], text) >= 0.45:
            groups[-1].append(utt)
            matched = True
        if not matched:
            groups.append([utt])

    segments: list[dict[str, Any]] = []
    for g_idx, grp in enumerate(groups):
        scored: list[tuple[float, dict[str, Any], list[str]]] = []
        for t_idx, utt in enumerate(grp):
            raw_words = [re.sub(r"[^a-z]", "", w["text"].lower()) for w in utt["words"]]
            fillers = [w for w in raw_words if w in FILLER_WORDS]
            avg_conf = sum(float(w.get("confidence", 0.9)) for w in utt["words"]) / max(len(utt["words"]), 1)
            flags: list[str] = []
            score = avg_conf
            if fillers:
                flags.append("filler_word")
                score -= 0.18 * len(fillers)
            if len(utt["words"]) < 3 and len(grp) > 1:
                flags.append("false_start")
                score -= 0.35
            if len(grp) > 1 and not flags:
                score += 0.05 * (t_idx / max(len(grp) - 1, 1))
            scored.append((max(0.1, min(0.99, round(score, 3))), utt, flags))

        ranked = sorted(scored, key=lambda x: x[0], reverse=True)
        takes_out: list[dict[str, Any]] = []
        for r_idx, (score, utt, flags) in enumerate(ranked, start=1):
            reason = (
                "Cleanest delivery with strong pacing."
                if r_idx == 1
                else (f"Contains {', '.join(flags)}." if flags else "Alternate delivery ranked lower.")
            )
            takes_out.append(
                {
                    "take_id": f"take_{g_idx + 1:02d}_{r_idx:02d}",
                    "asset_id": utt["asset_id"],
                    "start_sec": round(utt["start_sec"], 3),
                    "end_sec": round(utt["end_sec"], 3),
                    "rank": r_idx,
                    "quality_score": score,
                    "flags": flags,
                    "reason": reason,
                }
            )

        best_utt = ranked[0][1]
        best_take_id = takes_out[0]["take_id"]
        clean_words = [
            w["text"] for w in best_utt["words"] if re.sub(r"[^a-z]", "", w["text"].lower()) not in FILLER_WORDS
        ]
        display_text = " ".join(clean_words) or best_utt["text"]

        segments.append(
            {
                "segment_id": f"seg_{g_idx + 1:03d}",
                "order": g_idx,
                "take_group_id": f"tg_{g_idx + 1:02d}",
                "selected_take_id": best_take_id,
                "point_label": "Hook" if g_idx == 0 else (f"Point {g_idx}" if g_idx < len(groups) - 1 else "Payoff"),
                "text": display_text,
                "english_translation": "",
                "takes": takes_out,
                "included": True,
            }
        )

    return {
        "schema_version": "1.0",
        "project_id": project_id,
        "transcript_version": transcript_version,
        "detected_languages": sorted({str(c.get("language", "en")) for c in clips}),
        "key_points_covered": [s["text"][:64] for s in segments],
        "cut_padding_preset": "tight",
        "cut_padding_ms": 50,
        "segments": segments,
    }


def _pick_semantic_effect(text: str, beat_idx: int, available_ids: set[str]) -> tuple[str, str, str]:
    """Choose a context-aware effect_id, placement, and rationale based on spoken/upcoming words."""
    lower = text.lower()
    rules: list[tuple[tuple[str, ...], str, str, str]] = [
        (("cost", "price", "dollar", "bill", "expensive"), "the_bill", "auto_safe_zone", "Visualize costs on receipt"),
        (
            ("mistake", "wrong", "myth", "bad", "stop", "never"),
            "reject_stamp",
            "auto_safe_zone",
            "Stamp out mistake/myth",
        ),
        (
            ("step", "first", "second", "third", "list", "check"),
            "check_list",
            "auto_safe_zone",
            "Sync checklist with steps",
        ),
        (("grow", "growth", "percent", "metric", "data", "10x"), "chart_grow", "auto_safe_zone", "Animate data growth"),
        (("ai", "prompt", "claude", "agent", "model", "code"), "claude_ui", "auto_safe_zone", "Show AI prompt card"),
        (("phone", "mobile", "app", "scroll"), "phone_mockup", "auto_safe_zone", "Display 3D mobile mockup"),
        (
            ("3d", "orbit", "modular", "ecosystem", "effects"),
            "custom_3d_object",
            "auto_safe_zone",
            "Materialize 3D prop",
        ),
        (("world", "global", "everywhere", "travel"), "3d_globe_pin", "auto_safe_zone", "Highlight global scope"),
    ]
    for keywords, eid, placement, note in rules:
        if eid in available_ids and any(k in lower for k in keywords):
            return eid, placement, note

    fallback_cycle = [
        ("backdrop_word", "behind_subject", "Strong opening hook behind speaker"),
        ("glass_widgets", "auto_safe_zone", "Clean KPI widget in open negative space"),
        ("smooth_punch_in_zoom", "track_subject", "Gentle push-in to maintain visual energy"),
        ("kinetic_keyword_callout", "auto_safe_zone", "Emphasize key spoken concept"),
        ("b_roll_overlay", "full_frame", "Visual cutaway reinforcing spoken topic"),
    ]
    for offset in range(len(fallback_cycle)):
        eid, placement, note = fallback_cycle[(beat_idx + offset) % len(fallback_cycle)]
        if eid in available_ids:
            return eid, placement, note

    any_id = next(iter(available_ids), "kinetic_keyword_callout")
    return any_id, "auto_safe_zone", "Highlight narrative beat"


def _build_mock_storyboard(payload: dict[str, Any]) -> dict[str, Any]:
    project_id = payload.get("project_id", "proj_mock")
    master_cut_version = int(payload.get("master_cut_version", 1))
    visual_analysis_version = payload.get("visual_analysis_version")
    tier1 = payload.get("tier1_effects_index", [])
    available_ids = {item["id"] for item in tier1 if isinstance(item, dict) and "id" in item}
    raw_beats = payload.get("candidate_beats", [])

    beats_out: list[dict[str, Any]] = []
    for idx, b in enumerate(raw_beats):
        spoken = str(b.get("spoken_text", ""))
        upcoming = str(b.get("upcoming_cue", ""))
        eid, placement, intent_note = _pick_semantic_effect(f"{spoken} {upcoming}", idx, available_ids)
        words = [w for w in re.findall(r"[A-Za-z0-9]+", spoken) if len(w) >= 4]
        trigger_word = words[0] if words else None

        planned = [
            {
                "effect_id": eid,
                "trigger_word": trigger_word,
                "anticipation_ms": 100 if eid in ("reject_stamp", "zoom_through_cut", "check_list") else 0,
                "placement": placement,
                "on_screen_text": " ".join(words[:3]).upper() if words else "KEY INSIGHT",
                "animation_description": f"Spring-animated {eid.replace('_', ' ')} pops into {placement} on cue word",
                "ai_image_prompt": f"Editorial close-up visual illustrating {spoken[:60]}, natural studio lighting"
                if eid in ("b_roll_overlay", "split_broll_header")
                else "",
                "intent_note": intent_note,
            }
        ]
        # Add subtle subject zoom or transition when compatible
        if (
            idx > 0
            and eid not in ("b_roll_overlay", "smooth_punch_in_zoom")
            and "locked_on" in available_ids
            and idx % 2 == 1
        ):
            planned.append(
                {
                    "effect_id": "locked_on",
                    "trigger_word": trigger_word,
                    "anticipation_ms": 0,
                    "placement": "track_subject",
                    "intent_note": "Keep speaker eyes centered during emphasis beat",
                }
            )

        beats_out.append(
            {
                "beat_id": b.get("beat_id", f"beat_{idx + 1:02d}"),
                "start_sec": round(float(b["start_sec"]), 3),
                "end_sec": round(float(b["end_sec"]), 3),
                "spoken_text": spoken,
                "upcoming_cue": upcoming,
                "framing": b.get("framing", "medium_closeup"),
                "best_safe_zone": b.get("best_safe_zone", "right_third"),
                "energy_level": "high" if idx == 0 else ("medium" if idx % 2 == 0 else "high"),
                "creative_intent": f"{intent_note} (anchored to {b.get('best_safe_zone', 'right_third')}).",
                "planned_effects": planned,
                "planned_sfx": ["whoosh_soft"] if idx == 0 else ["pop_ui"],
                "music_mood": "minimal_pulse",
                "keyframe_path": b.get("keyframe_path"),
            }
        )

    return {
        "schema_version": "1.0",
        "project_id": project_id,
        "master_cut_version": master_cut_version,
        "visual_analysis_version": visual_analysis_version,
        "beats": beats_out,
    }


def _build_mock_composition(payload: dict[str, Any]) -> dict[str, Any]:
    project_id = payload.get("project_id", "proj_mock")
    master_cut_version = int(payload.get("master_cut_version", 1))
    storyboard_version = payload.get("storyboard_version")
    duration = float(payload.get("duration_sec", 4.0))
    fps = int(payload.get("fps", 30))
    resolution = payload.get("resolution", {"width": 1920, "height": 1080})
    manifests = {m["id"]: m for m in payload.get("tier2_manifests", []) if isinstance(m, dict) and "id" in m}
    beats = payload.get("storyboard", {}).get("beats", [])

    events: list[dict[str, Any]] = []
    ev_counter = 0

    for beat in beats:
        b_start = max(0.0, float(beat["start_sec"]))
        b_end = min(duration, float(beat["end_sec"]))
        if b_end - b_start < 0.45:
            continue
        spoken = str(beat.get("spoken_text", ""))
        key_words = [w.upper() for w in re.findall(r"[A-Za-z0-9]+", spoken) if len(w) >= 4]
        headline = " ".join(key_words[:2]) if key_words else "KEY POINT"

        for spec in beat.get("planned_effects", []):
            eid = spec["effect_id"]
            manifest = manifests.get(eid)
            if not manifest:
                continue
            min_d = float(manifest.get("constraints", {}).get("min_duration_sec", 0.5))
            max_d = float(manifest.get("constraints", {}).get("max_duration_sec", 10.0))
            anticipation = float(spec.get("anticipation_ms", 0)) / 1000.0
            st = max(0.0, round(b_start - anticipation, 3))
            en = min(duration, round(min(b_end, st + max_d), 3))
            if en - st < min_d:
                en = min(duration, round(st + min_d, 3))
            if en - st < min_d - 0.05:
                continue

            # Populate valid schema parameters tailored to the effect
            params: dict[str, Any] = {}
            props = manifest.get("parameters_schema", {}).get("properties", {})
            for k, schema_def in props.items():
                if isinstance(schema_def, dict) and "default" in schema_def:
                    params[k] = schema_def["default"]
            if "text" in props:
                params["text"] = headline[:20]
            if "headline" in props:
                params["headline"] = headline[:30]
            if "search_keywords" in props:
                params["search_keywords"] = " ".join(key_words[:3]).lower() or "modern creative studio"

            zone = beat.get("best_safe_zone", "right_third")
            x_norm = 0.18 if zone == "left_third" else (0.82 if zone == "right_third" else 0.5)
            y_norm = 0.44 if zone in ("left_third", "right_third") else (0.15 if zone == "top_band" else 0.8)

            ev_counter += 1
            events.append(
                {
                    "event_id": f"evt_{ev_counter:03d}",
                    "effect_id": eid,
                    "track": manifest.get("default_track", "motion_graphics"),
                    "start_sec": st,
                    "end_sec": en,
                    "position": {
                        "anchor": zone
                        if zone in ("left_third", "right_third", "top_band", "lower_third")
                        else "right_third",
                        "x_norm": x_norm,
                        "y_norm": y_norm,
                        "scale": 1.0,
                        "rotation_deg": 0.0,
                    },
                    "parameters": params,
                    "justification": spec.get("intent_note") or beat.get("creative_intent", "Visual emphasis"),
                }
            )

    if "dynamic_captions" in manifests and duration >= 0.6:
        ev_counter += 1
        events.append(
            {
                "event_id": f"evt_{ev_counter:03d}",
                "effect_id": "dynamic_captions",
                "track": "captions",
                "start_sec": 0.0,
                "end_sec": round(max(0.6, duration - 0.05), 3),
                "position": {"anchor": "lower_third", "x_norm": 0.5, "y_norm": 0.85, "scale": 1.0, "rotation_deg": 0.0},
                "parameters": {"highlight_color": "#facc15", "text_color": "#ffffff", "font_scale": 1.0},
                "justification": "Word-synced kinetic captions improve viewer retention.",
            }
        )

    return {
        "schema_version": "1.0",
        "project_id": project_id,
        "composition_version": 1,
        "parent_version": None,
        "master_cut_version": master_cut_version,
        "storyboard_version": storyboard_version,
        "fps": fps,
        "resolution": resolution,
        "audio_mix": {
            "music_track_id": "minimal_pulse_bed",
            "music_base_db": -22.0,
            "duck_under_speech_db": -10.0,
            "duck_attack_ms": 180,
            "duck_release_ms": 450,
            "target_lufs": -14.0,
            "sfx_events": [],
        },
        "events": events,
    }


def _build_mock_shorts_plan(payload: dict[str, Any]) -> dict[str, Any]:
    """Deterministically build complete-story Shorts across 1m (60s), 1.5m (90s), and 2m (120s) tiers."""
    base = _build_mock_script_proposal(payload)
    all_segs = base.get("segments", [])
    max_dur = int(payload.get("max_duration_sec", 120))
    raw_target = int(payload.get("target_short_count", 0))
    multi_tier = bool(payload.get("multi_tier_auto", False))
    total_speech = float(payload.get("total_raw_speech_sec", 0.0))

    def _seg_dur(s: dict[str, Any]) -> float:
        return max(
            0.2,
            next(t["end_sec"] - t["start_sec"] for t in s["takes"] if t["take_id"] == s["selected_take_id"]),
        )

    def _pack_short(
        segs: list[dict[str, Any]],
        idx_num: int,
        tier: str,
        cap_sec: int,
        label_prefix: str,
    ) -> dict[str, Any]:
        reordered = [{**s, "order": idx} for idx, s in enumerate(segs)]
        est_dur = sum(_seg_dur(s) for s in reordered)
        hook = reordered[0]["text"]
        mid_list = reordered[1:-1] if len(reordered) >= 3 else reordered[:1]
        mid_txt = " ".join(s["text"] for s in mid_list)[:120]
        payoff = reordered[-1]["text"]
        return {
            "short_id": f"short_{idx_num:02d}",
            "title": f"{label_prefix} #{idx_num}: {hook[:38]}",
            "duration_tier": tier,
            "tier_max_sec": cap_sec,
            "hook_line": hook,
            "opening_setup": hook,
            "middle_story": mid_txt,
            "closing_payoff": payoff,
            "story_arc_summary": f"Start: {hook[:32]} → Middle: {mid_txt[:36]} → End: {payoff[:32]}",
            "topic_summary": f"Complete {est_dur:.0f}s standalone story ({tier.replace('_', '.')} tier).",
            "key_points_covered": [s["text"][:56] for s in reordered],
            "estimated_duration_sec": round(min(float(cap_sec), max(1.0, est_dur)), 2),
            "retention_score": round(min(9.7, 8.5 + (idx_num % 4) * 0.25), 1),
            "completeness_score": round(min(9.8, 9.0 + (0.3 if len(reordered) >= 2 else 0.0)), 1),
            "has_complete_arc": True,
            "segments": reordered,
        }

    shorts_out: list[dict[str, Any]] = []
    if all_segs:
        if multi_tier and len(all_segs) >= 2:
            # 1. Tight 1-Min (<=60s) complete-story Shorts
            mid_pt = max(1, len(all_segs) // 2)
            for grp in (all_segs[:mid_pt], all_segs[mid_pt:]):
                kept: list[dict[str, Any]] = []
                acc = 0.0
                for s in grp:
                    d = _seg_dur(s)
                    if kept and acc + d > 60.0:
                        break
                    kept.append(s)
                    acc += d
                if kept:
                    shorts_out.append(_pack_short(kept, len(shorts_out) + 1, "1_min", 60, "1m Short"))

            # 2. Full 2-Min (<=120s) Story Arc (reusing shared opening + concluding payoff!)
            if len(all_segs) >= 2:
                kept_120: list[dict[str, Any]] = []
                acc_120 = 0.0
                for s in all_segs:
                    d = _seg_dur(s)
                    if kept_120 and acc_120 + d > 120.0:
                        break
                    kept_120.append(s)
                    acc_120 += d
                shorts_out.append(_pack_short(kept_120, len(shorts_out) + 1, "2_min", 120, "2m Deep-Dive"))

            # 3. Full 3-Min (<=180s) Master Story Arc when footage has >=3 segments
            if len(all_segs) >= 3:
                kept_180: list[dict[str, Any]] = []
                acc_180 = 0.0
                for s in all_segs:
                    d = _seg_dur(s)
                    if kept_180 and acc_180 + d > 180.0:
                        break
                    kept_180.append(s)
                    acc_180 += d
                shorts_out.append(_pack_short(kept_180, len(shorts_out) + 1, "3_min", 180, "3m Master Story"))
        else:
            if raw_target <= 0:
                ideal_len = max(20.0, max_dur * 0.72)
                est_by_dur = max(1, int(round(total_speech / ideal_len))) if total_speech > 0 else 2
                target_n = max(1, min(18, max(est_by_dur, min(3, len(all_segs)))))
            else:
                target_n = max(1, min(raw_target, max(1, len(all_segs))))

            tier_lbl = (
                "1_min"
                if max_dur <= 60
                else ("1_5_min" if max_dur <= 90 else ("2_min" if max_dur <= 120 else "3_min"))
            )
            chunk_size = max(1, (len(all_segs) + target_n - 1) // target_n)
            for i in range(0, len(all_segs), chunk_size):
                chunk = all_segs[i : i + chunk_size]
                kept_chunk: list[dict[str, Any]] = []
                est_dur = 0.0
                for s in chunk:
                    d = _seg_dur(s)
                    if kept_chunk and est_dur + d > max_dur:
                        break
                    kept_chunk.append(s)
                    est_dur += d
                shorts_out.append(_pack_short(kept_chunk, len(shorts_out) + 1, tier_lbl, max_dur, "Short"))

    return {
        "schema_version": "1.0",
        "project_id": payload.get("project_id", "proj_mock"),
        "transcript_version": int(payload.get("transcript_version", 1)),
        "target_short_count": raw_target,
        "multi_tier_auto": multi_tier,
        "max_duration_sec": max_dur,
        "total_raw_speech_sec": total_speech,
        "planning_notes": f"Analyzed full shoot across tiers and extracted {len(shorts_out)} complete-story Short(s).",
        "shorts": shorts_out,
    }


def _build_mock_qa_report(payload: dict[str, Any]) -> dict[str, Any]:
    """Deterministic multimodal QA review: proposes concrete RFC 6902 patches on v1, approves refined v2+."""
    project_id = payload.get("project_id", "proj_mock")
    comp = payload.get("composition", {})
    comp_ver = int(comp.get("composition_version", 1))
    iteration = int(payload.get("iteration", 1))
    events = comp.get("events", [])
    audio_mix = comp.get("audio_mix", {})

    if iteration >= 2:
        return {
            "schema_version": "1.0",
            "project_id": project_id,
            "composition_version_reviewed": comp_ver,
            "iteration": iteration,
            "scores": {
                "visual_obstruction": 9.5,
                "timing_sync": 9.4,
                "pacing_fatigue": 9.2,
                "audio_balance": 9.6,
                "overall": 9.43,
            },
            "approved_as_is": True,
            "summary": "Refined composition is visually clean, face-safe, well-paced, and balanced at -14 LUFS.",
            "issues": [],
            "patches": [],
        }

    issues: list[dict[str, Any]] = []
    patches: list[dict[str, Any]] = []

    # Check first non-caption overlay event for gentle negative-space polish
    for idx, ev in enumerate(events):
        if ev.get("track") in ("motion_graphics", "3d_objects"):
            pos = ev.get("position", {})
            cur_x = float(pos.get("x_norm", 0.5))
            target_x = 0.84 if cur_x >= 0.5 else 0.16
            issues.append(
                {
                    "issue_id": "iss_01",
                    "timestamp_sec": round(float(ev.get("start_sec", 0.5)), 2),
                    "category": "visual_obstruction",
                    "severity": "major",
                    "description": (
                        f"Effect '{ev.get('effect_id')}' sits slightly close to speaker framing; "
                        f"nudging outward to x={target_x} improves visual breathing room."
                    ),
                }
            )
            patches.append(
                {
                    "patch_id": "pat_01",
                    "issue_id": "iss_01",
                    "reason": f"Shift '{ev.get('effect_id')}' further into safe negative space.",
                    "operations": [
                        {"op": "replace", "path": f"/events/{idx}/position/x_norm", "value": target_x},
                    ],
                }
            )
            break

    # Check music bed headroom
    music_db = float(audio_mix.get("music_base_db", -22.0))
    if audio_mix.get("music_track_id") and music_db > -24.0:
        issues.append(
            {
                "issue_id": "iss_02",
                "timestamp_sec": 0.5,
                "category": "audio_balance",
                "severity": "minor",
                "description": "Background music bed can sit 2dB lower for crisper dialogue presence.",
            }
        )
        patches.append(
            {
                "patch_id": "pat_02",
                "issue_id": "iss_02",
                "reason": "Lower music_base_db to -24.0 dB for cleaner vocal clarity.",
                "operations": [
                    {"op": "replace", "path": "/audio_mix/music_base_db", "value": -24.0},
                ],
            }
        )

    approved = len(patches) == 0
    return {
        "schema_version": "1.0",
        "project_id": project_id,
        "composition_version_reviewed": comp_ver,
        "iteration": iteration,
        "scores": {
            "visual_obstruction": 7.6 if issues else 9.3,
            "timing_sync": 8.9,
            "pacing_fatigue": 8.6,
            "audio_balance": 8.2 if len(issues) > 1 else 9.2,
            "overall": 8.33 if issues else 9.1,
        },
        "approved_as_is": approved,
        "summary": (
            "Found minor spatial and audio polish opportunities; patches attached."
            if not approved
            else "Composition passes all QA checks."
        ),
        "issues": issues,
        "patches": patches,
    }


class MockAIProvider(AIProvider):
    """Deterministic local AI provider for offline workflows and unit/integration tests."""

    def upload_media(self, file_path: Path, mime_type: str = "video/mp4") -> UploadedMediaHandle:
        return UploadedMediaHandle(
            uri=f"mock://{file_path.name}",
            mime_type=mime_type,
            provider_name="mock",
            remote_id=file_path.name,
        )

    def cleanup_media(self, handle: UploadedMediaHandle) -> None:
        return None

    def _complete_json(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        json_schema: dict,
        model: str | None = None,
        media: list[UploadedMediaHandle] | None = None,
    ) -> str:
        title = json_schema.get("title", "")
        payload: dict[str, Any] = {}
        match = re.search(r"```json\s*([\s\S]*?)\s*```", user_prompt)
        if match:
            try:
                payload = json.loads(match.group(1))
            except json.JSONDecodeError:
                payload = {}

        if title == "ScriptProposalDocument":
            return json.dumps(_build_mock_script_proposal(payload))
        if title == "ShortsPlanDocument":
            return json.dumps(_build_mock_shorts_plan(payload))
        if title == "StoryboardDocument":
            return json.dumps(_build_mock_storyboard(payload))
        if title == "CompositionDocument":
            return json.dumps(_build_mock_composition(payload))
        if title == "QACritiqueReport":
            return json.dumps(_build_mock_qa_report(payload))

        return json.dumps({})
