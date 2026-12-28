"""Audio-visual dynamics analyzer & automatic skill-matched SFX/music planner for AI All-Combined mode."""

from __future__ import annotations

import subprocess
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

from app.core.beat_detector import analyze_audio_beats
from app.schemas.composition import CompositionEvent, SFXEvent
from app.services.effect_registry import EffectRegistry

# All skills that run foreground speaker vs. background separation so graphics/text sit behind the speaker!
BEHIND_SUBJECT_SKILL_IDS: tuple[str, ...] = (
    "lb_behind_head_word_tiles",
    "ag_behind_head_badges",
    "ag_behind_head_google",
    "ag_bg_swap_price_counters",
    "ag_curved_halo_text",
    "ec_behind_head_disc",
    "ec_idea_bulb",
    "vl_gold_place_title",
    "vl_silhouette_flash",
    "am_behind_head_glass",
    "gy_slit_red_title",
    "gy_bw_plate_flicker",
    "gy_sweep_bw_bands",
    "gy_side_panels_outro",
    "gy_clone_rise_split",
)

# Available SFX IDs registered by `ensure_starter_sfx_library` (kept in sync with `audio_mixer.py`)
AVAILABLE_SFX_IDS: tuple[str, ...] = (
    "whoosh_soft",
    "whoosh_fast",
    "pop_ui",
    "stamp_slam",
    "riser_tension",
    "shutter_click",
    "paper_rip",
    "glitch_zap",
    "cash_chime",
    "tick_countdown",
    "eclipse_whoosh",
    "eclipse_thump",
    "eclipse_bulb",
    "eclipse_ticks",
    "eclipse_riser",
    "eclipse_boom",
    "agency_ui_pop",
    "agency_keyboard_type",
    "agency_counter_ticks",
    "agency_cash_snap",
    "agency_pencil_write",
    "agency_clapper_snap",
    "agency_whoosh_zoom",
    "agency_swoosh_cut",
    "agency_riser_hit",
    "agency_sub_drop",
    "lb_paper",
    "lb_pen",
    "lb_label",
    "lb_card",
    "am_air_bloom",
    "am_shimmer",
    "am_boom",
    "am_pop",
    "vl_shutter_1",
    "vl_shutter_2",
    "vl_shutter_3",
    "vl_shutter_4",
    "vl_flash",
    "vl_glitch",
    "vl_whip",
    "vl_sub",
    "vl_tick",
    "vl_beep",
    "gy_static",
)

_HIGH_IMPACT_SFX = {
    "eclipse_boom",
    "am_boom",
    "stamp_slam",
    "vl_flash",
    "vl_sub",
    "agency_clapper_snap",
    "agency_sub_drop",
    "agency_riser_hit",
    "gy_static",
}
_SUBTLE_AIR_SFX = {
    "am_air_bloom",
    "am_shimmer",
    "whoosh_soft",
    "lb_paper",
    "lb_pen",
    "lb_label",
    "agency_pencil_write",
}


def extract_audio_dynamics_summary(media_path: Path, duration_sec: float = 0.0) -> dict[str, Any]:
    """Compute fast local audio energy peaks, calm stretches, and beat/drop telemetry for Gemini."""
    summary: dict[str, Any] = {
        "has_audio": False,
        "bpm": 0.0,
        "energy_profile": "balanced",
        "peak_moments_sec": [],
        "calm_moments_sec": [],
        "drop_moments_sec": [],
    }
    if not media_path or not media_path.is_file():
        return summary

    try:
        sr = 8000
        proc = subprocess.run(
            [
                "ffmpeg",
                "-nostdin",
                "-v",
                "error",
                "-i",
                str(media_path),
                "-vn",
                "-ar",
                str(sr),
                "-ac",
                "1",
                "-f",
                "s16le",
                "pipe:1",
            ],
            capture_output=True,
            timeout=25,
            check=False,
        )
        pcm = np.frombuffer(proc.stdout, dtype=np.int16).astype(np.float32) / 32768.0
        if pcm.size < sr // 2:
            return summary

        summary["has_audio"] = True
        win = max(1, int(sr * 0.5))  # 0.5s analysis bins
        n_bins = pcm.size // win
        if n_bins >= 2:
            framed = pcm[: n_bins * win].reshape(n_bins, win)
            rms = np.sqrt(np.mean(framed * framed, axis=1) + 1e-10)
            db = 20.0 * np.log10(rms)
            med_db = float(np.median(db))
            p85 = float(np.percentile(db, 85))
            p25 = float(np.percentile(db, 25))
            dyn_range = float(p85 - p25)

            if med_db > -18.0 and dyn_range > 8.0:
                summary["energy_profile"] = "high_energy"
            elif med_db < -28.0:
                summary["energy_profile"] = "calm_intimate"
            else:
                summary["energy_profile"] = "balanced_conversational"

            peaks = [round(i * 0.5, 2) for i in range(n_bins) if float(db[i]) >= max(med_db + 3.2, p85)]
            calms = [round(i * 0.5, 2) for i in range(n_bins) if float(db[i]) <= min(med_db - 4.0, p25)]
            summary["peak_moments_sec"] = peaks[:14]
            summary["calm_moments_sec"] = calms[:10]
            summary["median_rms_db"] = round(med_db, 1)
    except Exception:  # noqa: BLE001
        pass

    try:
        if duration_sec <= 180.0:
            beat_res = analyze_audio_beats(media_path)
            if beat_res.bpm > 0:
                summary["bpm"] = round(float(beat_res.bpm), 1)
            if beat_res.drops:
                summary["drop_moments_sec"] = [round(float(d.get("time_sec", 0.0)), 2) for d in beat_res.drops[:6]]
    except Exception:  # noqa: BLE001
        pass

    return summary


def infer_default_sfx_for_event(
    ev: CompositionEvent,
    registry: EffectRegistry,
    *,
    event_index: int = 0,
    is_high_energy: bool = False,
) -> tuple[str | None, float]:
    """Infer the best matching `(sfx_id, gain_db)` for any CompositionEvent using its manifest + suite DNA."""
    if ev.track == "captions":
        return None, -16.0

    eid = ev.effect_id
    reg = registry.get(eid)
    chosen: str | None = None
    if reg is not None:
        raw_sfx = getattr(reg.manifest, "default_sfx", None)
        if isinstance(raw_sfx, str) and raw_sfx.strip() in AVAILABLE_SFX_IDS:
            chosen = raw_sfx.strip()

    if not chosen:
        if eid == "b_roll_overlay":
            chosen = ("agency_swoosh_cut", "agency_riser_hit", "whoosh_fast")[event_index % 3]
        elif eid.startswith("am_"):
            chosen = "am_boom" if "stage" in eid else ("am_pop" if "cursor" in eid else "am_shimmer")
        elif eid.startswith("gy_"):
            chosen = (
                "gy_static"
                if ("slit" in eid or "flicker" in eid)
                else ("vl_shutter_1", "vl_flash")[event_index % 2]
            )
        elif eid.startswith("lb_"):
            chosen = "lb_paper" if "receipt" in eid else ("lb_card" if "card" in eid else "agency_riser_hit")
        elif eid.startswith("vl_"):
            chosen = "vl_whip" if "whip" in eid else ("vl_flash" if "flash" in eid else "agency_sub_drop")
        elif eid.startswith("ag_"):
            if "google" in eid:
                chosen = "agency_keyboard_type"
            elif "price" in eid:
                chosen = "agency_counter_ticks"
            elif "kinetic" in eid:
                chosen = "agency_sub_drop"
            elif "phone" in eid or "workflow" in eid:
                chosen = "agency_riser_hit"
            elif "paper" in eid or "flyer" in eid:
                chosen = "lb_paper"
            else:
                chosen = "agency_ui_pop"
        elif eid.startswith("ec_"):
            chosen = (
                "eclipse_boom"
                if "red_eclipse" in eid
                else ("eclipse_bulb" if "bulb" in eid else "agency_swoosh_cut")
            )
        elif ev.track == "transition":
            chosen = "agency_swoosh_cut" if is_high_energy else "whoosh_fast"
        elif ev.track == "behind_subject":
            chosen = "agency_riser_hit" if event_index % 2 == 0 else "agency_ui_pop"
        elif ev.track in ("motion_graphics", "3d_objects"):
            chosen = "agency_ui_pop" if event_index % 2 == 0 else "agency_riser_hit"
        elif ev.track == "video_fx":
            chosen = "agency_swoosh_cut"

    if not chosen:
        return None, -12.0

    # Commercial agency gain staging (crisp, punchy & audible on phone speakers without crowding speech!)
    if chosen in _HIGH_IMPACT_SFX:
        gain = -8.0 if is_high_energy else -9.2
    elif chosen in _SUBTLE_AIR_SFX:
        gain = -10.8 if is_high_energy else -12.2
    else:
        gain = -9.2 if is_high_energy else -10.5
    return chosen, gain


def auto_populate_composition_sfx(
    events: list[CompositionEvent],
    existing_sfx: list[SFXEvent],
    registry: EffectRegistry,
    *,
    audio_dynamics: dict[str, Any] | None = None,
    min_gap_sec: float = 0.58,
) -> list[SFXEvent]:
    """Ensure every rendered visual event has a cleanly spaced, skill-synced & audio-aware SFX cue."""
    valid_set = set(AVAILABLE_SFX_IDS)
    peaks = set(round(float(t), 1) for t in ((audio_dynamics or {}).get("peak_moments_sec") or []))
    energy_prof = str((audio_dynamics or {}).get("energy_profile") or "balanced")

    # Keep valid existing cues first
    kept: list[SFXEvent] = []
    linked_seen: set[str] = set()
    used_times: list[float] = []
    for s in sorted(existing_sfx, key=lambda x: x.timestamp_sec):
        if s.sfx_id not in valid_set:
            continue
        if any(abs(s.timestamp_sec - ut) < min_gap_sec * 0.75 for ut in used_times):
            continue
        kept.append(s)
        used_times.append(s.timestamp_sec)
        if s.linked_event_id:
            linked_seen.add(s.linked_event_id)

    for idx, ev in enumerate(sorted(events, key=lambda e: e.start_sec)):
        if ev.track == "captions" or ev.event_id in linked_seen:
            continue
        ts = round(max(0.0, float(ev.start_sec)), 3)
        if any(abs(ts - ut) < min_gap_sec for ut in used_times):
            continue
        near_peak = any(abs(ts - pk) <= 0.55 for pk in peaks)
        is_hi = energy_prof == "high_energy" or near_peak
        sfx_id, gain_db = infer_default_sfx_for_event(ev, registry, event_index=idx, is_high_energy=is_hi)
        if not sfx_id:
            continue
        kept.append(
            SFXEvent(
                sfx_id=sfx_id,
                timestamp_sec=ts,
                gain_db=gain_db,
                linked_event_id=ev.event_id,
            )
        )
        used_times.append(ts)
        linked_seen.add(ev.event_id)

    return sorted(kept, key=lambda s: s.timestamp_sec)


def choose_auto_music_bed(
    events: list[CompositionEvent],
    *,
    visual_style_mode: str,
    existing_track_id: str | None,
    audio_dynamics: dict[str, Any] | None = None,
) -> str:
    """Pick the most cohesive music bed based on mode, chosen skill families, and audio energy."""
    if visual_style_mode == "agency_pro":
        return "agency_groove_bed"
    if visual_style_mode == "amethyst_glass":
        return "amethyst_ambient_bed"
    if existing_track_id in ("agency_groove_bed", "amethyst_ambient_bed", "minimal_pulse_bed"):
        return existing_track_id

    suite_counts: Counter[str] = Counter()
    for ev in events:
        if ev.effect_id.startswith(("ag_", "gy_")):
            suite_counts["energetic"] += 1
        elif ev.effect_id.startswith(("am_", "lb_")):
            suite_counts["calm"] += 1

    energy_prof = str((audio_dynamics or {}).get("energy_profile") or "balanced")
    if suite_counts["calm"] > suite_counts["energetic"] + 2 or energy_prof == "calm_intimate":
        return "amethyst_ambient_bed"
    # Default modern commercial groove bed (`agency_groove_bed`) keeps Reels/Shorts upbeat & energetic!
    return "agency_groove_bed"
