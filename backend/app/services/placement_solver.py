"""Deterministic Spatial & Conflict Placement Solver using VisualAnalysis telemetry."""

from __future__ import annotations

from app.schemas.composition import CompositionDocument, CompositionEvent, SFXEvent
from app.schemas.visual_analysis import FrameVisualTelemetry, VisualAnalysisDocument
from app.services.effect_registry import EffectRegistry


def _frames_in_window(va: VisualAnalysisDocument, start_sec: float, end_sec: float) -> list[FrameVisualTelemetry]:
    matched = [f for f in va.frames if start_sec - 0.5 <= f.timestamp_sec <= end_sec + 0.5]
    if matched:
        return matched
    if not va.frames:
        return []
    mid = 0.5 * (start_sec + end_sec)
    nearest = min(va.frames, key=lambda f: abs(f.timestamp_sec - mid))
    return [nearest]


def _best_safe_zone_for_window(
    frames: list[FrameVisualTelemetry],
    *,
    is_portrait: bool = False,
) -> tuple[str, float, float]:
    fallback = ("top_band", 0.50, 0.16) if is_portrait else ("right_third", 0.80, 0.42)
    if not frames:
        return fallback
    totals: dict[str, list[float]] = {}
    anchors: dict[str, tuple[float, float]] = {}
    for frame in frames:
        for sz in frame.safe_zones:
            if is_portrait and sz.zone in ("left_third", "right_third"):
                continue
            totals.setdefault(sz.zone, []).append(sz.score)
            anchors[sz.zone] = (sz.anchor_x_norm, sz.anchor_y_norm)
    if not totals:
        return fallback
    best_zone = max(totals, key=lambda z: sum(totals[z]) / len(totals[z]))
    ax, ay = anchors[best_zone]
    return best_zone, ax, ay


def _average_subject_center(frames: list[FrameVisualTelemetry]) -> tuple[float, float]:
    if not frames:
        return 0.5, 0.42
    cx = sum(f.subject_center_norm[0] for f in frames) / len(frames)
    cy = sum(f.subject_center_norm[1] for f in frames) / len(frames)
    return round(cx, 4), round(cy, 4)


def solve_composition_placement(
    composition: CompositionDocument,
    registry: EffectRegistry,
    visual_analysis: VisualAnalysisDocument | None = None,
    *,
    auto_attach_sfx: bool = True,
) -> CompositionDocument:
    """Refine event coordinates, tracking targets, mutual exclusions, and linked SFX deterministically."""
    duration = visual_analysis.duration_sec if visual_analysis else None
    is_portrait = composition.resolution.height > composition.resolution.width
    resolved_events: list[CompositionEvent] = []
    sfx_events = list(composition.audio_mix.sfx_events)
    existing_sfx_links = {s.linked_event_id for s in sfx_events if s.linked_event_id}

    # Sort chronologically so conflict checks are deterministic
    ordered = sorted(composition.events, key=lambda e: (e.start_sec, e.end_sec))

    for ev in ordered:
        reg = registry.get(ev.effect_id)
        if not reg:
            continue
        manifest = reg.manifest

        # 1. Clamp bounds to A-roll duration
        start_s = max(0.0, ev.start_sec)
        end_s = min(duration, ev.end_sec) if duration is not None else ev.end_sec
        if (end_s - start_s) + 1e-4 < manifest.constraints.min_duration_sec:
            continue

        # 2. Enforce mutual exclusion against already accepted overlapping events
        mutually_excl = set(manifest.constraints.mutually_exclusive_categories)
        conflict = False
        for accepted in resolved_events:
            acc_reg = registry.get(accepted.effect_id)
            if not acc_reg:
                continue
            overlaps = not (end_s <= accepted.start_sec or start_s >= accepted.end_sec)
            if not overlaps:
                continue
            acc_excl = set(acc_reg.manifest.constraints.mutually_exclusive_categories)
            same_graphic_layer = (
                is_portrait
                and ev.track in ("motion_graphics", "3d_objects")
                and accepted.track in ("motion_graphics", "3d_objects")
            )
            if acc_reg.manifest.category in mutually_excl or manifest.category in acc_excl or same_graphic_layer:
                conflict = True
                break
        if conflict:
            continue

        params = registry.apply_parameter_defaults(ev.effect_id, ev.parameters)
        pos = ev.position.model_copy()

        # 3. Spatial refinement from VisualAnalysis & Vertical 9:16 Reels safe zones
        if is_portrait and ev.effect_id == "dynamic_captions":
            pos = pos.model_copy(update={"anchor": "lower_third", "x_norm": 0.5, "y_norm": 0.74})

        if visual_analysis and visual_analysis.frames:
            win_frames = _frames_in_window(visual_analysis, start_s, end_s)

            # Face-avoiding negative-space placement for UI/callout/3D widgets
            if manifest.visual_requirements.prefers_negative_space and pos.anchor in (
                "center",
                "left_third",
                "right_third",
                "top_left",
                "top_right",
                "top_band",
                "lower_third",
            ):
                # Check if current position collides with face box
                collides_face = False
                for fr in win_frames:
                    if fr.face_box_norm:
                        fx, fy, fw, fh = fr.face_box_norm
                        if (fx - 0.06) <= pos.x_norm <= (fx + fw + 0.06) and (fy - 0.06) <= pos.y_norm <= (
                            fy + fh + 0.06
                        ):
                            collides_face = True
                            break
                # On vertical 9:16 Reels, avoid narrow side edges (left_third/right_third)
                portrait_side_clip = is_portrait and pos.anchor in ("left_third", "right_third")
                if collides_face or pos.anchor == "center" or portrait_side_clip:
                    zone, ax, ay = _best_safe_zone_for_window(win_frames, is_portrait=is_portrait)
                    pos = pos.model_copy(update={"anchor": zone, "x_norm": ax, "y_norm": ay})

            # Tracked focal center injection for camera/zoom effects
            if manifest.visual_requirements.requires_face_track:
                cx, cy = _average_subject_center(win_frames)
                params.setdefault("focal_x", cx)
                params.setdefault("focal_y", cy)

        # 4. Auto-attach subtle SFX ONLY on major motion-graphic / 3D / transition entrances (never captions/zooms!)
        eligible_sfx_track = ev.track in ("motion_graphics", "3d_objects", "transition")
        too_close_sfx = any(abs(s.timestamp_sec - start_s) < 3.0 for s in sfx_events)
        if (
            auto_attach_sfx
            and eligible_sfx_track
            and not too_close_sfx
            and manifest.recommended_sfx
            and ev.event_id not in existing_sfx_links
        ):
            sfx_events.append(
                SFXEvent(
                    sfx_id=manifest.recommended_sfx[0],
                    timestamp_sec=max(0.05, round(start_s, 3)),
                    gain_db=-17.5,
                    linked_event_id=ev.event_id,
                )
            )
            existing_sfx_links.add(ev.event_id)

        resolved_events.append(
            ev.model_copy(
                update={
                    "start_sec": round(start_s, 3),
                    "end_sec": round(end_s, 3),
                    "position": pos,
                    "parameters": params,
                }
            )
        )

    return composition.model_copy(
        update={
            "events": resolved_events,
            "audio_mix": composition.audio_mix.model_copy(update={"sfx_events": sfx_events}),
        }
    )
