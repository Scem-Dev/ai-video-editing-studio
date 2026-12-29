"""Unified 4-Engine Composition Renderer (ffmpeg_cv + remotion_2d + remotion_3d + audio_fx)."""

from __future__ import annotations

import gc
import json
import os
import queue as py_queue
import shutil
import subprocess
import tempfile
import threading
from collections.abc import Callable
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw

from app.config import REPO_ROOT, get_settings
from app.core.ffmpeg_utils import probe_media, run_ffmpeg, run_ffmpeg_adaptive_encode
from app.core.hardware_profile import build_h264_encoder_args, get_hardware_profile
from app.core.render_primitives import (
    EffectRenderContext,
    alpha_composite_bgr_over_rgba,
    draw_rounded_card,
    hex_to_rgba,
    load_font,
)
from app.core.storage import ensure_sufficient_disk_space
from app.schemas.composition import CompositionDocument, CompositionEvent
from app.schemas.transcript import TranscriptDocument
from app.schemas.visual_analysis import VisualAnalysisDocument
from app.services.audio_mixer import BrollAudioOverlay, mix_composition_audio
from app.services.effect_registry import EffectRegistry, EffectValidationError
from app.services.ingestion import generate_video_proxy
from app.services.placement_solver import solve_composition_placement

ProgressFn = Callable[[float, str], None]

TRACK_ORDER = {
    "video_fx": 10,
    "b_roll": 20,
    "behind_subject": 30,
    "transition": 40,
    "motion_graphics": 50,
    "3d_objects": 60,
    "captions": 70,
    "audio_sfx": 80,
}


def _splice_paused_cutaway_inserts(
    a_roll_path: Path,
    comp: CompositionDocument,
    stitched_transcript: TranscriptDocument | None,
    *,
    width: int,
    height: int,
    fps: float,
    tmp_dir: Path,
) -> tuple[Path, CompositionDocument, TranscriptDocument | None]:
    """Mode A (`cutaway_insert_pause_aroll`): pause A-roll for comedy memes OR real story-breather montages!"""
    paused_evs = sorted(
        [
            ev
            for ev in comp.events
            if ev.parameters.get("insert_mode") == "cutaway_insert_pause_aroll"
            and (ev.parameters.get("media_path") or ev.parameters.get("resolved_path"))
            and Path(str(ev.parameters.get("media_path") or ev.parameters.get("resolved_path"))).is_file()
        ],
        key=lambda e: e.start_sec,
    )
    if not paused_evs:
        return a_roll_path, comp, stitched_transcript

    a_probe = probe_media(a_roll_path)
    a_dur = float(a_probe.duration_sec or 0.0)
    if a_dur <= 0.2:
        return a_roll_path, comp, stitched_transcript

    seg_files: list[Path] = []
    # Track `(original_split_t, inserted_dur)` so we shift all downstream overlays/captions accurately!
    shifts: list[tuple[float, float]] = []
    cur_t = 0.0
    seg_idx = 0

    def _emit_normalized_segment(
        src: Path,
        st: float,
        dur: float,
        *,
        has_audio: bool,
        volume_db: float | None = None,
        smooth_fade: bool = False,
    ) -> Path:
        nonlocal seg_idx
        out_ts = tmp_dir / f"splice_{seg_idx:03d}.ts"
        seg_idx += 1
        eff_dur = max(0.15, dur)
        vf = (
            f"scale={width}:{height}:force_original_aspect_ratio=increase,"
            f"crop={width}:{height},fps={fps:.3f},format=yuv420p"
        )
        muted = not has_audio or (volume_db is not None and volume_db <= -50.0)
        cmd = ["-y", "-ss", f"{max(0.0, st):.3f}", "-t", f"{eff_dur:.3f}", "-i", str(src)]
        if muted:
            cmd.extend(["-f", "lavfi", "-t", f"{eff_dur:.3f}", "-i", "anullsrc=r=48000:cl=stereo"])
            cmd.extend(["-map", "0:v:0", "-map", "1:a:0"])
        else:
            cmd.extend(["-map", "0:v:0", "-map", "0:a:0"])
            af_parts: list[str] = []
            if volume_db is not None and abs(volume_db) >= 0.5:
                af_parts.append(f"volume={volume_db:.1f}dB")
            if smooth_fade and eff_dur >= 0.4:
                f_d = min(0.12, eff_dur * 0.2)
                af_parts.append(f"afade=t=in:st=0:d={f_d:.3f}")
                af_parts.append(f"afade=t=out:st={max(0.0, eff_dur - f_d):.3f}:d={f_d:.3f}")
            if af_parts:
                cmd.extend(["-af", ",".join(af_parts)])
        cmd.extend(["-t", f"{eff_dur:.3f}", "-vf", vf])
        run_ffmpeg_adaptive_encode(
            cmd,
            [
                "-c:a",
                "aac",
                "-b:a",
                "256k",
                "-ar",
                "48000",
                "-ac",
                "2",
                "-f",
                "mpegts",
                str(out_ts),
            ],
            quality="veryfast",
            crf=19,
            long_edge=max(width, height),
        )
        return out_ts

    paused_ids = {ev.event_id for ev in paused_evs}
    for ev in paused_evs:
        split_t = max(cur_t, min(a_dur, float(ev.start_sec)))
        if split_t - cur_t >= 0.08:
            seg_files.append(_emit_normalized_segment(a_roll_path, cur_t, split_t - cur_t, has_audio=a_probe.has_audio))

        is_story_br = str(ev.parameters.get("clip_category") or "").lower() == "story_breather"
        montage_raw = ev.parameters.get("montage_clips")
        if is_story_br and isinstance(montage_raw, list) and montage_raw:
            total_ins = 0.0
            for m_item in montage_raw:
                if not isinstance(m_item, dict):
                    continue
                mp = Path(str(m_item.get("media_path") or ""))
                if not mp.is_file():
                    continue
                mp_probe = probe_media(mp)
                m_st = max(0.0, float(m_item.get("source_start_sec", 0.0) or 0.0))
                m_req = max(0.5, float(m_item.get("duration_sec", 1.2) or 1.2))
                m_avail = max(0.5, float(mp_probe.duration_sec or m_req) - m_st)
                shot_dur = min(m_req, m_avail)
                m_vol = float(m_item.get("audio_volume_db", -8.0))
                seg_files.append(
                    _emit_normalized_segment(
                        mp,
                        m_st,
                        shot_dur,
                        has_audio=mp_probe.has_audio,
                        volume_db=m_vol,
                        smooth_fade=True,
                    )
                )
                total_ins += shot_dur
            if total_ins > 0.0:
                shifts.append((split_t, total_ins))
        else:
            meme_path = Path(str(ev.parameters.get("media_path") or ev.parameters.get("resolved_path")))
            m_probe = probe_media(meme_path)
            src_st = max(0.0, float(ev.parameters.get("source_start_sec", 0.0) or 0.0))
            req_dur = max(0.5, float(ev.end_sec - ev.start_sec))
            avail_dur = max(0.5, float(m_probe.duration_sec or req_dur) - src_st)
            ins_dur = min(req_dur, avail_dur)
            ev_vol = float(ev.parameters.get("broll_volume_db", -8.0)) if is_story_br else None
            seg_files.append(
                _emit_normalized_segment(
                    meme_path,
                    src_st,
                    ins_dur,
                    has_audio=m_probe.has_audio,
                    volume_db=ev_vol,
                    smooth_fade=is_story_br,
                )
            )
            shifts.append((split_t, ins_dur))
        cur_t = split_t

    if a_dur - cur_t >= 0.08:
        seg_files.append(_emit_normalized_segment(a_roll_path, cur_t, a_dur - cur_t, has_audio=a_probe.has_audio))

    concat_txt = tmp_dir / "splice_concat.txt"
    concat_txt.write_text("\n".join(f"file '{p.resolve().as_posix()}'" for p in seg_files), encoding="utf-8")
    spliced_mp4 = tmp_dir / "spliced_aroll.mp4"
    run_ffmpeg(
        [
            "-y",
            "-f",
            "concat",
            "-safe",
            "0",
            "-i",
            str(concat_txt),
            "-c:v",
            "copy",
            "-c:a",
            "aac",
            "-b:a",
            "256k",
            "-ar",
            "48000",
            "-ac",
            "2",
            str(spliced_mp4),
        ]
    )
    for sf in seg_files:
        sf.unlink(missing_ok=True)

    def _shift_t(t_val: float) -> float:
        offset = sum(d for (sp_t, d) in shifts if t_val >= sp_t - 0.02)
        return round(t_val + offset, 4)

    new_events: list[CompositionEvent] = []
    for ev in comp.events:
        if ev.event_id in paused_ids:
            continue
        new_events.append(
            ev.model_copy(
                update={
                    "start_sec": _shift_t(ev.start_sec),
                    "end_sec": max(_shift_t(ev.start_sec) + 0.1, _shift_t(ev.end_sec)),
                }
            )
        )
    new_sfx = [sx.model_copy(update={"timestamp_sec": _shift_t(sx.timestamp_sec)}) for sx in comp.audio_mix.sfx_events]
    shifted_comp = comp.model_copy(
        update={
            "events": new_events,
            "audio_mix": comp.audio_mix.model_copy(update={"sfx_events": new_sfx}),
        }
    )

    shifted_tr = stitched_transcript
    if stitched_transcript is not None:
        new_clips = []
        for cl in stitched_transcript.clips:
            new_words = [
                w.model_copy(update={"start_sec": _shift_t(w.start_sec), "end_sec": _shift_t(w.end_sec)})
                for w in cl.words
            ]
            new_segs = [
                sg.model_copy(update={"start_sec": _shift_t(sg.start_sec), "end_sec": _shift_t(sg.end_sec)})
                for sg in cl.translated_segments
            ]
            new_clips.append(
                cl.model_copy(
                    update={
                        "duration_sec": round(cl.duration_sec + sum(d for _, d in shifts), 4),
                        "words": new_words,
                        "translated_segments": new_segs,
                    }
                )
            )
        shifted_tr = stitched_transcript.model_copy(update={"clips": new_clips})

    return spliced_mp4, shifted_comp, shifted_tr


def _apply_eye_track_punchin(
    frame: Any,
    t_sec: float,
    visual_analysis: VisualAnalysisDocument | None,
    *,
    has_active_broll: bool,
    has_active_depth_fx: bool = False,
) -> Any:
    """Zero-API ($0) sub-pixel smooth speaker auto-reframe — strictly ignores tiny background crowd faces!"""
    if has_active_broll or visual_analysis is None or not visual_analysis.frames:
        return frame

    # 1. Clip-level guard: ONLY apply talking-head reframe if a REAL primary speaker face (width >= 8.5%,
    #    height >= 5.5%) is present across >=35% of the video! Prevents chasing 3% expo passers-by on POV shots!
    _MIN_SPEAKER_FW = 0.085
    _MIN_SPEAKER_FH = 0.055
    real_face_frames = sum(
        1
        for fr in visual_analysis.frames
        if fr.face_box_norm
        and len(fr.face_box_norm) >= 4
        and float(fr.face_box_norm[2]) >= _MIN_SPEAKER_FW
        and float(fr.face_box_norm[3]) >= _MIN_SPEAKER_FH
    )
    if real_face_frames < max(2, int(len(visual_analysis.frames) * 0.35)):
        return frame

    # 2. Temporally smooth ONLY primary-speaker faces over +-1.6s
    win = [s for s in visual_analysis.frames if abs(s.timestamp_sec - t_sec) <= 1.6]
    if not win:
        win = [min(visual_analysis.frames, key=lambda s: abs(s.timestamp_sec - t_sec))]

    w_sum = 0.0
    cx_acc = 0.0
    cy_acc = 0.0
    fw_acc = 0.0
    fx_samples: list[float] = []
    face_count = 0
    for s in win:
        if (
            s.face_box_norm
            and len(s.face_box_norm) >= 4
            and float(s.face_box_norm[2]) >= _MIN_SPEAKER_FW
            and float(s.face_box_norm[3]) >= _MIN_SPEAKER_FH
        ):
            dt = abs(s.timestamp_sec - t_sec)
            wt = 1.0 / (0.25 + dt * dt)
            fx = float(s.face_box_norm[0]) + 0.5 * float(s.face_box_norm[2])
            fy = (
                float(s.eye_line_y_norm)
                if s.eye_line_y_norm is not None
                else (float(s.face_box_norm[1]) + 0.38 * float(s.face_box_norm[3]))
            )
            w_sum += wt
            cx_acc += fx * wt
            cy_acc += fy * wt
            fw_acc += float(s.face_box_norm[2]) * wt
            fx_samples.append(fx)
            face_count += 1

    if face_count == 0 or w_sum <= 0.0:
        return frame

    # Spatial continuity guard: if face detections jump wildly left<->right (crowd / multiple people), stay at 1.0x!
    fx_std = float(np.std(fx_samples)) if len(fx_samples) >= 2 else 0.0
    if fx_std > 0.14:
        return frame

    cx_norm = cx_acc / w_sum
    cy_norm = cy_acc / w_sum
    avg_fw = fw_acc / w_sum

    face_conf = min(1.0, face_count / float(max(1, len(win))))
    edge_dist = min(cx_norm, 1.0 - cx_norm)
    edge_factor = min(1.0, max(0.35, edge_dist / 0.22))

    # Gentle reframe for steady distant stage speakers (capped at 1.22x) + subtle living studio drift (1.032x)
    target_zoom = 1.0
    if avg_fw < 0.14 and face_conf >= 0.70 and fx_std <= 0.05:
        target_zoom = 1.22
    elif not has_active_depth_fx:
        import math

        breath = 0.5 - 0.5 * math.cos(2.0 * math.pi * (t_sec / 7.5))
        target_zoom = 1.0 + 0.032 * breath

    base_zoom = 1.0 + (target_zoom - 1.0) * face_conf * edge_factor
    zoom = min(1.25, base_zoom)
    if zoom <= 1.003:
        return frame

    # 3. Sub-pixel `cv2.warpAffine` zoom/pan (ZERO integer pixel-snapping jitter!)
    h, w = frame.shape[:2]
    crop_w_f = w / float(zoom)
    crop_h_f = h / float(zoom)
    anchor_y = 0.40 if avg_fw < 0.14 else cy_norm
    x0_f = max(0.0, min(float(w) - crop_w_f, cx_norm * w - crop_w_f * 0.50))
    y0_f = max(0.0, min(float(h) - crop_h_f, cy_norm * h - crop_h_f * anchor_y))
    m_aff = np.array(
        [
            [zoom, 0.0, -x0_f * zoom],
            [0.0, zoom, -y0_f * zoom],
        ],
        dtype=np.float32,
    )
    return cv2.warpAffine(
        frame,
        m_aff,
        (w, h),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REPLICATE,
    )


def _draw_generic_overlay_fallback(
    canvas: Image.Image,
    event: CompositionEvent,
    width: int,
    height: int,
) -> None:
    """Clean fallback card if a Remotion-only plugin has no Python fallback renderer (9:16 & 16:9 aware)."""
    draw = ImageDraw.Draw(canvas, "RGBA")
    is_portrait = height > width
    base_dim = min(width, height)
    cx = int((0.5 if is_portrait else event.position.x_norm) * width)
    cy = int(event.position.y_norm * height)
    card_w = int(width * (0.80 if is_portrait else 0.28))
    card_h = int(base_dim * (0.15 if is_portrait else 0.14))
    x1 = max(20, min(width - card_w - 20, cx - card_w // 2))
    y1 = max(20, min(height - card_h - 20, cy - card_h // 2))
    accent = str(event.parameters.get("accent_color", "#6366f1"))
    title = str(
        event.parameters.get("headline")
        or event.parameters.get("text")
        or event.parameters.get("title")
        or event.effect_id.replace("_", " ").title()
    )
    draw_rounded_card(
        draw, (x1, y1, x1 + card_w, y1 + card_h), fill=(15, 23, 42, 224), outline=hex_to_rgba(accent, 230)
    )
    font = load_font(int(base_dim * (0.04 if is_portrait else 0.032)), bold=True)
    draw.text((x1 + 20, y1 + card_h // 2 - int(base_dim * 0.022)), title[:36], font=font, fill=(248, 250, 252, 255))


def _can_use_remotion() -> bool:
    renderer_dir = REPO_ROOT / "renderer"
    return (renderer_dir / "node_modules" / ".bin").is_dir() and bool(shutil.which("npx") or shutil.which("npx.cmd"))


def _render_remotion_alpha_overlay(
    composition: CompositionDocument,
    remotion_events: list[CompositionEvent],
    visual_analysis: VisualAnalysisDocument | None,
    stitched_transcript: TranscriptDocument | None,
    output_alpha_path: Path,
) -> bool:
    """Render all remotion_2d / remotion_3d events into a transparent alpha WebM overlay via Remotion CLI."""
    renderer_dir = REPO_ROOT / "renderer"
    if not _can_use_remotion():
        return False

    node_bin = shutil.which("node") or "node"
    npx_bin = shutil.which("npx.cmd") or shutil.which("npx") or "npx"

    # Auto-sync registry so newly dropped plugins work with zero edits
    sync = subprocess.run(
        [node_bin, "scripts/sync-registry.mjs"],
        cwd=str(renderer_dir),
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    if sync.returncode != 0:
        return False

    from app.core.caption_curator import build_curated_transcript_for_remotion

    sub_mode = "english_clause"
    for r_ev in remotion_events:
        if r_ev.track == "captions" and isinstance(r_ev.parameters, dict) and r_ev.parameters.get("subtitle_mode"):
            sub_mode = str(r_ev.parameters["subtitle_mode"])
            break
    curated_tr = build_curated_transcript_for_remotion(stitched_transcript, subtitle_mode=sub_mode)
    props_file = output_alpha_path.with_suffix(".props.json")
    props_payload = {
        "composition": composition.model_copy(update={"events": remotion_events}).model_dump(mode="json"),
        "visualAnalysis": visual_analysis.model_dump(mode="json") if visual_analysis else None,
        "stitchedTranscript": curated_tr.model_dump(mode="json") if curated_tr else None,
    }
    props_file.write_text(json.dumps(props_payload), encoding="utf-8")

    child_env = {
        **os.environ,
        "TEMP": str(output_alpha_path.parent),
        "TMP": str(output_alpha_path.parent),
    }
    hw = get_hardware_profile()
    base_cmd = [
        npx_bin,
        "remotion",
        "render",
        "src/index.ts",
        "OverlayComposition",
        str(output_alpha_path),
        f"--props={props_file}",
        "--codec=vp9",
        "--image-format=png",
        "--pixel-format=yuva420p",
        "--muted",
        "--overwrite",
    ]
    primary_cmd = [*base_cmd, f"--concurrency={hw.remotion_concurrency}"]
    if hw.remotion_gl:
        primary_cmd.append(f"--gl={hw.remotion_gl}")

    proc = subprocess.run(
        primary_cmd,
        cwd=str(renderer_dir),
        env=child_env,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=600,
        check=False,
    )
    # Safe fallback: if GPU ANGLE or higher concurrency fails on a quirky Chromium host, retry once at --concurrency=1
    if (proc.returncode != 0 or not output_alpha_path.is_file()) and (hw.remotion_gl or hw.remotion_concurrency > 1):
        proc = subprocess.run(
            [*base_cmd, "--concurrency=1"],
            cwd=str(renderer_dir),
            env=child_env,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=600,
            check=False,
        )
    props_file.unlink(missing_ok=True)
    return proc.returncode == 0 and output_alpha_path.is_file()


def _apply_render_time_matting_safety_guard(
    composition: CompositionDocument,
    a_roll_path: Path,
    registry: EffectRegistry,
    visual_analysis: VisualAnalysisDocument | None,
    stitched_transcript: TranscriptDocument | None = None,
) -> CompositionDocument:
    """Render-time hard safety guard: inspect EVERY cutout/behind-subject event window right before rendering.

    If no neural matting model is installed, local hair/body separation is poor (e.g. dark car interior),
    OR the speaker's head/body moves during the clip, automatically swap the cutout into a crisp
    After Effects full-screen motion graphic so ragged/jittery cutouts NEVER reach the rendered MP4!
    """
    import re

    from app.core.adaptive_style_engine import assess_window_matting_safety
    from app.core.auto_sfx_planner import BEHIND_SUBJECT_SKILL_IDS

    _placeholders = {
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
    }
    _all_tr_segs = [
        seg
        for cl in (stitched_transcript.clips if stitched_transcript else [])
        for seg in (cl.translated_segments or [])
    ]

    def _spoken_clause_for_window(t0: float, t1: float) -> str:
        parts = [
            str(seg.english_text or seg.original_text or "").strip()
            for seg in _all_tr_segs
            if float(seg.end_sec) >= t0 and float(seg.start_sec) <= t1
        ]
        joined = " ".join(p for p in parts if p).strip()
        if not joined:
            return ""
        clauses = [c.strip() for c in re.split(r"[.?!,;]+", joined) if len(c.strip()) >= 8]
        best = clauses[0] if clauses else joined
        words = [w.strip(".,;:-") for w in best.split() if w.strip(".,;:-")][:6]
        while len(words) > 2 and words[-1].lower() in {"on", "in", "of", "to", "for", "with", "that", "the", "a", "an"}:
            words.pop()
        return " ".join(words).strip()

    cutout_ids = set(BEHIND_SUBJECT_SKILL_IDS) | {
        "behind_subject_carousel",
        "behind_subject_pip",
        "backdrop_word",
        "frame_break",
        "shadow_puppet",
    }
    ae_available = [
        sid for sid in ("ae_kinetic_title_slate", "ae_editorial_quote_card") if registry.get(sid) is not None
    ]

    swapped_events: list[CompositionEvent] = []
    rot = 0
    changed = False

    for ev in composition.events:
        reg_item = registry.get(ev.effect_id)
        req_mask = bool(reg_item is not None and reg_item.manifest.visual_requirements.requires_subject_mask)
        is_cutout = (
            ev.track == "behind_subject"
            or ev.position.anchor == "behind_subject"
            or bool((ev.parameters or {}).get("place_behind_speaker"))
            or ev.effect_id in cutout_ids
            or req_mask
        )
        if not is_cutout or ev.track in ("captions", "b_roll", "audio_fx", "audio_sfx", "transition"):
            swapped_events.append(ev)
            continue

        win_check = assess_window_matting_safety(
            a_roll_path,
            ev.start_sec,
            ev.end_sec,
            visual_analysis=visual_analysis,
            require_neural_model=True,
        )
        if win_check.matting_clean:
            swapped_events.append(ev)
            continue

        changed = True
        if not ae_available:
            continue
        ep = dict(ev.parameters or {})
        raw_hl = str(
            ep.get("headline")
            or ep.get("big_line")
            or ep.get("place_name")
            or ep.get("word")
            or ep.get("query")
            or ep.get("hero_word")
            or ep.get("title")
            or ep.get("left_label")
            or ""
        ).strip()
        if not raw_hl or raw_hl.upper() in _placeholders:
            spoken = _spoken_clause_for_window(ev.start_sec, ev.end_sec)
            raw_hl = spoken or "KEY FEATURE"
        raw_sub = str(
            ep.get("small_line") or ep.get("subtitle") or ep.get("kicker") or ep.get("right_label") or ""
        ).strip()
        if raw_sub.upper() == raw_hl.upper() or raw_sub.upper() in _placeholders:
            raw_sub = ""
        left_l = str(ep.get("left_label") or "").strip()
        right_l = str(ep.get("right_label") or "").strip()
        if left_l and right_l and "ae_editorial_quote_card" in ae_available:
            new_sid = "ae_editorial_quote_card"
            new_params = {
                "kicker": "KEY FEATURES",
                "headline": f"{left_l} & {right_l}"[:46],
                "left_label": left_l[:18],
                "right_label": right_l[:18],
            }
        elif rot % 2 == 0 and "ae_kinetic_title_slate" in ae_available:
            new_sid = "ae_kinetic_title_slate"
            new_params = {
                "kicker": (raw_sub or "HIGHLIGHT")[:24],
                "headline": raw_hl.upper()[:44],
                "subtitle": "",
            }
        else:
            new_sid = ae_available[-1]
            new_params = {
                "kicker": (raw_sub or "KEY TAKEAWAY")[:24],
                "headline": raw_hl[:48],
            }
        rot += 1
        swapped_events.append(
            ev.model_copy(
                update={
                    "effect_id": new_sid,
                    "track": "motion_graphics",
                    "position": ev.position.model_copy(update={"anchor": "full_frame", "x_norm": 0.5, "y_norm": 0.5}),
                    "parameters": new_params,
                }
            )
        )

    return composition.model_copy(update={"events": swapped_events}) if changed else composition


def render_composition(
    a_roll_path: Path,
    composition: CompositionDocument,
    output_path: Path,
    *,
    registry: EffectRegistry,
    visual_analysis: VisualAnalysisDocument | None = None,
    stitched_transcript: TranscriptDocument | None = None,
    proxy_path: Path | None = None,
    apply_placement_solver: bool = True,
    overlay_backend: str | None = None,
    sfx_root: Path | None = None,
    subtitles_enabled: bool = True,
    subtitle_mode: str = "english_clause",
    on_progress: ProgressFn | None = None,
) -> dict[str, Any]:
    """Validate and render a complete CompositionDocument across all 4 engines into `output_path`."""
    from app.core.vram_scheduler import vram_scheduler

    vram_scheduler.acquire_stage("render")
    settings = get_settings()
    probe = probe_media(a_roll_path)
    if not probe.has_video:
        raise ValueError(f"A-roll video has no video stream: {a_roll_path}")

    resolved_comp = (
        solve_composition_placement(composition, registry, visual_analysis) if apply_placement_solver else composition
    )
    if not subtitles_enabled:
        resolved_comp = resolved_comp.model_copy(
            update={"events": [e for e in resolved_comp.events if e.track != "captions"]}
        )
    elif stitched_transcript is not None:
        from app.services.multilingual_understanding import ensure_stitched_clause_translations

        stitched_transcript = ensure_stitched_clause_translations(stitched_transcript)

    # Render-time hard safety guard: check every cutout/behind-subject event window for neural matting,
    # clean local background separation, AND subject/head movement stability right before rendering.
    resolved_comp = _apply_render_time_matting_safety_guard(
        resolved_comp, a_roll_path, registry, visual_analysis, stitched_transcript=stitched_transcript
    )

    # Ensure every graphic/3D event has a cohesive 6-Axis Skill Morph profile (frames, lines, Vector Vault props)
    from app.core.skill_morph_engine import assign_composition_morph_profiles

    _morph_genre = str(
        (resolved_comp.adaptive_style or {}).get("theme_id")
        if isinstance(resolved_comp.adaptive_style, dict)
        else ""
    )
    _genre_key = (
        "personal_family_vlog"
        if "lifestyle" in _morph_genre or "vlog" in _morph_genre
        else "hype_motivational"
        if "gym" in _morph_genre
        else "business_tech_explainer"
    )
    resolved_comp = assign_composition_morph_profiles(
        resolved_comp,
        genre=_genre_key,
        stitched_transcript=stitched_transcript,
    )

    errors = registry.validate_composition(resolved_comp, total_duration_sec=probe.duration_sec)
    if errors:
        raise EffectValidationError("Composition failed manifest validation:\n" + "\n".join(errors))

    backend_mode = (overlay_backend or settings.render_overlay_backend or "auto").lower()
    if on_progress:
        on_progress(0.08, f"Validated {len(resolved_comp.events)} composition event(s) against Effects Registry...")

    # Partition events by engine & sort by visual track z-order
    sorted_events = sorted(
        resolved_comp.events,
        key=lambda e: (TRACK_ORDER.get(e.track, 50), e.start_sec),
    )

    remotion_events: list[CompositionEvent] = []
    python_frame_events: list[tuple[CompositionEvent, Any]] = []
    python_overlay_events: list[tuple[CompositionEvent, Any]] = []

    use_remotion_pass = backend_mode == "remotion" or (backend_mode == "auto" and _can_use_remotion())

    for ev in sorted_events:
        reg = registry.get(ev.effect_id)
        if not reg:
            continue
        engine = reg.manifest.engine
        if engine in ("remotion_2d", "remotion_3d"):
            if use_remotion_pass and reg.remotion_component_path is not None:
                remotion_events.append(ev)
            else:
                mod = registry.load_python_renderer(ev.effect_id)
                python_overlay_events.append((ev, mod))
        elif engine == "ffmpeg_cv":
            mod = registry.load_python_renderer(ev.effect_id)
            if mod is not None:
                if hasattr(mod, "apply_frame"):
                    python_frame_events.append((ev, mod))
                elif hasattr(mod, "draw_overlay_rgba"):
                    python_overlay_events.append((ev, mod))

    # Place ALL render scratch files on the same drive as `output_path` (`_ai_studio_data/<proj>/_temp`), NEVER C:\Temp!
    output_path.parent.mkdir(parents=True, exist_ok=True)
    scratch_root = output_path.parent.parent / "_temp"
    scratch_root.mkdir(parents=True, exist_ok=True)
    needed_mb = max(12, int(probe.duration_sec * 5.0))
    ensure_sufficient_disk_space(scratch_root, min_free_mb=needed_mb, context_label="composition video render")

    tmp_dir_cleanup: Path | None = None
    with tempfile.TemporaryDirectory(
        prefix="studio_render_",
        dir=str(scratch_root),
        ignore_cleanup_errors=True,
    ) as tmp_str:
        tmp_dir = Path(tmp_str)
        tmp_dir_cleanup = tmp_dir
        child_env = {**os.environ, "TEMP": str(tmp_dir), "TMP": str(tmp_dir)}
        width = probe.width or resolved_comp.resolution.width
        height = probe.height or resolved_comp.resolution.height
        raw_fps = float(probe.fps or resolved_comp.fps or 30.0)
        # Snap fractional phone VFR (e.g. 29.937fps) to clean integer CFR (30fps) for judder-free playback!
        if 28.0 <= raw_fps <= 31.0:
            fps = 30.0
        elif 23.0 <= raw_fps <= 25.0:
            fps = float(round(raw_fps))
        elif 57.0 <= raw_fps <= 61.0:
            fps = 60.0
        else:
            fps = float(max(20, min(60, int(round(raw_fps)))))

        # Mode A (`cutaway_insert_pause_aroll`): splice comedy memes with full dialogue & shift downstream beats!
        eff_aroll_path, resolved_comp, stitched_transcript = _splice_paused_cutaway_inserts(
            a_roll_path,
            resolved_comp,
            stitched_transcript,
            width=width,
            height=height,
            fps=fps,
            tmp_dir=tmp_dir,
        )
        if eff_aroll_path != a_roll_path:
            probe = probe_media(eff_aroll_path)
            # Rebuild sorted event lists using shifted timestamps (excluding already-spliced comedy inserts)
            remotion_events = []
            python_frame_events = []
            python_overlay_events = []
            for ev in sorted(resolved_comp.events, key=lambda e: (TRACK_ORDER.get(e.track, 50), e.start_sec)):
                reg = registry.get(ev.effect_id)
                if not reg:
                    continue
                eng = reg.manifest.engine
                if eng in ("remotion_2d", "remotion_3d"):
                    if use_remotion_pass and reg.remotion_component_path is not None:
                        remotion_events.append(ev)
                    else:
                        python_overlay_events.append((ev, registry.load_python_renderer(ev.effect_id)))
                elif eng == "ffmpeg_cv":
                    mod = registry.load_python_renderer(ev.effect_id)
                    if mod is not None:
                        if hasattr(mod, "apply_frame"):
                            python_frame_events.append((ev, mod))
                        elif hasattr(mod, "draw_overlay_rgba"):
                            python_overlay_events.append((ev, mod))

        # Collect Mode B (`overlay_ducked_sfx`) B-roll tracks so built-in SFX ducks smoothly beneath A-roll voice
        ducked_broll_audio: list[BrollAudioOverlay] = []
        for ev in resolved_comp.events:
            raw_mp = ev.parameters.get("media_path") or ev.parameters.get("resolved_path")
            if ev.parameters.get("insert_mode") == "overlay_ducked_sfx" and raw_mp:
                mp = Path(str(raw_mp))
                if mp.is_file():
                    ducked_broll_audio.append(
                        BrollAudioOverlay(
                            file_path=mp,
                            timeline_start_sec=float(ev.start_sec),
                            duration_sec=max(0.2, float(ev.end_sec - ev.start_sec)),
                            source_start_sec=max(0.0, float(ev.parameters.get("source_start_sec", 0.0) or 0.0)),
                            gain_db=float(ev.parameters.get("broll_volume_db", -16.0) or -16.0),
                        )
                    )

        # Ensure composition resolution matches true A-roll pixels (e.g. 1080x1920, never 406x720 proxy)
        highres_comp = resolved_comp.model_copy(
            update={"resolution": resolved_comp.resolution.model_copy(update={"width": width, "height": height})}
        )
        context = EffectRenderContext(
            width=width,
            height=height,
            fps=fps,
            duration_sec=probe.duration_sec,
            visual_analysis=visual_analysis,
            stitched_transcript=stitched_transcript,
            subtitle_mode=subtitle_mode,
            temp_dir=tmp_dir,
            adaptive_style=dict(resolved_comp.adaptive_style or {}),
        )

        try:
            # Pass 0 (if Remotion enabled): Try Remotion alpha overlay FIRST so if it fails on this host,
            # every text/caption/2D/3D event falls back into Pass 1 Python rendering (zero dropped overlays!).
            alpha_webm = tmp_dir / "remotion_overlay.webm"
            remotion_rendered = False
            if remotion_events:
                if on_progress:
                    on_progress(0.14, f"Rendering {len(remotion_events)} 2D/3D text & motion overlay(s)...")
                remotion_rendered = _render_remotion_alpha_overlay(
                    highres_comp, remotion_events, visual_analysis, stitched_transcript, alpha_webm
                )
                if not remotion_rendered:
                    for ev in remotion_events:
                        mod = registry.load_python_renderer(ev.effect_id)
                        python_overlay_events.append((ev, mod))
                    python_overlay_events.sort(key=lambda item: (TRACK_ORDER.get(item[0].track, 50), item[0].start_sec))

            # Pass 1: Unified low-memory frame-accurate CV / matting / B-roll / text & motion overlay pass
            video_only_path = tmp_dir / "video_pass.mp4"
            pass2_video_src = eff_aroll_path
            if python_frame_events or python_overlay_events:
                if on_progress:
                    on_progress(0.24, "Compositing CV camera, B-roll, captions, and motion overlays...")
                cap = cv2.VideoCapture(str(eff_aroll_path))
                if not cap.isOpened():
                    raise RuntimeError(f"Failed to open A-roll for frame rendering: {a_roll_path}")

                total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or max(1, int(probe.duration_sec * fps)))
                long_edge = max(width, height)
                enc_preset = "superfast" if long_edge <= 1300 else "veryfast"
                enc_crf = 23 if long_edge <= 1300 else (20 if long_edge > 2000 else 21)
                enc_maxrate = "2400k" if long_edge <= 1300 else ("16000k" if long_edge > 2000 else "5500k")
                enc_bufsize = "4800k" if long_edge <= 1300 else ("32000k" if long_edge > 2000 else "11000k")
                video_enc_args = build_h264_encoder_args(
                    quality=enc_preset,  # type: ignore[arg-type]
                    crf=enc_crf,
                    maxrate=enc_maxrate,
                    bufsize=enc_bufsize,
                    long_edge=long_edge,
                )
                ffmpeg_pipe = subprocess.Popen(
                    [
                        "ffmpeg",
                        "-nostdin",
                        "-y",
                        "-hide_banner",
                        "-loglevel",
                        "error",
                        "-f",
                        "rawvideo",
                        "-vcodec",
                        "rawvideo",
                        "-pix_fmt",
                        "bgr24",
                        "-s",
                        f"{width}x{height}",
                        "-r",
                        f"{fps}",
                        "-i",
                        "-",
                        *video_enc_args,
                        "-fps_mode",
                        "cfr",
                        "-r",
                        f"{int(round(fps))}",
                        "-movflags",
                        "+faststart",
                        str(video_only_path),
                    ],
                    env=child_env,
                    stdin=subprocess.PIPE,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.PIPE,
                )
                import threading

                from app.core.queue import (
                    JobCancelledError,
                    check_not_cancelled,
                    is_current_job_cancelled,
                    register_job_subprocess,
                    unregister_job_subprocess,
                )

                register_job_subprocess(ffmpeg_pipe)
                stderr_chunks: list[bytes] = []

                def _drain_ffmpeg_stderr(pipe_err=ffmpeg_pipe.stderr, bucket=stderr_chunks) -> None:
                    if pipe_err is None:
                        return
                    try:
                        while True:
                            chunk = pipe_err.read(4096)
                            if not chunk:
                                break
                            bucket.append(chunk)
                    except Exception:  # noqa: BLE001
                        pass

                stderr_thread = threading.Thread(target=_drain_ffmpeg_stderr, daemon=True)
                stderr_thread.start()

                ad_mode = str(
                    (
                        resolved_comp.adaptive_style.get("visual_style_mode")
                        if isinstance(resolved_comp.adaptive_style, dict)
                        else getattr(resolved_comp.adaptive_style, "visual_style_mode", "")
                    )
                    or ""
                ).lower()
                apply_gym_grade = ad_mode == "gym_hype"
                if apply_gym_grade:
                    from app.core.gym_styles import apply_gym_teal_grade
                apply_vlog_grade = (not apply_gym_grade) and ad_mode == "vlog_cinematic"
                if apply_vlog_grade:
                    from app.core.vlog_styles import apply_vlog_warm_film_grade
                # Always apply baseline commercial warm studio grade on A-roll unless gym/vlog LUT owns the look!
                apply_agency_grade = (not apply_gym_grade) and (not apply_vlog_grade)
                if apply_agency_grade:
                    from app.core.agency_styles import apply_agency_color_grade

                from app.core.color_palettes import active_studio_palette_context

                _render_pal_id = (
                    str(
                        (
                            resolved_comp.adaptive_style.get("color_palette_id")
                            if isinstance(resolved_comp.adaptive_style, dict)
                            else getattr(resolved_comp.adaptive_style, "color_palette_id", "")
                        )
                        or ""
                    ).strip()
                    or None
                )
                _pal_ctx = active_studio_palette_context(_render_pal_id)
                _pal_ctx.__enter__()
                # Async producer/consumer pipe writer overlaps frame compositing with GPU NVENC encoding!
                frame_write_q: py_queue.Queue[bytes | None] = py_queue.Queue(maxsize=6)
                pipe_write_err: list[BaseException] = []

                def _async_pipe_writer() -> None:
                    try:
                        while True:
                            chunk = frame_write_q.get()
                            if chunk is None:
                                break
                            if ffmpeg_pipe.stdin:
                                ffmpeg_pipe.stdin.write(chunk)
                    except BaseException as exc:  # noqa: BLE001
                        pipe_write_err.append(exc)

                writer_thread = threading.Thread(target=_async_pipe_writer, daemon=True)
                writer_thread.start()
                frame_idx = 0
                try:
                    while True:
                        if pipe_write_err:
                            raise pipe_write_err[0]
                        if frame_idx % 8 == 0:
                            check_not_cancelled()
                        ok, frame = cap.read()
                        if not ok:
                            break
                        if frame.shape[1] != width or frame.shape[0] != height:
                            frame = cv2.resize(frame, (width, height))
                        t_sec = frame_idx / float(fps)

                        has_broll_now = any(
                            ev.track == "b_roll" and ev.start_sec <= t_sec <= ev.end_sec
                            for ev, _ in python_frame_events
                        )
                        has_depth_fx_now = any(
                            ev.track in ("behind_subject", "video_fx") and ev.start_sec <= t_sec <= ev.end_sec
                            for ev, _ in python_frame_events
                        )
                        has_gym_frame_now = apply_gym_grade and any(
                            ev.effect_id.startswith("gy_") and ev.start_sec <= t_sec <= ev.end_sec
                            for ev, _ in python_frame_events
                        )
                        has_vlog_frame_now = apply_vlog_grade and any(
                            ev.effect_id.startswith("vl_") and ev.start_sec <= t_sec <= ev.end_sec
                            for ev, _ in python_frame_events
                        )
                        frame = _apply_eye_track_punchin(
                            frame,
                            t_sec,
                            visual_analysis,
                            has_active_broll=has_broll_now,
                            has_active_depth_fx=has_depth_fx_now,
                        )
                        if apply_agency_grade and not has_broll_now:
                            frame = apply_agency_color_grade(frame, strength=0.76)
                        elif apply_gym_grade and not has_broll_now and not has_gym_frame_now:
                            frame = apply_gym_teal_grade(frame)
                        elif apply_vlog_grade and not has_broll_now and not has_vlog_frame_now:
                            frame = apply_vlog_warm_film_grade(frame, warm=0.72, sat=1.18)

                        context.current_frame_bgr = frame
                        for ev, mod in python_frame_events:
                            if ev.start_sec <= t_sec <= ev.end_sec:
                                prog = (t_sec - ev.start_sec) / max(1e-4, ev.end_sec - ev.start_sec)
                                try:
                                    is_pip_broll = (
                                        ev.effect_id == "b_roll_overlay"
                                        and str(ev.parameters.get("layout", "fullscreen")).strip().lower() == "top_card"
                                    )
                                    wants_split_50 = (not is_pip_broll) and (
                                        bool(ev.parameters.get("split_50_50"))
                                        or str(ev.parameters.get("layout", "")).strip().lower() == "split_50_50"
                                    )
                                    pre_ev_frame = frame.copy() if (ev.track == "b_roll" or wants_split_50) else None
                                    out_f = mod.apply_frame(frame, prog, frame_idx, ev, context)
                                    if out_f is not None:
                                        # Guard against double-face bug: ONLY split 50/50 when `out_f` actually
                                        # replaced >=72% of the frame (truly full-frame opaque graphic or B-roll)!
                                        can_split_50 = False
                                        if (
                                            wants_split_50
                                            and pre_ev_frame is not None
                                            and out_f.shape == pre_ev_frame.shape
                                        ):
                                            diff_px = np.abs(
                                                out_f.astype(np.int16) - pre_ev_frame.astype(np.int16)
                                            ).max(axis=2)
                                            changed_ratio = float(np.mean(diff_px > 10))
                                            can_split_50 = changed_ratio >= 0.72
                                        if can_split_50 and pre_ev_frame is not None:
                                            from app.core.split_screen_compositor import compose_focal_split_50_50

                                            pal_acc = (
                                                str(
                                                    (composition.adaptive_style or {}).get("accent_hex")
                                                    or ev.parameters.get("accent_hex")
                                                    or ev.parameters.get("accent_color")
                                                    or "#f59e0b"
                                                )
                                            )
                                            out_f = compose_focal_split_50_50(
                                                pre_ev_frame,
                                                out_f,
                                                progress=prog,
                                                t_sec=t_sec,
                                                visual_analysis=visual_analysis,
                                                is_broll=(ev.track == "b_roll"),
                                                accent_hex=pal_acc,
                                            )
                                        # Snappy 4-frame (0.14s) smooth dissolve-in & out on full-frame B-roll cuts
                                        elif pre_ev_frame is not None and ev.track == "b_roll":
                                            t_in = t_sec - ev.start_sec
                                            t_out = ev.end_sec - t_sec
                                            blend = min(1.0, t_in / 0.14, t_out / 0.12)
                                            if 0.0 < blend < 0.99:
                                                b_f = float(blend)
                                                out_f = cv2.addWeighted(out_f, b_f, pre_ev_frame, 1.0 - b_f, 0)
                                        frame = out_f
                                        context.current_frame_bgr = frame
                                except Exception:  # noqa: BLE001
                                    continue

                        active_overlays = [
                            (ev, mod) for ev, mod in python_overlay_events if ev.start_sec <= t_sec <= ev.end_sec
                        ]
                        if active_overlays:
                            context.current_frame_bgr = frame
                            behind_overlays = [
                                (ev, mod)
                                for ev, mod in active_overlays
                                if ev.track != "captions"
                                and (
                                    ev.track == "behind_subject"
                                    or ev.position.anchor == "behind_subject"
                                    or bool(ev.parameters.get("place_behind_speaker"))
                                )
                            ]
                            front_overlays = [
                                (ev, mod)
                                for ev, mod in active_overlays
                                if not (
                                    ev.track != "captions"
                                    and (
                                        ev.track == "behind_subject"
                                        or ev.position.anchor == "behind_subject"
                                        or bool(ev.parameters.get("place_behind_speaker"))
                                    )
                                )
                            ]
                            if behind_overlays:
                                src_speaker = frame.copy()
                                back_canvas = Image.new("RGBA", (width, height), (0, 0, 0, 0))
                                for ev, mod in behind_overlays:
                                    prog = (t_sec - ev.start_sec) / max(1e-4, ev.end_sec - ev.start_sec)
                                    try:
                                        if mod is not None and hasattr(mod, "draw_overlay_rgba"):
                                            mod.draw_overlay_rgba(back_canvas, prog, frame_idx, ev, context)
                                        else:
                                            _draw_generic_overlay_fallback(back_canvas, ev, width, height)
                                    except Exception:  # noqa: BLE001
                                        continue
                                bg_with_text = alpha_composite_bgr_over_rgba(frame, back_canvas)
                                fbox_now = None
                                if visual_analysis and visual_analysis.frames:
                                    tel_now = min(visual_analysis.frames, key=lambda fr: abs(fr.timestamp_sec - t_sec))
                                    fbox_now = tel_now.face_box_norm
                                fg_m = context.get_foreground_mask(
                                    src_speaker, face_box_norm=fbox_now, frame_idx=frame_idx
                                )
                                a3 = (fg_m.astype(np.float32) / 255.0)[:, :, None]
                                frame = np.clip(
                                    src_speaker.astype(np.float32) * a3 + bg_with_text.astype(np.float32) * (1.0 - a3),
                                    0,
                                    255,
                                ).astype(np.uint8)
                                context.current_frame_bgr = frame

                            if front_overlays:
                                canvas = Image.new("RGBA", (width, height), (0, 0, 0, 0))
                                non_cap_canvas = Image.new("RGBA", (width, height), (0, 0, 0, 0))
                                has_non_cap = False
                                for ev, mod in front_overlays:
                                    prog = (t_sec - ev.start_sec) / max(1e-4, ev.end_sec - ev.start_sec)
                                    is_cap = ev.track == "captions"
                                    if not is_cap:
                                        has_non_cap = True
                                    try:
                                        y_nudge_norm = float(ev.parameters.get("_qa_y_nudge_norm") or 0.0)
                                        force_scrim = bool(ev.parameters.get("_qa_force_dark_scrim"))
                                        fit_top_box = bool(ev.parameters.get("_qa_fit_top_box"))
                                        has_morph_vec = isinstance(ev.parameters.get("_morph"), dict) and bool(
                                            ev.parameters["_morph"].get("vector_id")
                                        )
                                        if not is_cap and (
                                            abs(y_nudge_norm) > 0.005 or force_scrim or fit_top_box or has_morph_vec
                                        ):
                                            from app.core.skill_morph_engine import composite_morph_companion_vector
                                            from app.services.visual_qa_gate import apply_qa_overlay_transforms

                                            ev_layer = Image.new("RGBA", (width, height), (0, 0, 0, 0))
                                            if mod is not None and hasattr(mod, "draw_overlay_rgba"):
                                                mod.draw_overlay_rgba(ev_layer, prog, frame_idx, ev, context)
                                            else:
                                                _draw_generic_overlay_fallback(ev_layer, ev, width, height)
                                            ev_layer = apply_qa_overlay_transforms(
                                                ev_layer, ev.parameters or {}, width, height
                                            )
                                            if has_morph_vec:
                                                _ad_st = (
                                                    resolved_comp.adaptive_style
                                                    if isinstance(resolved_comp.adaptive_style, dict)
                                                    else {}
                                                )
                                                composite_morph_companion_vector(
                                                    ev_layer,
                                                    ev,
                                                    prog,
                                                    frame_idx,
                                                    bbox=ev_layer.getbbox(),
                                                    primary_hex=str(_ad_st.get("primary_hex") or "#F59E0B"),
                                                    secondary_hex=str(_ad_st.get("secondary_hex") or "#0EA5E9"),
                                                    accent_hex=str(_ad_st.get("accent_hex") or "#EC4899"),
                                                )
                                            non_cap_canvas.alpha_composite(ev_layer)
                                        else:
                                            target_c = canvas if is_cap else non_cap_canvas
                                            if mod is not None and hasattr(mod, "draw_overlay_rgba"):
                                                mod.draw_overlay_rgba(target_c, prog, frame_idx, ev, context)
                                            else:
                                                _draw_generic_overlay_fallback(target_c, ev, width, height)
                                    except Exception:  # noqa: BLE001
                                        continue
                                if has_non_cap:
                                    # Fast dirty-rect readability guard: boost shadow ONLY inside non-transparent bbox!
                                    nc_bbox = non_cap_canvas.getbbox()
                                    if nc_bbox is not None:
                                        rx0 = max(0, nc_bbox[0] - 8)
                                        ry0 = max(0, nc_bbox[1] - 8)
                                        rx1 = min(width, nc_bbox[2] + 8)
                                        ry1 = min(height, nc_bbox[3] + 8)
                                        if rx1 > rx0 and ry1 > ry0:
                                            # 8x strided luma median (~400x faster than full-frame median, +/-1 accuracy)
                                            bg_luma_est = float(
                                                np.median(
                                                    cv2.cvtColor(
                                                        frame[: max(1, height // 2) : 8, ::8],
                                                        cv2.COLOR_BGR2GRAY,
                                                    )
                                                )
                                            )
                                            if bg_luma_est >= 150.0:
                                                nc_roi = np.asarray(
                                                    non_cap_canvas.crop((rx0, ry0, rx1, ry1)),
                                                    dtype=np.uint8,
                                                )
                                                bright_px = (
                                                    (nc_roi[:, :, 3] > 140)
                                                    & (nc_roi[:, :, 0] > 210)
                                                    & (nc_roi[:, :, 1] > 210)
                                                    & (nc_roi[:, :, 2] > 210)
                                                )
                                                if int(np.count_nonzero(bright_px)) > 40:
                                                    sh_mask = cv2.dilate(
                                                        (bright_px.astype(np.uint8) * 255),
                                                        np.ones((5, 5), np.uint8),
                                                        iterations=1,
                                                    )
                                                    sh_mask = cv2.GaussianBlur(sh_mask, (7, 7), 1.8)
                                                    sh_a = np.minimum(
                                                        220, (sh_mask.astype(np.uint16) * 200) // 255
                                                    )[:, :, None]
                                                    inv_a = 255 - sh_a
                                                    roi_f = frame[ry0:ry1, rx0:rx1].astype(np.uint16)
                                                    # Shadow tint RGB(10,14,24) -> BGR(24,14,10)
                                                    sh_bgr = np.array([24, 14, 10], dtype=np.uint16)[None, None, :]
                                                    frame[ry0:ry1, rx0:rx1] = (
                                                        (roi_f * inv_a + sh_bgr * sh_a + 127) // 255
                                                    ).astype(np.uint8)
                                        frame = alpha_composite_bgr_over_rgba(frame, non_cap_canvas)
                                frame = alpha_composite_bgr_over_rgba(frame, canvas)

                        if ffmpeg_pipe.stdin:
                            frame_write_q.put(frame.tobytes())
                        frame_idx += 1
                        if on_progress and frame_idx % max(1, int(fps)) == 0:
                            pct = 0.24 + 0.50 * min(1.0, frame_idx / float(max(total_frames, 1)))
                            on_progress(pct, f"Compositing frame {frame_idx}/{total_frames}...")
                finally:
                    if pipe_write_err:
                        while not frame_write_q.empty():
                            try:
                                frame_write_q.get_nowait()
                            except py_queue.Empty:
                                break
                    try:
                        frame_write_q.put(None, timeout=5.0)
                    except py_queue.Full:
                        pass
                    writer_thread.join(timeout=30.0)
                    _pal_ctx.__exit__(None, None, None)
                    cap.release()
                    context.close()
                    try:
                        if ffmpeg_pipe.stdin and not ffmpeg_pipe.stdin.closed:
                            ffmpeg_pipe.stdin.flush()
                            ffmpeg_pipe.stdin.close()
                    except Exception:  # noqa: BLE001
                        pass
                    try:
                        ffmpeg_pipe.wait(timeout=300)
                    except subprocess.TimeoutExpired:
                        ffmpeg_pipe.kill()
                        ffmpeg_pipe.wait()
                    finally:
                        stderr_thread.join(timeout=5.0)
                        unregister_job_subprocess(ffmpeg_pipe)
                    stderr_bytes = b"".join(stderr_chunks)
                    if is_current_job_cancelled():
                        raise JobCancelledError("Stopped by user")
                    if ffmpeg_pipe.returncode != 0:
                        raise RuntimeError(
                            f"FFmpeg rawvideo encode failed (rc={ffmpeg_pipe.returncode}): "
                            f"{stderr_bytes.decode('utf-8', 'replace').strip()}"
                        )
                pass2_video_src = video_only_path

            # Pass 2: Composite Remotion Alpha Overlay if Pass 0 succeeded, else mux Pass 1 with A-roll dialogue
            composited_video = tmp_dir / "composited_with_dialogue.mp4"
            if remotion_rendered and alpha_webm.is_file():
                if on_progress:
                    on_progress(0.78, "Compositing Remotion 2D/3D alpha layer over video...")
                long_edge2 = max(width, height)
                enc_crf2 = 23 if long_edge2 <= 1300 else (20 if long_edge2 > 2000 else 21)
                enc_maxrate2 = "2400k" if long_edge2 <= 1300 else ("16000k" if long_edge2 > 2000 else "5500k")
                enc_bufsize2 = "4800k" if long_edge2 <= 1300 else ("32000k" if long_edge2 > 2000 else "11000k")
                run_ffmpeg_adaptive_encode(
                    [
                        "-y",
                        "-i",
                        str(pass2_video_src),
                        "-c:v",
                        "libvpx-vp9",
                        "-i",
                        str(alpha_webm),
                        "-i",
                        str(eff_aroll_path),
                        "-filter_complex",
                        "[0:v][1:v]overlay=0:0:shortest=1[vout]",
                        "-map",
                        "[vout]",
                        "-map",
                        "2:a:0?",
                    ],
                    [
                        "-fps_mode",
                        "cfr",
                        "-r",
                        f"{int(round(fps))}",
                        "-movflags",
                        "+faststart",
                        "-c:a",
                        "aac",
                        "-b:a",
                        "256k",
                        str(composited_video),
                    ],
                    quality="veryfast",
                    crf=enc_crf2,
                    maxrate=enc_maxrate2,
                    bufsize=enc_bufsize2,
                    long_edge=long_edge2,
                )
            else:
                run_ffmpeg(
                    [
                        "-y",
                        "-i",
                        str(pass2_video_src),
                        "-i",
                        str(eff_aroll_path),
                        "-map",
                        "0:v:0",
                        "-map",
                        "1:a:0?",
                        "-c:v",
                        "copy",
                        "-c:a",
                        "aac",
                        "-b:a",
                        "256k",
                        "-shortest",
                        str(composited_video),
                    ]
                )

            # Immediately free intermediate Pass 0 & Pass 1 files before Pass 3 audio mastering!
            video_only_path.unlink(missing_ok=True)
            alpha_webm.unlink(missing_ok=True)

            # Pass 3: Engine D (Audio SFX + Dialogue-Gated Volume Ducking + -14 LUFS Master)
            if on_progress:
                on_progress(0.84, "Mixing timed SFX cues and dialogue-ducked music bed (-14 LUFS)...")
            mix_composition_audio(
                composited_video,
                resolved_comp.audio_mix,
                output_path,
                sfx_root=sfx_root,
                broll_audio_overlays=ducked_broll_audio,
            )
            composited_video.unlink(missing_ok=True)
        finally:
            context.close()
            gc.collect()

    # Best-effort delayed cleanup of Windows/Chromium GPUCache folders that may release locks ~0.3s after exit
    if tmp_dir_cleanup is not None and tmp_dir_cleanup.exists():
        import shutil as _shutil
        import time as _time

        _time.sleep(0.35)
        _shutil.rmtree(tmp_dir_cleanup, ignore_errors=True)

    final_proxy: str | None = None
    if proxy_path is not None:
        if on_progress:
            on_progress(0.94, "Generating 720p preview proxy for final render...")
        generate_video_proxy(output_path, proxy_path, max_height=720)
        final_proxy = str(proxy_path)

    out_probe = probe_media(output_path)
    return {
        "output_path": str(output_path),
        "proxy_path": final_proxy,
        "duration_sec": out_probe.duration_sec,
        "width": out_probe.width,
        "height": out_probe.height,
        "event_count": len(resolved_comp.events),
        "remotion_used": remotion_rendered,
    }
