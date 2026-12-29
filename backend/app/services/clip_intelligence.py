"""Hybrid Per-Clip Frame & Scene Intelligence Engine (`_ai_studio_data/<proj>/clip_intel/`).

Analyzes each raw/proxy clip ONCE and stores organized `.txt`, `.json`, and `.jsonl` files on disk:
1. Local $0 OpenCV pass: speaker box, face box, eye coordinates, face count, brightness/contrast/lighting,
   warmth, dominant & accent RGB/HSV colors, motion energy, and safe zones -> `frame_telemetry.jsonl`.
2. Multimodal AI scene understanding pass: subjects in frame, emotions, actions, visual context, and
   aligned bilingual speech -> `clip_intel.json` + human-readable `clip_report.txt`.
3. Self-updating on-demand deep lookup (`query_and_enrich_clip_intelligence`): whenever a user prompt or AI
   stage asks about a person, moment, reaction, or object not yet in `clip_intel.json`, inspects candidate
   video timestamps, appends permanent `LearnedClipFact` entries, and refreshes `clip_report.txt` for all future edits!
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import uuid
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, TypeVar

import cv2
import numpy as np
from pydantic import BaseModel, Field

from app.ai import AIProvider, UploadedMediaHandle, get_ai_provider
from app.config import get_settings
from app.core.cost_tracker import api_cost_context
from app.core.ffmpeg_utils import probe_media
from app.core.storage import StorageManager, sanitize_filename
from app.schemas.clip_intelligence import (
    ClipIntelligenceDocument,
    ClipSceneSegment,
    FrameIntelSample,
    LearnedClipFact,
    ProjectClipIntelligenceSummary,
)
from app.schemas.transcript import ClipTranscript, TranscriptDocument
from app.services.visual_analysis import _compute_safe_zones, _detect_subject_salience

ProgressFn = Callable[[float, str], None]
_ModelT = TypeVar("_ModelT", bound=BaseModel)


class _AISceneUnderstandingItem(BaseModel):
    scene_id: str
    shot_type: str = "talking_head"
    subjects_in_frame: list[str] = Field(default_factory=list)
    emotions: str = "engaged"
    visual_summary: str = ""


class _AIClipVisionResponse(BaseModel):
    overall_visual_summary: str = ""
    scenes: list[_AISceneUnderstandingItem] = Field(default_factory=list)


class _AIBatchedClipVisionItem(BaseModel):
    asset_id: str
    overall_visual_summary: str = ""
    scenes: list[_AISceneUnderstandingItem] = Field(default_factory=list)


class _AIBatchedVisionResponse(BaseModel):
    clips: list[_AIBatchedClipVisionItem] = Field(default_factory=list)


class _AIDeepQueryFinding(BaseModel):
    matched: bool = False
    start_sec: float = 0.0
    end_sec: float = 1.0
    finding: str = ""
    subjects_mentioned: list[str] = Field(default_factory=list)
    emotions_or_actions: str = ""
    usable_as_cutaway: bool = False


def _call_vision_with_fallback(
    ai: AIProvider,
    *,
    system_prompt: str,
    user_prompt: str,
    response_model: type[_ModelT],
    media: list[UploadedMediaHandle],
    max_retries: int = 2,
) -> _ModelT:
    """Call `gemini-3.8-flash` (primary) with automatic fallback if a model tier is unavailable."""
    settings = get_settings()
    candidates = list(
        dict.fromkeys(
            [
                settings.gemini_model_clip_intel,
                settings.gemini_model_transcribe,
                settings.gemini_model_storyboard,
            ]
        )
    )
    last_exc: Exception | None = None
    for mdl in candidates:
        try:
            return ai.generate_structured(
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                response_model=response_model,
                model=mdl,
                media=media,
                max_retries=max_retries,
            )
        except Exception as exc:  # noqa: BLE001
            last_exc = exc
            continue
    if last_exc is not None:
        raise last_exc
    raise RuntimeError("No clip intelligence vision model configured.")


def _load_cascades() -> tuple[cv2.CascadeClassifier | None, cv2.CascadeClassifier | None]:
    face_xml = Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"
    eye_xml = Path(cv2.data.haarcascades) / "haarcascade_eye.xml"
    face_clf = cv2.CascadeClassifier(str(face_xml)) if face_xml.is_file() else None
    eye_clf = cv2.CascadeClassifier(str(eye_xml)) if eye_xml.is_file() else None
    if face_clf is not None and face_clf.empty():
        face_clf = None
    if eye_clf is not None and eye_clf.empty():
        eye_clf = None
    return face_clf, eye_clf


def _bgr_to_hex(bgr: np.ndarray | tuple[float, float, float]) -> str:
    b, g, r = int(np.clip(bgr[0], 0, 255)), int(np.clip(bgr[1], 0, 255)), int(np.clip(bgr[2], 0, 255))
    return f"#{r:02x}{g:02x}{b:02x}"


def _analyze_lighting_and_colors(frame_bgr: np.ndarray) -> dict[str, Any]:
    small = cv2.resize(frame_bgr, (96, 54), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    ycrcb = cv2.cvtColor(small, cv2.COLOR_BGR2YCrCb)

    luma = float(np.mean(ycrcb[:, :, 0]) / 255.0)
    contrast = float(np.clip(np.std(ycrcb[:, :, 0]) / 75.0, 0.0, 1.0))
    sat = float(np.mean(hsv[:, :, 1]) / 255.0)

    if luma < 0.28:
        lighting = "low_light"
    elif luma > 0.74:
        lighting = "high_key_bright"
    elif contrast > 0.72:
        lighting = "high_contrast_dramatic"
    else:
        lighting = "balanced_studio"

    mean_b, _, mean_r = [float(x) for x in np.mean(small.reshape(-1, 3), axis=0)]
    if mean_r - mean_b > 16.0:
        warmth = "warm"
    elif mean_b - mean_r > 16.0:
        warmth = "cool"
    else:
        warmth = "neutral"

    pixels = small.reshape(-1, 3)
    med_bgr = np.median(pixels, axis=0)
    dominant_hex = _bgr_to_hex(med_bgr)

    sat_flat = hsv[:, :, 1].reshape(-1)
    val_flat = hsv[:, :, 2].reshape(-1)
    vivid_mask = (sat_flat > 75) & (val_flat > 65)
    if np.any(vivid_mask):
        vivid_bgr = np.median(pixels[vivid_mask], axis=0)
        accent_hex = _bgr_to_hex(vivid_bgr)
    else:
        accent_hex = "#f59e0b" if warmth == "warm" else "#38bdf8"

    return {
        "brightness_luma": round(luma, 3),
        "contrast_score": round(contrast, 3),
        "saturation": round(sat, 3),
        "lighting_condition": lighting,
        "color_warmth": warmth,
        "dominant_hex": dominant_hex,
        "accent_hex": accent_hex,
    }


def _speaker_horiz_zone(box: list[float] | None) -> str:
    if not box:
        return "center"
    cx = box[0] + 0.5 * box[2]
    if cx < 0.38:
        return "left_third"
    if cx > 0.62:
        return "right_third"
    return "center"


def _format_ts(sec: float) -> str:
    m = int(sec // 60)
    s = sec - m * 60
    return f"{m:02d}:{s:05.2f}"


def write_clip_report_txt(doc: ClipIntelligenceDocument, target_txt: Path) -> None:
    """Write a detailed, human-readable `.txt` intelligence report for this clip."""
    lines = [
        f"=== CLIP INTELLIGENCE REPORT: {doc.filename} ({doc.asset_id}) ===",
        f"Duration: {doc.duration_sec:.2f}s | Sampled Frames: {doc.total_frames_sampled} (@ {doc.sample_fps:.1f} fps)",
        f"Primary Speaker Framing: {doc.primary_speaker_location} | Eye-Line Track Center: {doc.average_eye_norm}",
        f"Overall Lighting: {doc.overall_lighting} | Key Color Palette: {', '.join(doc.overall_colors_hex)}",
        f"Visual Overview: {doc.overall_visual_summary}",
        f"Frame-by-Frame Telemetry File: {Path(doc.telemetry_jsonl_path).name if doc.telemetry_jsonl_path else 'N/A'}",
        "",
        "--- SCENE-BY-SCENE VISUAL, LIGHTING, COLOR, EMOTION & SPEECH TIMELINE ---",
    ]
    for sc in doc.scenes:
        lines.append(f"[{_format_ts(sc.start_sec)} -> {_format_ts(sc.end_sec)}] ({sc.scene_id} | {sc.shot_type})")
        lines.append(
            f"  Speaker: {sc.speaker_location} | Eye Focus: {sc.eye_focus_norm} | Lighting: {sc.lighting_summary}"
        )
        subj_lbl = ", ".join(sc.subjects_in_frame) or "Speaker"
        lines.append(f"  Colors: {', '.join(sc.color_palette_hex)} | Subjects: {subj_lbl} | Emotion: {sc.emotions}")
        if sc.visual_summary:
            lines.append(f"  Visuals: {sc.visual_summary}")
        if sc.spoken_text:
            lines.append(f"  Spoken: {sc.spoken_text}")
        if sc.english_meaning and sc.english_meaning != sc.spoken_text:
            lines.append(f"  English Meaning: {sc.english_meaning}")
        lines.append("")

    if doc.learned_facts:
        lines.append("--- SELF-UPDATED / LEARNED EDITING FACTS (FROM PROMPTS & DEEP INSPECTIONS) ---")
        for lf in doc.learned_facts:
            cut_tag = " [USABLE CUTAWAY]" if lf.usable_as_cutaway else ""
            span_lbl = f"[{_format_ts(lf.start_sec)} -> {_format_ts(lf.end_sec)}]{cut_tag}"
            lines.append(f"{span_lbl} Query='{lf.source_query}': {lf.finding}")
            if lf.subjects_mentioned:
                lines.append(f"  Subjects: {', '.join(lf.subjects_mentioned)} | Mood/Action: {lf.emotions_or_actions}")
        lines.append("")

    target_txt.parent.mkdir(parents=True, exist_ok=True)
    target_txt.write_text("\n".join(lines), encoding="utf-8")


def write_project_master_intel_txt(
    project_id: str,
    docs: list[ClipIntelligenceDocument],
    intel_root: Path,
) -> Path:
    master_txt = intel_root / "project_intel_index.txt"
    lines = [
        f"=== PROJECT DEEP CLIP INTELLIGENCE INDEX ({project_id}) ===",
        f"Total Indexed Clips: {len(docs)}",
        f"Updated At: {datetime.now(UTC).isoformat()}",
        "",
    ]
    for doc in docs:
        cols_lbl = ", ".join(doc.overall_colors_hex[:3])
        lines.append(
            f"* {doc.filename} ({doc.asset_id}) — {doc.duration_sec:.1f}s | Speaker: {doc.primary_speaker_location} | "
            f"Eye: {doc.average_eye_norm} | Lighting: {doc.overall_lighting} | Colors: {cols_lbl}"
        )
        lines.append(f"  Summary: {doc.overall_visual_summary}")
        for sc in doc.scenes:
            lines.append(
                f"    - [{_format_ts(sc.start_sec)}-{_format_ts(sc.end_sec)}] {sc.shot_type} | "
                f"Subjects: {', '.join(sc.subjects_in_frame) or 'Speaker'} | Emotion: {sc.emotions} | "
                f"Speech: {(sc.english_meaning or sc.spoken_text)[:110]}"
            )
        for lf in doc.learned_facts:
            lines.append(
                f"    + [LEARNED FACT {_format_ts(lf.start_sec)}-{_format_ts(lf.end_sec)}] {lf.finding} "
                f"(Subjects: {', '.join(lf.subjects_mentioned)})"
            )
        lines.append("")
    master_txt.write_text("\n".join(lines), encoding="utf-8")
    (intel_root / "project_intel_index.json").write_text(
        json.dumps([d.model_dump(mode="json") for d in docs], ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return master_txt


def clip_folder_for_asset(intel_root: Path, asset_id: str, filename: str) -> Path:
    stem = Path(sanitize_filename(filename)).stem[:36] or "clip"
    folder = intel_root / f"{stem}_{asset_id}"
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def _extract_sampled_frames_fast(
    video_path: Path,
    *,
    folder: Path,
    duration: float,
    src_fps: float,
    max_src_dim: int,
    sample_fps: float,
) -> list[tuple[float, np.ndarray]]:
    """Grab scaled <=320px sample frames via instant MP4 byte-offset `-ss` seeks (~1.5s even on 5 GB 8K clips!)."""
    use_seek_fast = max_src_dim >= 1920 or duration > 15.0
    decoded: list[tuple[float, np.ndarray]] = []

    if use_seek_fast:
        tmp_smp = folder / "_tmp_smp"
        shutil.rmtree(tmp_smp, ignore_errors=True)
        tmp_smp.mkdir(parents=True, exist_ok=True)
        try:
            # Cap sample count so a 15s 8K clip grabs ~4 keyframes (~0.6s) and a 7-min 8K clip grabs 12 (~1.8s)
            if max_src_dim >= 2160:
                n_targets = min(12, max(3, int(round(duration / 6.0))))
            else:
                n_targets = min(18, max(4, int(round(duration / 4.5))))

            safe_end = max(0.0, duration - min(2.2, duration * 0.15))
            if n_targets <= 1 or safe_end <= 0.05:
                target_ts = [0.0]
            else:
                target_ts = [round((i / float(n_targets - 1)) * safe_end, 2) for i in range(n_targets)]

            def _grab_single_seek(pair: tuple[int, float]) -> tuple[float, Path | None]:
                idx_t, t_val = pair
                out_bmp = tmp_smp / f"smp_{idx_t:03d}.bmp"
                for use_nk in (True, False):
                    cmd = [
                        "ffmpeg",
                        "-nostdin",
                        "-hide_banner",
                        "-loglevel",
                        "error",
                        "-threads",
                        "2",
                        "-ss",
                        f"{t_val:.2f}",
                        *(["-skip_frame", "nokey"] if use_nk else []),
                        "-i",
                        str(video_path),
                        "-an",
                        "-sn",
                        "-frames:v",
                        "1",
                        "-vf",
                        "scale=min(320\\,iw):-2",
                        "-y",
                        str(out_bmp),
                    ]
                    try:
                        subprocess.run(
                            cmd,
                            stdin=subprocess.DEVNULL,
                            capture_output=True,
                            timeout=25,
                            check=False,
                        )
                    except Exception:  # noqa: BLE001
                        continue
                    if out_bmp.is_file() and out_bmp.stat().st_size > 256:
                        return (t_val, out_bmp)
                return (t_val, None)

            from app.core.hardware_profile import get_hardware_profile

            with ThreadPoolExecutor(max_workers=get_hardware_profile().clip_intel_workers) as pool:
                grabbed = list(pool.map(_grab_single_seek, enumerate(target_ts)))

            for t_val, bmp_path in grabbed:
                if bmp_path is None or not bmp_path.is_file():
                    continue
                img = cv2.imread(str(bmp_path))
                if img is not None:
                    decoded.append((t_val, img))
        finally:
            shutil.rmtree(tmp_smp, ignore_errors=True)

        if decoded:
            return decoded

    # Lightweight sequential OpenCV fallback ONLY for tiny/short clips (<1920p and <=15s)
    if max_src_dim < 1920 and duration <= 15.0:
        step = max(1, int(round(src_fps / max(0.5, sample_fps))))
        cap = cv2.VideoCapture(str(video_path))
        if cap.isOpened():
            try:
                frame_idx = 0
                while len(decoded) < 36:
                    ok, raw_fr = cap.read()
                    if not ok or raw_fr is None:
                        break
                    if frame_idx % step == 0:
                        fh0, fw0 = raw_fr.shape[:2]
                        if max(fh0, fw0) > 320:
                            sc_ratio = 320.0 / float(max(fh0, fw0))
                            raw_fr = cv2.resize(
                                raw_fr,
                                (max(2, int(fw0 * sc_ratio)), max(2, int(fh0 * sc_ratio))),
                                interpolation=cv2.INTER_AREA,
                            )
                        decoded.append((round(frame_idx / max(src_fps, 1.0), 3), raw_fr))
                    frame_idx += 1
            finally:
                cap.release()
    return decoded


def _build_clip_contact_sheet(
    scenes: list[ClipSceneSegment],
    target_jpg: Path,
    *,
    clip_label: str,
) -> Path | None:
    """Build a compact labeled grid (`contact_sheet.jpg`, ~45 KB) of up to 6 scene keyframes."""
    tiles: list[np.ndarray] = []
    tile_w, tile_h = 280, 280
    for sc in scenes[:6]:
        if not sc.keyframe_path or not Path(sc.keyframe_path).is_file():
            continue
        im = cv2.imread(str(sc.keyframe_path))
        if im is None:
            continue
        ih, iw = im.shape[:2]
        scale = min(tile_w / float(max(iw, 1)), tile_h / float(max(ih, 1)))
        nw, nh = max(2, int(iw * scale)), max(2, int(ih * scale))
        resized = cv2.resize(im, (nw, nh), interpolation=cv2.INTER_AREA)
        canvas = np.full((tile_h, tile_w, 3), 18, dtype=np.uint8)
        y0 = (tile_h - nh) // 2
        x0 = (tile_w - nw) // 2
        canvas[y0 : y0 + nh, x0 : x0 + nw] = resized
        cv2.rectangle(canvas, (0, 0), (tile_w, 28), (12, 12, 16), -1)
        lbl = f"{clip_label[:14]} {sc.scene_id} {sc.start_sec:.0f}-{sc.end_sec:.0f}s"
        cv2.putText(canvas, lbl, (6, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (245, 245, 255), 1, cv2.LINE_AA)
        tiles.append(canvas)

    if not tiles:
        return None
    cols = min(3, len(tiles))
    rows = (len(tiles) + cols - 1) // cols
    sheet = np.full((rows * tile_h, cols * tile_w, 3), 12, dtype=np.uint8)
    for idx_t, tile in enumerate(tiles):
        r, c = divmod(idx_t, cols)
        sheet[r * tile_h : (r + 1) * tile_h, c * tile_w : (c + 1) * tile_w] = tile
    target_jpg.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(target_jpg), sheet, [int(cv2.IMWRITE_JPEG_QUALITY), 76])
    return target_jpg if target_jpg.is_file() else None


def _apply_vision_item_to_doc(
    doc: ClipIntelligenceDocument,
    vis_overall: str,
    vis_scenes: list[_AISceneUnderstandingItem],
    *,
    intel_root: Path,
) -> ClipIntelligenceDocument:
    by_sc = {item.scene_id: item for item in vis_scenes}
    new_scenes = [
        sc.model_copy(
            update={
                "shot_type": by_sc[sc.scene_id].shot_type or sc.shot_type,
                "subjects_in_frame": by_sc[sc.scene_id].subjects_in_frame or sc.subjects_in_frame,
                "emotions": by_sc[sc.scene_id].emotions or sc.emotions,
                "visual_summary": by_sc[sc.scene_id].visual_summary or sc.visual_summary,
            }
        )
        if sc.scene_id in by_sc
        else sc
        for sc in doc.scenes
    ]
    updated = doc.model_copy(
        update={
            "overall_visual_summary": vis_overall or doc.overall_visual_summary,
            "scenes": new_scenes,
        }
    )
    folder = clip_folder_for_asset(intel_root, updated.asset_id, updated.filename)
    (folder / "clip_intel.json").write_text(
        json.dumps(updated.model_dump(mode="json"), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    write_clip_report_txt(updated, folder / "clip_report.txt")
    return updated


def analyze_single_clip_intelligence(
    *,
    project_id: str,
    asset_id: str,
    filename: str,
    video_path: Path,
    clip_transcript: ClipTranscript | None = None,
    intel_root: Path,
    sample_fps: float = 4.0,
    force_refresh: bool = False,
    provider: AIProvider | None = None,
    run_ai_vision: bool = True,
) -> ClipIntelligenceDocument:
    """Analyze a video clip once, saving `.jsonl`, `.json`, and `.txt` inside `clip_intel/`."""
    folder = clip_folder_for_asset(intel_root, asset_id, filename)
    json_path = folder / "clip_intel.json"
    txt_path = folder / "clip_report.txt"
    jsonl_path = folder / "frame_telemetry.jsonl"

    if json_path.is_file() and not force_refresh:
        try:
            cached = ClipIntelligenceDocument.model_validate_json(json_path.read_text(encoding="utf-8"))
            if not txt_path.is_file():
                write_clip_report_txt(cached, txt_path)
            return cached
        except Exception:  # noqa: BLE001
            pass

    probe = probe_media(video_path)
    duration = max(0.1, float(probe.duration_sec or 0.1))
    src_fps = float(probe.fps or 30.0)
    max_src_dim = max(int(probe.width or 0), int(probe.height or 0))

    decoded_frames = _extract_sampled_frames_fast(
        video_path,
        folder=folder,
        duration=duration,
        src_fps=src_fps,
        max_src_dim=max_src_dim,
        sample_fps=sample_fps,
    )

    from app.services.visual_analysis import _YUNET_MODEL_PATH, detect_faces_and_eyes_yunet

    use_yunet = _YUNET_MODEL_PATH.is_file() and hasattr(cv2, "FaceDetectorYN")
    face_clf, eye_clf = (None, None) if use_yunet else _load_cascades()
    samples: list[FrameIntelSample] = []
    prev_gray: np.ndarray | None = None

    def _process_one_frame(frame_bgr: np.ndarray, t_sec: float) -> FrameIntelSample:
        nonlocal prev_gray
        h, w = frame_bgr.shape[:2]
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)

        face_box: list[float] | None = None
        eye_norm: list[float] | None = None
        face_count = 0
        if use_yunet:
            yn_hits = detect_faces_and_eyes_yunet(
                frame_bgr,
                max_det_dim=480,
                min_face_px=max(18, min(w, h) // 20),
            )
            if yn_hits:
                face_count = len(yn_hits)
                best = max(yn_hits, key=lambda item: item["box"][2] * item["box"][3])
                fx, fy, fw, fh = best["box"]
                ex, ey = best["eye_center"]
                face_box = [round(fx / w, 4), round(fy / h, 4), round(fw / w, 4), round(fh / h, 4)]
                eye_norm = [round(max(0.0, min(1.0, ex / w)), 4), round(max(0.0, min(1.0, ey / h)), 4)]
        elif face_clf is not None:
            faces = face_clf.detectMultiScale(
                gray,
                scaleFactor=1.15,
                minNeighbors=4,
                minSize=(max(20, w // 18), max(20, h // 18)),
            )
            if len(faces) > 0:
                face_count = int(len(faces))
                fx, fy, fw, fh = max(faces, key=lambda r: r[2] * r[3])
                face_box = [round(fx / w, 4), round(fy / h, 4), round(fw / w, 4), round(fh / h, 4)]
                eye_x = round((fx + 0.5 * fw) / w, 4)
                eye_y = round((fy + 0.36 * fh) / h, 4)
                if eye_clf is not None:
                    roi_gray = gray[fy : fy + int(fh * 0.65), fx : fx + fw]
                    if roi_gray.size > 0:
                        eyes = eye_clf.detectMultiScale(roi_gray, scaleFactor=1.12, minNeighbors=3)
                        if len(eyes) > 0:
                            ex_avg = float(np.mean([fx + ex + 0.5 * ew for (ex, ey, ew, eh) in eyes]))
                            ey_avg = float(np.mean([fy + ey + 0.5 * eh for (ex, ey, ew, eh) in eyes]))
                            eye_x = round(ex_avg / w, 4)
                            eye_y = round(ey_avg / h, 4)
                eye_norm = [eye_x, eye_y]

        subj_box, motion = _detect_subject_salience(frame_bgr, prev_gray)
        prev_gray = gray
        if eye_norm is None and subj_box:
            eye_norm = [
                round(subj_box[0] + 0.5 * subj_box[2], 4),
                round(subj_box[1] + 0.22 * subj_box[3], 4),
            ]

        lc = _analyze_lighting_and_colors(frame_bgr)
        zones = _compute_safe_zones(gray, face_box, subj_box)
        best_zone = zones[0].zone if zones else "lower_third"
        return FrameIntelSample(
            timestamp_sec=t_sec,
            speaker_box=subj_box,
            face_box=face_box,
            eye_center_norm=eye_norm,
            face_count=face_count,
            brightness_luma=lc["brightness_luma"],
            contrast_score=lc["contrast_score"],
            lighting_condition=lc["lighting_condition"],
            color_warmth=lc["color_warmth"],
            dominant_hex=lc["dominant_hex"],
            accent_hex=lc["accent_hex"],
            saturation=lc["saturation"],
            motion_energy=motion,
            best_safe_zone=best_zone,
        )

    with jsonl_path.open("w", encoding="utf-8") as jf:
        for t_sec, fr_bgr in decoded_frames:
            smp = _process_one_frame(fr_bgr, t_sec)
            samples.append(smp)
            jf.write(json.dumps(smp.model_dump(mode="json")) + "\n")

    if not samples:
        samples.append(FrameIntelSample(timestamp_sec=0.0))

    # Partition clip into clean 4–10s scenes using motion spikes + lighting changes + natural intervals
    scene_bounds: list[tuple[float, float]] = []
    sc_start = 0.0
    for idx_s, smp in enumerate(samples[1:], start=1):
        prev_s = samples[idx_s - 1]
        elapsed = smp.timestamp_sec - sc_start
        big_cut = abs(smp.brightness_luma - prev_s.brightness_luma) > 0.22 or (
            smp.motion_energy > 0.58 and elapsed >= 2.2
        )
        if big_cut or elapsed >= 8.0:
            scene_bounds.append((round(sc_start, 3), round(smp.timestamp_sec, 3)))
            sc_start = smp.timestamp_sec
    if duration - sc_start >= 0.25 or not scene_bounds:
        scene_bounds.append((round(sc_start, 3), round(duration, 3)))

    kf_dir = folder / "keyframes"
    kf_dir.mkdir(parents=True, exist_ok=True)
    scenes: list[ClipSceneSegment] = []

    for s_idx, (st_s, en_s) in enumerate(scene_bounds):
        in_sc = [x for x in samples if st_s - 0.05 <= x.timestamp_sec <= en_s + 0.05] or [samples[0]]
        avg_faces = float(np.mean([x.face_count for x in in_sc]))
        has_face_ratio = sum(1 for x in in_sc if x.face_box is not None) / float(len(in_sc))
        if avg_faces >= 1.6:
            shot_type = "group_or_two_shot"
        elif has_face_ratio >= 0.35:
            shot_type = "talking_head"
        else:
            shot_type = "cutaway_or_broll"

        eyes = [x.eye_center_norm for x in in_sc if x.eye_center_norm]
        eye_focus = (
            [round(float(np.mean([e[0] for e in eyes])), 3), round(float(np.mean([e[1] for e in eyes])), 3)]
            if eyes
            else [0.5, 0.35]
        )
        spk_boxes = [x.speaker_box for x in in_sc if x.speaker_box]
        spk_loc = _speaker_horiz_zone(spk_boxes[len(spk_boxes) // 2] if spk_boxes else None)
        light_mode = max(
            {x.lighting_condition for x in in_sc}, key=lambda k: sum(1 for x in in_sc if x.lighting_condition == k)
        )
        warmth_mode = max({x.color_warmth for x in in_sc}, key=lambda k: sum(1 for x in in_sc if x.color_warmth == k))
        pal_hex = list(dict.fromkeys([in_sc[0].dominant_hex, in_sc[len(in_sc) // 2].accent_hex]))

        spoken_txt = ""
        en_meaning = ""
        if clip_transcript:
            w_in = [
                w.text for w in clip_transcript.words if st_s - 0.1 <= 0.5 * (w.start_sec + w.end_sec) <= en_s + 0.1
            ]
            spoken_txt = " ".join(w_in).strip()
            if clip_transcript.translated_segments:
                en_in = [
                    sp.english_text
                    for sp in clip_transcript.translated_segments
                    if sp.end_sec >= st_s + 0.1 and sp.start_sec <= en_s - 0.1 and sp.english_text
                ]
                en_meaning = " ".join(en_in).strip()
            if not en_meaning:
                en_meaning = spoken_txt

        # Write scene keyframe directly from already-decoded frames (zero 2nd pass over 8K video!)
        mid_t = 0.5 * (st_s + en_s)
        kf_file = kf_dir / f"scene_{s_idx + 1:02d}.jpg"
        if decoded_frames:
            _, best_fr = min(decoded_frames, key=lambda pair: abs(pair[0] - mid_t))
            cv2.imwrite(str(kf_file), best_fr, [int(cv2.IMWRITE_JPEG_QUALITY), 80])

        scenes.append(
            ClipSceneSegment(
                scene_id=f"sc_{s_idx + 1:02d}",
                start_sec=st_s,
                end_sec=en_s,
                shot_type=shot_type,
                speaker_location=spk_loc,
                eye_focus_norm=eye_focus,
                lighting_summary=f"{light_mode} ({warmth_mode})",
                color_palette_hex=pal_hex,
                subjects_in_frame=["Primary speaker"] if has_face_ratio >= 0.35 else ["Scene subject / environment"],
                emotions="confident, conversational" if spoken_txt else "attentive / ambient",
                visual_summary=(
                    f"{shot_type.replace('_', ' ')} at {spk_loc} under {light_mode} {warmth_mode} lighting."
                ),
                spoken_text=spoken_txt,
                english_meaning=en_meaning,
                keyframe_path=str(kf_file) if kf_file.is_file() else None,
            )
        )

    sheet_path = _build_clip_contact_sheet(scenes, kf_dir / "contact_sheet.jpg", clip_label=asset_id[-6:])

    all_eyes = [s.eye_center_norm for s in samples if s.eye_center_norm]
    avg_eye = (
        [round(float(np.mean([e[0] for e in all_eyes])), 3), round(float(np.mean([e[1] for e in all_eyes])), 3)]
        if all_eyes
        else [0.5, 0.34]
    )
    overall_light = max(
        {s.lighting_condition for s in samples},
        key=lambda k: sum(1 for s in samples if s.lighting_condition == k),
    )
    top_colors = list(dict.fromkeys([s.dominant_hex for s in samples[:4]] + [s.accent_hex for s in samples[:4]]))[:4]
    prim_loc = max(
        {sc.speaker_location for sc in scenes},
        key=lambda k: sum(1 for sc in scenes if sc.speaker_location == k),
    )

    # Preserve any previously learned facts if refreshing
    prior_facts: list[LearnedClipFact] = []
    if json_path.is_file():
        try:
            old_doc = ClipIntelligenceDocument.model_validate_json(json_path.read_text(encoding="utf-8"))
            prior_facts = old_doc.learned_facts
        except Exception:  # noqa: BLE001
            prior_facts = []

    overall_summary = (
        f"{len(scenes)} scene(s) across {duration:.1f}s; primary framing={scenes[0].speaker_location}, "
        f"lighting={scenes[0].lighting_summary}."
    )
    doc = ClipIntelligenceDocument(
        project_id=project_id,
        asset_id=asset_id,
        filename=filename,
        duration_sec=round(duration, 3),
        sample_fps=sample_fps,
        total_frames_sampled=len(samples),
        overall_lighting=overall_light,
        overall_colors_hex=top_colors,
        primary_speaker_location=prim_loc,
        average_eye_norm=avg_eye,
        overall_visual_summary=overall_summary,
        scenes=scenes,
        learned_facts=prior_facts,
        report_txt_path=str(txt_path),
        telemetry_jsonl_path=str(jsonl_path),
    )

    settings = get_settings()
    ai = provider or get_ai_provider()
    if run_ai_vision and ai.__class__.__name__ != "MockAIProvider" and settings.ai_provider.lower() != "mock":
        img_for_ai = sheet_path or (
            Path(scenes[0].keyframe_path)
            if scenes and scenes[0].keyframe_path and Path(scenes[0].keyframe_path).is_file()
            else None
        )
        if img_for_ai is not None:
            handle = None
            try:
                with api_cost_context(project_id, "clip_intelligence"):
                    handle = ai.upload_media(img_for_ai, mime_type="image/jpeg")
                    sys_p = (
                        "You are a precision video editor's Continuity & Scene Intelligence Analyst. "
                        "Inspect the labeled scene contact sheet and dialogue and return concrete "
                        "`subjects_in_frame` (people, clothing, banners/objects), `emotions`, `shot_type` "
                        "(`talking_head`, `reaction_shot`, `two_shot`, `product_closeup`), and `visual_summary`."
                    )
                    usr_p = json.dumps(
                        {
                            "filename": filename,
                            "scenes": [
                                {
                                    "scene_id": sc.scene_id,
                                    "start_sec": sc.start_sec,
                                    "end_sec": sc.end_sec,
                                    "spoken_text": sc.spoken_text[:180],
                                    "english_meaning": sc.english_meaning[:180],
                                }
                                for sc in scenes[:6]
                            ],
                        },
                        ensure_ascii=False,
                    )
                    vis_res = _call_vision_with_fallback(
                        ai,
                        system_prompt=sys_p,
                        user_prompt=f"Analyze clip scenes:\n```json\n{usr_p}\n```",
                        response_model=_AIClipVisionResponse,
                        media=[handle],
                        max_retries=2,
                    )
                    return _apply_vision_item_to_doc(
                        doc,
                        vis_res.overall_visual_summary,
                        vis_res.scenes,
                        intel_root=intel_root,
                    )
            except Exception:  # noqa: BLE001
                pass
            finally:
                if handle is not None:
                    ai.cleanup_media(handle)

    json_path.write_text(json.dumps(doc.model_dump(mode="json"), ensure_ascii=False, indent=2), encoding="utf-8")
    write_clip_report_txt(doc, txt_path)
    return doc


def ensure_project_clip_intelligence(
    *,
    project_id: str,
    assets: list[Any],
    transcript: TranscriptDocument | None = None,
    storage: StorageManager | None = None,
    force_refresh: bool = False,
    on_progress: ProgressFn | None = None,
    provider: AIProvider | None = None,
) -> ProjectClipIntelligenceSummary:
    """Ensure every video clip in `project_id` has persistent `.txt` + `.json` + `.jsonl` intelligence."""
    store = storage or StorageManager()
    intel_root = store.clip_intel_dir(project_id)
    tr_by_id = {c.asset_id: c for c in transcript.clips} if transcript else {}

    docs: list[ClipIntelligenceDocument] = []
    needs_vision_indices: list[int] = []
    video_assets = [
        a for a in assets if getattr(a, "role", "raw_video") in ("raw_video", "user_b_roll", "cutaway_library")
    ]
    total = max(1, len(video_assets))

    # Pass 1: Fast local FFmpeg keyframe telemetry (cached clips return in <1ms; 8K clips take ~1s)
    for idx, asset in enumerate(video_assets):
        v_path = Path(getattr(asset, "proxy_path", None) or getattr(asset, "synced_path", None) or asset.original_path)
        if not v_path.is_file():
            v_path = Path(asset.original_path)
        if not v_path.is_file():
            continue

        folder = clip_folder_for_asset(intel_root, asset.id, asset.filename)
        was_cached = (folder / "clip_intel.json").is_file() and not force_refresh
        if on_progress:
            on_progress(
                round(0.65 * (idx / float(total)), 3),
                f"Scanning clip frames ({idx + 1}/{total}): {asset.filename}...",
            )
        try:
            doc = analyze_single_clip_intelligence(
                project_id=project_id,
                asset_id=asset.id,
                filename=asset.filename,
                video_path=v_path,
                clip_transcript=tr_by_id.get(asset.id),
                intel_root=intel_root,
                force_refresh=force_refresh,
                provider=provider,
                run_ai_vision=False,
            )
            if not was_cached:
                needs_vision_indices.append(len(docs))
            docs.append(doc)
        except Exception:  # noqa: BLE001
            # Never abort a multi-clip Stage 2 job if a single external file has a damaged video stream
            dur_fb = max(0.5, float(getattr(asset, "duration_sec", 0.0) or 1.0))
            tr_c = tr_by_id.get(asset.id)
            sp_txt = " ".join(w.text for w in tr_c.words).strip() if tr_c else ""
            en_txt = tr_c.english_translation.strip() if tr_c and tr_c.english_translation else sp_txt
            fb_doc = ClipIntelligenceDocument(
                project_id=project_id,
                asset_id=asset.id,
                filename=asset.filename,
                duration_sec=round(dur_fb, 3),
                overall_visual_summary=f"Audio/transcript indexed clip ({dur_fb:.1f}s).",
                scenes=[
                    ClipSceneSegment(
                        scene_id="sc_01",
                        start_sec=0.0,
                        end_sec=round(dur_fb, 3),
                        spoken_text=sp_txt,
                        english_meaning=en_txt,
                    )
                ],
                report_txt_path=str(folder / "clip_report.txt"),
                telemetry_jsonl_path=str(folder / "frame_telemetry.jsonl"),
            )
            (folder / "clip_intel.json").write_text(
                json.dumps(fb_doc.model_dump(mode="json"), ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            write_clip_report_txt(fb_doc, folder / "clip_report.txt")
            docs.append(fb_doc)

    # Pass 2: Batched Gemini 3.8 Flash inline contact-sheet vision (up to 6 clips per single API call!)
    settings = get_settings()
    ai = provider or get_ai_provider()
    if needs_vision_indices and ai.__class__.__name__ != "MockAIProvider" and settings.ai_provider.lower() != "mock":
        batch_size = 6
        batches = [needs_vision_indices[i : i + batch_size] for i in range(0, len(needs_vision_indices), batch_size)]
        total_b = max(1, len(batches))
        sys_p = (
            "You are a precision video editor's Continuity & Scene Intelligence Analyst. "
            "Each attached contact sheet image corresponds in order to one clip in the JSON list "
            "(each tile shows `<asset_suffix> <scene_id> <start>-<end>s`). "
            "Return concrete `subjects_in_frame` (people, clothing, banners/stage props), `emotions`, "
            "`shot_type` (`talking_head`, `reaction_shot`, `two_shot`, `product_closeup`), and `visual_summary` "
            "for every clip `asset_id`."
        )
        for b_idx, idx_group in enumerate(batches):
            if on_progress:
                on_progress(
                    round(0.65 + 0.34 * (b_idx / float(total_b)), 3),
                    f"Analyzing visual scenes with {settings.gemini_model_clip_intel} (batch {b_idx + 1}/{total_b})...",
                )
            handles: list[UploadedMediaHandle] = []
            payload_clips: list[dict[str, Any]] = []
            active_doc_pos: dict[str, int] = {}
            try:
                with api_cost_context(project_id, "clip_intelligence"):
                    for pos in idx_group:
                        d_cur = docs[pos]
                        c_folder = clip_folder_for_asset(intel_root, d_cur.asset_id, d_cur.filename)
                        sheet = c_folder / "keyframes" / "contact_sheet.jpg"
                        if not sheet.is_file():
                            sheet = _build_clip_contact_sheet(
                                d_cur.scenes, sheet, clip_label=d_cur.asset_id[-6:]
                            ) or Path("")
                        if not sheet.is_file():
                            continue
                        handles.append(ai.upload_media(sheet, mime_type="image/jpeg"))
                        active_doc_pos[d_cur.asset_id] = pos
                        payload_clips.append(
                            {
                                "image_order": len(handles),
                                "asset_id": d_cur.asset_id,
                                "asset_suffix_in_tile": d_cur.asset_id[-6:],
                                "filename": d_cur.filename,
                                "scenes": [
                                    {
                                        "scene_id": sc.scene_id,
                                        "start_sec": sc.start_sec,
                                        "end_sec": sc.end_sec,
                                        "spoken_text": sc.spoken_text[:150],
                                        "english_meaning": sc.english_meaning[:150],
                                    }
                                    for sc in d_cur.scenes[:6]
                                ],
                            }
                        )
                    if handles and payload_clips:
                        usr_p = json.dumps({"clips": payload_clips}, ensure_ascii=False)
                        b_res = _call_vision_with_fallback(
                            ai,
                            system_prompt=sys_p,
                            user_prompt=f"Analyze these {len(handles)} clip contact sheets:\n```json\n{usr_p}\n```",
                            response_model=_AIBatchedVisionResponse,
                            media=handles,
                            max_retries=2,
                        )
                        for c_item in b_res.clips:
                            if c_item.asset_id in active_doc_pos:
                                target_pos = active_doc_pos[c_item.asset_id]
                                docs[target_pos] = _apply_vision_item_to_doc(
                                    docs[target_pos],
                                    c_item.overall_visual_summary,
                                    c_item.scenes,
                                    intel_root=intel_root,
                                )
            except Exception:  # noqa: BLE001
                pass
            finally:
                for h_item in handles:
                    ai.cleanup_media(h_item)

    if on_progress:
        on_progress(1.0, f"Indexed visual intelligence for {len(docs)} clip(s).")
    master_txt = write_project_master_intel_txt(project_id, docs, intel_root)
    return ProjectClipIntelligenceSummary(
        project_id=project_id,
        intel_folder=str(intel_root),
        master_index_txt_path=str(master_txt),
        clips=docs,
    )


def load_compact_clip_intel_for_prompt(
    *,
    project_id: str,
    assets: list[Any] | None = None,
    transcript: TranscriptDocument | None = None,
    storage: StorageManager | None = None,
    provider: AIProvider | None = None,
) -> list[dict[str, Any]]:
    """Return compact per-clip visual intelligence (auto-indexing once if needed) for Stage 2 AI planners."""
    store = storage or StorageManager()
    intel_root = store.clip_intel_dir(project_id)
    index_json = intel_root / "project_intel_index.json"

    docs: list[ClipIntelligenceDocument] = []
    if index_json.is_file():
        try:
            raw = json.loads(index_json.read_text(encoding="utf-8"))
            docs = [ClipIntelligenceDocument.model_validate(item) for item in raw]
        except Exception:  # noqa: BLE001
            docs = []

    if not docs and assets:
        summary = ensure_project_clip_intelligence(
            project_id=project_id,
            assets=assets,
            transcript=transcript,
            storage=store,
            provider=provider,
        )
        docs = summary.clips

    compact: list[dict[str, Any]] = []
    for d in docs:
        compact.append(
            {
                "asset_id": d.asset_id,
                "filename": d.filename,
                "speaker_location": d.primary_speaker_location,
                "lighting": d.overall_lighting,
                "visual_summary": d.overall_visual_summary,
                "scenes": [
                    {
                        "start_sec": sc.start_sec,
                        "end_sec": sc.end_sec,
                        "shot_type": sc.shot_type,
                        "subjects": sc.subjects_in_frame[:3],
                        "emotions": sc.emotions,
                    }
                    for sc in d.scenes[:12]
                ],
                "learned_facts": [
                    {
                        "start_sec": lf.start_sec,
                        "end_sec": lf.end_sec,
                        "finding": lf.finding,
                        "usable_as_cutaway": lf.usable_as_cutaway,
                    }
                    for lf in d.learned_facts[:8]
                ],
            }
        )
    return compact


def query_and_enrich_clip_intelligence(
    *,
    project_id: str,
    query: str,
    assets: list[Any],
    transcript: TranscriptDocument | None = None,
    storage: StorageManager | None = None,
    provider: AIProvider | None = None,
) -> dict[str, Any]:
    """Search clip transcripts + visual index for `query`, run targeted frame vision if needed, & persist new facts!"""
    from app.core.caption_curator import transliterate_word_to_phonetic_latin

    store = storage or StorageManager()
    summary = ensure_project_clip_intelligence(
        project_id=project_id,
        assets=assets,
        transcript=transcript,
        storage=store,
        provider=provider,
    )
    intel_root = Path(summary.intel_folder)
    q_tokens = {
        t
        for t in re.findall(r"[a-z0-9]+", query.lower())
        if len(t) >= 3
        and t
        not in {
            "the",
            "and",
            "for",
            "with",
            "that",
            "this",
            "from",
            "when",
            "where",
            "clip",
            "video",
            "add",
            "include",
            "please",
            "point",
            "speaker",
            "talks",
            "about",
        }
    }

    matches: list[dict[str, Any]] = []
    tr_by_id = {c.asset_id: c for c in transcript.clips} if transcript else {}
    asset_map = {a.id: a for a in assets}

    # 1. Search speech + phonetic Thanglish/Hinglish + existing scene/fact summaries
    for doc in summary.clips:
        clip_tr = tr_by_id.get(doc.asset_id)
        if clip_tr:
            for sc in doc.scenes:
                phonetic_words = " ".join(
                    transliterate_word_to_phonetic_latin(w.text).lower()
                    for w in clip_tr.words
                    if sc.start_sec - 0.1 <= 0.5 * (w.start_sec + w.end_sec) <= sc.end_sec + 0.1
                )
                subj_str = " ".join(sc.subjects_in_frame)
                blob = f"{sc.spoken_text} {sc.english_meaning} {phonetic_words} {sc.visual_summary} {subj_str}".lower()
                overlap = [tok for tok in q_tokens if tok in blob]
                if overlap:
                    matches.append(
                        {
                            "asset_id": doc.asset_id,
                            "filename": doc.filename,
                            "start_sec": sc.start_sec,
                            "end_sec": sc.end_sec,
                            "matched_terms": overlap,
                            "shot_type": sc.shot_type,
                            "summary": sc.english_meaning or sc.spoken_text or sc.visual_summary,
                        }
                    )

        for lf in doc.learned_facts:
            blob_f = f"{lf.finding} {' '.join(lf.subjects_mentioned)} {lf.source_query}".lower()
            overlap_f = [tok for tok in q_tokens if tok in blob_f]
            if overlap_f:
                matches.append(
                    {
                        "asset_id": doc.asset_id,
                        "filename": doc.filename,
                        "start_sec": lf.start_sec,
                        "end_sec": lf.end_sec,
                        "matched_terms": overlap_f,
                        "shot_type": "learned_fact",
                        "summary": lf.finding,
                    }
                )

    # 2. Targeted visual deep-inspection across cutaway/reaction scenes or around matched timestamps,
    #    then permanently save newly discovered facts into `clip_intel.json` & `clip_report.txt`!
    settings = get_settings()
    ai = provider or get_ai_provider()
    newly_learned: list[dict[str, Any]] = []

    candidate_scenes: list[tuple[ClipIntelligenceDocument, ClipSceneSegment]] = []
    for doc in summary.clips:
        for sc in doc.scenes:
            if sc.shot_type != "talking_head" or any(m["asset_id"] == doc.asset_id for m in matches):
                candidate_scenes.append((doc, sc))
    if not candidate_scenes:
        for doc in summary.clips[:3]:
            for sc in doc.scenes[:2]:
                candidate_scenes.append((doc, sc))

    updated_docs_map = {d.asset_id: d for d in summary.clips}

    if ai.__class__.__name__ != "MockAIProvider" and settings.ai_provider.lower() != "mock":
        for doc, sc in candidate_scenes[:4]:
            if not sc.keyframe_path or not Path(sc.keyframe_path).is_file():
                continue
            # Skip if already queried with the exact same prompt on this scene
            if any(
                abs(lf.start_sec - sc.start_sec) < 0.5 and lf.source_query.strip().lower() == query.strip().lower()
                for lf in updated_docs_map[doc.asset_id].learned_facts
            ):
                continue
            handle = None
            try:
                with api_cost_context(project_id, "clip_intelligence_query"):
                    handle = ai.upload_media(Path(sc.keyframe_path), mime_type="image/jpeg")
                    res = _call_vision_with_fallback(
                        ai,
                        system_prompt=(
                            "You are inspecting a raw video scene frame and its dialogue to answer a video editor's "
                            "specific lookup request. Report concrete visual & dialogue facts accurately."
                        ),
                        user_prompt=(
                            f"Editor query: {query}\n"
                            f"Clip: {doc.filename} [{sc.start_sec:.2f}s - {sc.end_sec:.2f}s]\n"
                            f"Spoken: {sc.spoken_text}\nEnglish: {sc.english_meaning}\n"
                            "Does this scene visually or contextually relate to the editor's query (e.g., showing the "
                            "person/reaction/subject asked for, or providing usable cutaway coverage)?"
                        ),
                        response_model=_AIDeepQueryFinding,
                        media=[handle],
                        max_retries=1,
                    )
                if res.matched and res.finding:
                    fact = LearnedClipFact(
                        fact_id=f"fact_{uuid.uuid4().hex[:8]}",
                        start_sec=sc.start_sec,
                        end_sec=sc.end_sec,
                        source_query=query[:140],
                        finding=res.finding,
                        subjects_mentioned=res.subjects_mentioned,
                        emotions_or_actions=res.emotions_or_actions,
                        usable_as_cutaway=res.usable_as_cutaway,
                        created_at=datetime.now(UTC).isoformat(),
                    )
                    cur_d = updated_docs_map[doc.asset_id]
                    cur_d = cur_d.model_copy(update={"learned_facts": [*cur_d.learned_facts, fact]})
                    updated_docs_map[doc.asset_id] = cur_d
                    folder = clip_folder_for_asset(intel_root, cur_d.asset_id, cur_d.filename)
                    (folder / "clip_intel.json").write_text(
                        json.dumps(cur_d.model_dump(mode="json"), ensure_ascii=False, indent=2),
                        encoding="utf-8",
                    )
                    write_clip_report_txt(cur_d, folder / "clip_report.txt")
                    newly_learned.append(fact.model_dump(mode="json"))
                    matches.append(
                        {
                            "asset_id": cur_d.asset_id,
                            "filename": cur_d.filename,
                            "start_sec": sc.start_sec,
                            "end_sec": sc.end_sec,
                            "matched_terms": list(q_tokens)[:4],
                            "shot_type": "ai_verified_visual",
                            "summary": res.finding,
                        }
                    )
            except Exception:  # noqa: BLE001
                pass
            finally:
                if handle is not None:
                    ai.cleanup_media(handle)
    elif candidate_scenes and q_tokens:
        # In deterministic/offline mode, record a structured lookup note on the top matching or cutaway scene
        target_doc, target_sc = candidate_scenes[0]
        already = any(
            lf.source_query.strip().lower() == query.strip().lower()
            for lf in updated_docs_map[target_doc.asset_id].learned_facts
        )
        if not already and asset_map.get(target_doc.asset_id) is not None:
            fact = LearnedClipFact(
                fact_id=f"fact_{uuid.uuid4().hex[:8]}",
                start_sec=target_sc.start_sec,
                end_sec=target_sc.end_sec,
                source_query=query[:140],
                finding=(
                    f"Indexed coverage in {target_doc.filename} ({target_sc.shot_type}, "
                    f"lighting={target_sc.lighting_summary}) for query: {query[:80]}"
                ),
                subjects_mentioned=list(q_tokens)[:4],
                emotions_or_actions=target_sc.emotions,
                usable_as_cutaway=target_sc.shot_type != "talking_head",
                created_at=datetime.now(UTC).isoformat(),
            )
            cur_d = updated_docs_map[target_doc.asset_id]
            cur_d = cur_d.model_copy(update={"learned_facts": [*cur_d.learned_facts, fact]})
            updated_docs_map[target_doc.asset_id] = cur_d
            folder = clip_folder_for_asset(intel_root, cur_d.asset_id, cur_d.filename)
            (folder / "clip_intel.json").write_text(
                json.dumps(cur_d.model_dump(mode="json"), ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            write_clip_report_txt(cur_d, folder / "clip_report.txt")
            newly_learned.append(fact.model_dump(mode="json"))

    if newly_learned:
        write_project_master_intel_txt(project_id, list(updated_docs_map.values()), intel_root)

    return {
        "query": query,
        "matches": matches,
        "newly_learned_facts": newly_learned,
        "master_index_txt_path": str(intel_root / "project_intel_index.txt"),
    }
