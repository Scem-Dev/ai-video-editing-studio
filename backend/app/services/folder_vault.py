"""Self-contained per-folder Intelligence Vault (`<Folder>/_ai_studio_intel/`), Stage-1 Pre-Triage,
Shared B-Roll auto-grow, and 3-Mode B-Roll / Comedy Meme semantic matching."""

from __future__ import annotations

import hashlib
import json
import re
import shutil
import subprocess
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

from app.ai import AIProvider, UploadedMediaHandle, get_ai_provider
from app.config import get_settings
from app.core.cost_tracker import api_cost_context
from app.core.ffmpeg_utils import probe_media
from app.core.storage import sanitize_filename
from app.services.clip_intelligence import (
    _call_vision_with_fallback,
    _extract_sampled_frames_fast,
    analyze_single_clip_intelligence,
    clip_folder_for_asset,
)

FolderCategory = Literal["working", "broll", "comedy_memes"]
TriageBucket = Literal["dialogue_clip", "pure_broll_silent", "comedy_meme"]
AudioProfile = Literal["comedy_dialogue", "sfx_or_ambient", "crowd_applause", "music", "unusable_chatter", "silent"]
InsertMode = Literal["cutaway_insert_pause_aroll", "overlay_ducked_sfx", "overlay_muted"]
ProgressFn = Callable[[float, str], None]

VIDEO_EXTS = {".mp4", ".mov", ".mkv", ".webm", ".m4v", ".avi"}
IGNORED_SUBDIRS = {
    "_ai_studio_intel",
    "_ai_studio_data",
    "_studio_transcripts",
    "__pycache__",
    "AI_Generated_Images",
    "AI_Generated_Videos",
    "_ai_brand_references",
}


class VaultSceneSegment(BaseModel):
    start_sec: float = 0.0
    end_sec: float = 3.0
    visual_summary: str = ""
    subjects: list[str] = Field(default_factory=list)
    lighting: str = "balanced"
    motion_level: str = "medium"
    keyframe_path: str | None = None


class VaultClipEntry(BaseModel):
    clip_id: str
    fingerprint: str
    filename: str
    file_path: str
    folder_category: FolderCategory
    duration_sec: float = 0.0
    width: int = 0
    height: int = 0
    orientation: str = "portrait"
    has_audio: bool = False
    mean_volume_db: float = -60.0
    speech_ratio: float = 0.0
    triage_bucket: TriageBucket = "dialogue_clip"
    audio_profile: AudioProfile = "silent"
    recommended_insert_mode: InsertMode = "overlay_muted"
    default_volume_db: float = -16.0
    usable_as_broll: bool = False
    domain_category: str = "lifestyle_general"
    framing_quality_score: int = 7
    is_unusable_broll: bool = False
    unusable_reason: str = ""
    visual_summary: str = ""
    subjects: list[str] = Field(default_factory=list)
    emotions: str = ""
    actions: list[str] = Field(default_factory=list)
    objects_and_decor: list[str] = Field(default_factory=list)
    audio_events: list[str] = Field(default_factory=list)
    action_energy: Literal["calm", "medium", "high_action"] = "medium"
    story_beats: list[str] = Field(default_factory=list)
    safe_for_story_pause: bool = False
    tags: list[str] = Field(default_factory=list)
    dialogue_text: str = ""
    english_meaning: str = ""
    punchline_triggers: list[str] = Field(default_factory=list)
    best_start_sec: float = 0.0
    best_end_sec: float = 3.0
    thumbnail_path: str | None = None
    contact_sheet_path: str | None = None
    scenes: list[VaultSceneSegment] = Field(default_factory=list)
    detected_face_ids: list[str] = Field(default_factory=list)
    detected_people: list[str] = Field(default_factory=list)
    source_parent_file: str | None = None
    ai_analyzed: bool = True
    analyzed_at: str = Field(default_factory=lambda: datetime.now(UTC).isoformat())


class FolderVaultIndex(BaseModel):
    schema_version: str = "1.0"
    folder_path: str
    folder_category: FolderCategory
    intel_dir: str
    updated_at: str = Field(default_factory=lambda: datetime.now(UTC).isoformat())
    total_clips: int = 0
    newly_analyzed_count: int = 0
    cached_skipped_count: int = 0
    dialogue_count: int = 0
    pure_broll_count: int = 0
    comedy_meme_count: int = 0
    clips: list[VaultClipEntry] = Field(default_factory=list)


class _AIVaultClipTagItem(BaseModel):
    clip_id: str
    visual_summary: str = ""
    subjects: list[str] = Field(default_factory=list)
    emotions: str = "neutral"
    actions: list[str] = Field(default_factory=list)
    objects_and_decor: list[str] = Field(default_factory=list)
    audio_events: list[str] = Field(default_factory=list)
    action_energy: Literal["calm", "medium", "high_action"] = "medium"
    story_beats: list[str] = Field(default_factory=list)
    safe_for_story_pause: bool = False
    tags: list[str] = Field(default_factory=list)
    domain_category: str = "lifestyle_general"
    framing_quality_score: int = 7
    is_unusable_broll: bool = False
    unusable_reason: str = ""
    usable_as_broll: bool = True
    audio_profile: AudioProfile = "sfx_or_ambient"
    recommended_insert_mode: InsertMode = "overlay_muted"
    punchline_triggers: list[str] = Field(default_factory=list)


class _AIVaultBatchResponse(BaseModel):
    clips: list[_AIVaultClipTagItem] = Field(default_factory=list)


class _AIBrollCutProposal(BaseModel):
    start_sec: float = Field(ge=0.0)
    end_sec: float = Field(gt=0.0)
    slug_title: str = "visual_broll"
    visual_summary: str = ""
    subjects: list[str] = Field(default_factory=list)
    tags: list[str] = Field(default_factory=list)
    quality_score: int = Field(default=7, ge=1, le=10)
    audio_profile: AudioProfile = "sfx_or_ambient"
    recommended_insert_mode: InsertMode = "overlay_muted"


class _AIBrollCutResponse(BaseModel):
    cuts: list[_AIBrollCutProposal] = Field(default_factory=list)


def folder_intel_dir(folder_path: Path) -> Path:
    """Return `<Folder>/_ai_studio_intel/` inside the given folder (self-contained & off C: drive)."""
    intel = folder_path.resolve() / "_ai_studio_intel"
    intel.mkdir(parents=True, exist_ok=True)
    return intel


def _file_fingerprint(path: Path) -> str:
    st = path.stat()
    raw = f"{path.name}|{st.st_size}|{int(st.st_mtime)}"
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()[:16]


def _classify_orientation(width: int, height: int) -> str:
    if width > height * 1.05:
        return "landscape"
    if height > width * 1.05:
        return "portrait"
    return "square"


def triage_clip_audio_local(
    video_path: Path,
    *,
    duration_sec: float,
    has_audio: bool,
    folder_category: FolderCategory,
) -> dict[str, Any]:
    """$0 local FFmpeg `-vn` audio-energy & silence triage (separates dialogue vs silent B-roll vs comedy memes)."""
    if not has_audio or duration_sec <= 0.1:
        bucket: TriageBucket = "comedy_meme" if folder_category == "comedy_memes" else "pure_broll_silent"
        return {
            "mean_volume_db": -91.0,
            "speech_ratio": 0.0,
            "triage_bucket": bucket,
            "audio_profile": "silent",
            "recommended_insert_mode": "overlay_muted",
            "default_volume_db": -60.0,
        }

    # Fast audio-only scan (capped at first 45s so even a 10-minute 8K clip triages in ~0.3s!)
    scan_dur = min(45.0, max(1.0, duration_sec))
    cmd = [
        "ffmpeg",
        "-nostdin",
        "-hide_banner",
        "-vn",
        "-t",
        f"{scan_dur:.2f}",
        "-i",
        str(video_path),
        "-af",
        "volumedetect,silencedetect=noise=-34dB:d=0.45",
        "-f",
        "null",
        "-",
    ]
    stderr = ""
    try:
        proc = subprocess.run(cmd, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=30, check=False)
        stderr = proc.stderr or ""
    except Exception:  # noqa: BLE001
        stderr = ""

    mean_m = re.search(r"mean_volume:\s*(-?[0-9.]+)\s*dB", stderr)
    mean_db = float(mean_m.group(1)) if mean_m else -40.0

    silent_total = 0.0
    for m_dur in re.finditer(r"silence_duration:\s*([0-9.]+)", stderr):
        try:
            silent_total += float(m_dur.group(1))
        except ValueError:
            pass
    speech_ratio = round(max(0.0, min(1.0, 1.0 - (silent_total / max(scan_dur, 0.1)))), 3)

    if folder_category == "comedy_memes":
        if mean_db <= -55.0 or speech_ratio < 0.05:
            return {
                "mean_volume_db": mean_db,
                "speech_ratio": speech_ratio,
                "triage_bucket": "comedy_meme",
                "audio_profile": "silent",
                "recommended_insert_mode": "overlay_muted",
                "default_volume_db": -60.0,
            }
        # Comedy memes with dialogue/SFX default to pausing A-roll so the punchline plays at full volume!
        return {
            "mean_volume_db": mean_db,
            "speech_ratio": speech_ratio,
            "triage_bucket": "comedy_meme",
            "audio_profile": "comedy_dialogue",
            "recommended_insert_mode": "cutaway_insert_pause_aroll",
            "default_volume_db": 0.0,
        }

    is_silent_or_ambient = mean_db < -42.0 or speech_ratio < 0.16
    if folder_category == "broll":
        if mean_db < -50.0:
            return {
                "mean_volume_db": mean_db,
                "speech_ratio": speech_ratio,
                "triage_bucket": "pure_broll_silent",
                "audio_profile": "silent",
                "recommended_insert_mode": "overlay_muted",
                "default_volume_db": -60.0,
            }
        if speech_ratio < 0.45:
            return {
                "mean_volume_db": mean_db,
                "speech_ratio": speech_ratio,
                "triage_bucket": "pure_broll_silent",
                "audio_profile": "sfx_or_ambient",
                "recommended_insert_mode": "overlay_ducked_sfx",
                "default_volume_db": -16.0,
            }
        return {
            "mean_volume_db": mean_db,
            "speech_ratio": speech_ratio,
            "triage_bucket": "pure_broll_silent",
            "audio_profile": "unusable_chatter",
            "recommended_insert_mode": "overlay_muted",
            "default_volume_db": -60.0,
        }

    # Working folder triage: auto-separate Dialogue Clips vs Pure B-Roll / Silent Clips!
    if is_silent_or_ambient:
        return {
            "mean_volume_db": mean_db,
            "speech_ratio": speech_ratio,
            "triage_bucket": "pure_broll_silent",
            "audio_profile": "silent" if mean_db < -50.0 else "sfx_or_ambient",
            "recommended_insert_mode": "overlay_muted" if mean_db < -50.0 else "overlay_ducked_sfx",
            "default_volume_db": -60.0 if mean_db < -50.0 else -16.0,
        }
    return {
        "mean_volume_db": mean_db,
        "speech_ratio": speech_ratio,
        "triage_bucket": "dialogue_clip",
        "audio_profile": "unusable_chatter",
        "recommended_insert_mode": "overlay_muted",
        "default_volume_db": -16.0,
    }


def _write_folder_index(index: FolderVaultIndex, intel_dir: Path) -> None:
    (intel_dir / "folder_index.json").write_text(
        json.dumps(index.model_dump(mode="json"), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    lines = [
        f"=== FOLDER INTELLIGENCE VAULT ({index.folder_category.upper()}) ===",
        f"Folder: {index.folder_path}",
        f"Clips: {index.total_clips} (Dialogue={index.dialogue_count}, "
        f"Pure B-Roll={index.pure_broll_count}, Comedy Memes={index.comedy_meme_count})",
        f"Updated: {index.updated_at}",
        "",
    ]
    for c in index.clips:
        lines.append(
            f"* {c.filename} [{c.duration_sec:.1f}s | {c.triage_bucket} | "
            f"audio={c.audio_profile} | mode={c.recommended_insert_mode}]"
        )
        if c.visual_summary:
            lines.append(f"  Visual: {c.visual_summary}")
        if c.tags:
            lines.append(f"  Tags: {', '.join(c.tags)}")
        if c.dialogue_text or c.english_meaning:
            lines.append(f"  Dialogue: {c.dialogue_text} | Meaning: {c.english_meaning}")
        if c.punchline_triggers:
            lines.append(f"  Meme Triggers: {', '.join(c.punchline_triggers)}")
        if c.detected_people:
            lines.append(f"  Detected Faces / Speakers: {', '.join(c.detected_people)}")
        if c.scenes:
            lines.append(f"  Frame/Scene Breakdown ({len(c.scenes)} segments):")
            for sc in c.scenes[:12]:
                lines.append(
                    f"    - [{sc.start_sec:.1f}s–{sc.end_sec:.1f}s | {sc.motion_level} motion | {sc.lighting}] "
                    f"{sc.visual_summary}"
                )
        lines.append("")
    (intel_dir / "folder_index.txt").write_text("\n".join(lines), encoding="utf-8")


def load_folder_vault_index(folder_path: str | Path | None) -> FolderVaultIndex | None:
    if not folder_path:
        return None
    from app.core.drive_resolver import resolve_path_across_drives, safe_is_dir

    fp = Path(folder_path)
    if not safe_is_dir(fp):
        resolved, remapped, _ = resolve_path_across_drives(fp, expect_dir=True)
        if remapped and resolved is not None:
            fp = resolved
        else:
            return None

    idx_file = fp / "_ai_studio_intel" / "folder_index.json"
    if not idx_file.is_file():
        return None
    try:
        raw_data = json.loads(idx_file.read_text(encoding="utf-8"))
        actual_root = fp.resolve()
        stored_root_str = str(raw_data.get("folder_path") or "").strip() if isinstance(raw_data, dict) else ""
        if stored_root_str and stored_root_str.rstrip("\\/").lower() != str(actual_root).rstrip("\\/").lower():
            from app.core.drive_resolver import rewrite_paths_in_json_obj, split_windows_drive

            replacements: list[tuple[str, str]] = [(stored_root_str, str(actual_root))]
            old_sp = split_windows_drive(stored_root_str)
            new_sp = split_windows_drive(str(actual_root))
            if old_sp and new_sp and old_sp[0] != new_sp[0] and old_sp[1].lower() == new_sp[1].lower():
                replacements.append((old_sp[0], new_sp[0]))
            raw_data, changed = rewrite_paths_in_json_obj(raw_data, replacements)
            idx_obj = FolderVaultIndex.model_validate(raw_data)
            if changed:
                try:
                    _write_folder_index(idx_obj, fp / "_ai_studio_intel")
                except OSError:
                    pass
            return idx_obj
        return FolderVaultIndex.model_validate(raw_data)
    except Exception:  # noqa: BLE001
        return None


def scan_and_index_folder(
    folder_path: str | Path,
    *,
    category: FolderCategory,
    project_id: str | None = None,
    force_refresh: bool = False,
    on_progress: ProgressFn | None = None,
    provider: AIProvider | None = None,
) -> FolderVaultIndex:
    """Incrementally analyze ONLY new videos in `folder_path`, storing intel inside `_ai_studio_intel/`."""
    root = Path(folder_path).resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"Folder not found: {root}")

    intel_dir = folder_intel_dir(root)
    existing_idx = load_folder_vault_index(root)
    existing_by_fp: dict[str, VaultClipEntry] = {}
    if existing_idx and not force_refresh:
        for item in existing_idx.clips:
            existing_by_fp[item.fingerprint] = item

    video_files = sorted(
        p
        for p in root.iterdir()
        if p.is_file() and p.suffix.lower() in VIDEO_EXTS and p.parent.name not in IGNORED_SUBDIRS
    )
    total = max(1, len(video_files))
    entries: list[VaultClipEntry] = []
    newly_added_positions: list[int] = []
    cached_count = 0

    for idx, v_file in enumerate(video_files):
        from app.core.queue import check_not_cancelled

        check_not_cancelled()
        fp_hash = _file_fingerprint(v_file)
        if fp_hash in existing_by_fp and existing_by_fp[fp_hash].ai_analyzed and not force_refresh:
            cached = existing_by_fp[fp_hash].model_copy(update={"file_path": str(v_file)})
            entries.append(cached)
            cached_count += 1
            continue

        if on_progress:
            on_progress(
                round(0.30 * (idx / float(total)), 3),
                f"Indexing new {category} clip ({idx + 1}/{total}): {v_file.name}...",
            )

        clip_id = f"{category[:3]}_{fp_hash[:10]}"
        try:
            probe = probe_media(v_file)
            dur = max(0.1, float(probe.duration_sec or 0.1))
            w = int(probe.width or 1080)
            h = int(probe.height or 1920)
            has_aud = bool(probe.has_audio)
        except Exception:  # noqa: BLE001
            dur, w, h, has_aud = 3.0, 1080, 1920, False

        triage = triage_clip_audio_local(v_file, duration_sec=dur, has_audio=has_aud, folder_category=category)

        # Save detailed per-clip intelligence + keyframes directly inside `<Folder>/_ai_studio_intel/`
        thumb_path: str | None = None
        sheet_path: str | None = None
        vis_summary = f"{category} clip ({dur:.1f}s)"
        subjs: list[str] = []
        emo = "neutral"
        scene_segments: list[VaultSceneSegment] = []
        try:
            ci_doc = analyze_single_clip_intelligence(
                project_id=project_id or f"folder_{root.name}",
                asset_id=clip_id,
                filename=v_file.name,
                video_path=v_file,
                intel_root=intel_dir,
                force_refresh=force_refresh,
                provider=provider,
                run_ai_vision=False,
            )
            vis_summary = ci_doc.overall_visual_summary
            if ci_doc.scenes:
                thumb_path = ci_doc.scenes[0].keyframe_path
                subjs = list(ci_doc.scenes[0].subjects_in_frame)
                emo = ci_doc.scenes[0].emotions
                for sc in ci_doc.scenes:
                    scene_segments.append(
                        VaultSceneSegment(
                            start_sec=round(float(sc.start_sec), 2),
                            end_sec=round(float(sc.end_sec), 2),
                            visual_summary=sc.visual_summary or vis_summary,
                            subjects=list(sc.subjects_in_frame),
                            lighting=sc.lighting_summary or "balanced",
                            motion_level=sc.shot_type or "steady",
                            keyframe_path=sc.keyframe_path,
                        )
                    )
            c_folder = clip_folder_for_asset(intel_dir, clip_id, v_file.name)
            cs = c_folder / "keyframes" / "contact_sheet.jpg"
            if cs.is_file():
                sheet_path = str(cs)
        except Exception:  # noqa: BLE001
            # Ensure even quirky clips get at least one frame attempt via fast seek
            try:
                c_folder = clip_folder_for_asset(intel_dir, clip_id, v_file.name)
                _extract_sampled_frames_fast(
                    v_file, folder=c_folder, duration=dur, src_fps=30.0, max_src_dim=max(w, h), sample_fps=2.0
                )
            except Exception:  # noqa: BLE001
                pass

        # Transcribe short comedy memes once so AI knows the exact spoken punchline + English meaning!
        dlg_text = ""
        en_meaning = ""
        if category == "comedy_memes" and has_aud and dur <= 45.0:
            try:
                from app.services.transcription import transcribe_clip

                tr_c = transcribe_clip(
                    v_file,
                    clip_id,
                    mode="auto",
                    project_id=project_id,
                    known_duration_sec=dur,
                    context_hint=f"Comedy meme clip: {v_file.stem}",
                )
                dlg_text = " ".join(w_item.text for w_item in tr_c.words).strip()
                en_meaning = tr_c.english_translation.strip() or dlg_text
            except Exception:  # noqa: BLE001
                pass

        stem_tokens = [tok for tok in re.split(r"[^a-zA-Z0-9]+", v_file.stem.lower()) if len(tok) >= 3]
        entry = VaultClipEntry(
            clip_id=clip_id,
            fingerprint=fp_hash,
            filename=v_file.name,
            file_path=str(v_file),
            folder_category=category,
            duration_sec=round(dur, 3),
            width=w,
            height=h,
            orientation=_classify_orientation(w, h),
            has_audio=has_aud,
            mean_volume_db=round(float(triage["mean_volume_db"]), 2),
            speech_ratio=float(triage["speech_ratio"]),
            triage_bucket=triage["triage_bucket"],
            audio_profile=triage["audio_profile"],
            recommended_insert_mode=triage["recommended_insert_mode"],
            default_volume_db=float(triage["default_volume_db"]),
            usable_as_broll=(category in ("broll", "comedy_memes") or triage["triage_bucket"] == "pure_broll_silent"),
            visual_summary=vis_summary,
            subjects=subjs,
            emotions=emo,
            tags=list(dict.fromkeys([category, *stem_tokens[:6]])),
            dialogue_text=dlg_text,
            english_meaning=en_meaning,
            punchline_triggers=stem_tokens[:5] if category == "comedy_memes" else [],
            best_start_sec=0.0,
            best_end_sec=round(min(dur, 4.0 if category == "comedy_memes" else 6.0), 3),
            thumbnail_path=thumb_path,
            contact_sheet_path=sheet_path,
            scenes=scene_segments,
            ai_analyzed=False,
        )
        newly_added_positions.append(len(entries))
        entries.append(entry)

    # Multimodal Video+Audio AI analysis for newly discovered short/medium clips (<16s) + contact-sheet fallback!
    settings = get_settings()
    ai = provider or get_ai_provider()
    is_live_ai = (
        bool(newly_added_positions)
        and ai.__class__.__name__ != "MockAIProvider"
        and settings.ai_provider.lower() != "mock"
    )

    import contextvars
    import threading
    from concurrent.futures import ThreadPoolExecutor, as_completed

    from app.core.hardware_profile import get_hardware_profile
    from app.core.queue import JobCancelledError, check_not_cancelled

    save_lock = threading.Lock()

    def _persist_incremental_checkpoint() -> None:
        """Persist all already-analyzed clips to `folder_index.json` so Stop/restart never loses finished AI work."""
        with save_lock:
            ready_entries = [e for e in entries if e.ai_analyzed]
            if not ready_entries:
                return
            partial = FolderVaultIndex(
                folder_path=str(root),
                folder_category=category,
                intel_dir=str(intel_dir),
                total_clips=len(ready_entries),
                newly_analyzed_count=sum(
                    1 for p_i in newly_added_positions if entries[p_i].ai_analyzed
                ),
                cached_skipped_count=cached_count,
                dialogue_count=sum(1 for e in ready_entries if e.triage_bucket == "dialogue_clip"),
                pure_broll_count=sum(1 for e in ready_entries if e.triage_bucket == "pure_broll_silent"),
                comedy_meme_count=sum(1 for e in ready_entries if e.triage_bucket == "comedy_meme"),
                clips=ready_entries,
            )
            try:
                _write_folder_index(partial, intel_dir)
            except OSError:
                pass

    # Fast Flex contact-sheet batching (6 clips per 1 Flex call, inline JPEGs, up to 3 parallel Flex batches):
    # avoids waiting 1-by-1 in Google's 1-15 min Flex queue for dozens of individual video uploads!
    remaining_for_batch: list[int] = list(newly_added_positions) if is_live_ai else []

    if is_live_ai and remaining_for_batch:
        batch_size = 6
        batches = [remaining_for_batch[i : i + batch_size] for i in range(0, len(remaining_for_batch), batch_size)]
        total_batches = len(batches)
        hw_workers = get_hardware_profile().clip_intel_workers
        max_batch_workers = max(1, min(3, hw_workers, total_batches))

        if on_progress:
            on_progress(
                0.32,
                f"AI tagging {len(remaining_for_batch)} {category} clip(s) in {total_batches} "
                f"Flex contact-sheet batch(es) ({max_batch_workers}x parallel, Flex -50%)...",
            )

        sys_p = (
            "You are a precision documentary & commercial video editor cataloging reusable footage & comedy memes. "
            "For each clip contact sheet, return concrete `visual_summary`, `subjects`, `emotions`, `actions` "
            "(e.g. entering_room, welcoming, waving_hello, saying_hello, hugging, smiling, laughing, feeding, "
            "cake_cutting, playing, running, crying, fighting, clapping), `objects_and_decor` (balloons, decorations, "
            "cake, gifts, food, vehicles), `audio_events`, `action_energy` (`calm`/`medium`/`high_action`), "
            "`story_beats`, `safe_for_story_pause`, searchable `tags`, `domain_category` (`family_birthday`, "
            "`food_dining`, `ev_auto_expo`, `office_business`, `travel_airport`, `embassy_government`, "
            "`business_card_or_text`, `lifestyle_general`, `unusable`), `framing_quality_score` (1-10), "
            "`is_unusable_broll`, `unusable_reason`, `usable_as_broll`, `audio_profile`, "
            "`recommended_insert_mode`, and `punchline_triggers`. "
            "Set `is_unusable_broll: true`, `usable_as_broll: false`, and `framing_quality_score <= 4` whenever "
            "most of the frame is an empty stage/wall/floor with a tiny corner subject, a random third-party "
            "business/visiting card, or blurry/accidental camera footage."
        )

        def _process_one_batch(b_idx: int, group: list[int]) -> tuple[int, int]:
            check_not_cancelled()
            handles: list[UploadedMediaHandle] = []
            payload: list[dict[str, Any]] = []
            pos_by_id: dict[str, int] = {}
            tagged_cnt = 0
            try:
                with api_cost_context(project_id, "clip_intelligence"):
                    for pos in group:
                        item = entries[pos]
                        img_p = Path(item.contact_sheet_path or item.thumbnail_path or "")
                        if not img_p.is_file():
                            continue
                        handles.append(ai.upload_media(img_p, mime_type="image/jpeg"))
                        pos_by_id[item.clip_id] = pos
                        payload.append(
                            {
                                "clip_id": item.clip_id,
                                "filename": item.filename,
                                "folder_category": item.folder_category,
                                "duration_sec": item.duration_sec,
                                "local_audio_profile": item.audio_profile,
                                "dialogue_text": item.dialogue_text[:180],
                                "english_meaning": item.english_meaning[:180],
                            }
                        )
                    if handles and payload:
                        res = _call_vision_with_fallback(
                            ai,
                            system_prompt=sys_p,
                            user_prompt=f"Catalog these {len(payload)} clips:\n```json\n{json.dumps(payload)}\n```",
                            response_model=_AIVaultBatchResponse,
                            media=handles,
                            max_retries=1,
                        )
                        for tagged in res.clips:
                            if tagged.clip_id not in pos_by_id:
                                continue
                            pos = pos_by_id[tagged.clip_id]
                            cur = entries[pos]
                            # Preserve comedy meme pause-A-roll preference when audio exists
                            eff_mode = tagged.recommended_insert_mode
                            if cur.folder_category == "comedy_memes" and cur.has_audio and cur.mean_volume_db > -50.0:
                                eff_mode = "cutaway_insert_pause_aroll"
                            eff_vol = (
                                0.0
                                if eff_mode == "cutaway_insert_pause_aroll"
                                else (-16.0 if eff_mode == "overlay_ducked_sfx" else -60.0)
                            )
                            ai_unusable = bool(
                                tagged.is_unusable_broll
                                or tagged.domain_category == "unusable"
                                or int(tagged.framing_quality_score or 7) <= 4
                            )
                            ai_reason = str(tagged.unusable_reason or "").strip()
                            if not ai_unusable and cur.folder_category in ("working", "broll"):
                                try:
                                    from app.services.video_broll_segregator import assess_broll_clip_framing_quality

                                    ok_frame, frame_reason = assess_broll_clip_framing_quality(Path(cur.file_path))
                                    if not ok_frame and frame_reason not in ("file_missing", "cannot_open"):
                                        ai_unusable = True
                                        ai_reason = ai_reason or f"Poor framing: {frame_reason}"
                                except Exception:  # noqa: BLE001
                                    pass
                            eff_usable = bool(tagged.usable_as_broll and not ai_unusable)
                            entries[pos] = cur.model_copy(
                                update={
                                    "visual_summary": tagged.visual_summary or cur.visual_summary,
                                    "subjects": tagged.subjects or cur.subjects,
                                    "emotions": tagged.emotions or cur.emotions,
                                    "actions": list(tagged.actions) or cur.actions,
                                    "objects_and_decor": list(tagged.objects_and_decor) or cur.objects_and_decor,
                                    "audio_events": list(tagged.audio_events) or cur.audio_events,
                                    "action_energy": tagged.action_energy or cur.action_energy,
                                    "story_beats": list(tagged.story_beats) or cur.story_beats,
                                    "safe_for_story_pause": bool(tagged.safe_for_story_pause and eff_usable),
                                    "domain_category": tagged.domain_category or cur.domain_category,
                                    "framing_quality_score": min(
                                        int(tagged.framing_quality_score or 7),
                                        3 if ai_unusable else 10,
                                    ),
                                    "is_unusable_broll": ai_unusable,
                                    "unusable_reason": ai_reason,
                                    "tags": list(
                                        dict.fromkeys(
                                            [
                                                *cur.tags,
                                                tagged.domain_category,
                                                *tagged.actions,
                                                *tagged.objects_and_decor,
                                                *tagged.tags,
                                            ]
                                        )
                                    )[:24],
                                    "usable_as_broll": eff_usable,
                                    "audio_profile": tagged.audio_profile,
                                    "recommended_insert_mode": eff_mode,
                                    "default_volume_db": eff_vol,
                                    "punchline_triggers": tagged.punchline_triggers or cur.punchline_triggers,
                                    "ai_analyzed": True,
                                }
                            )
                            tagged_cnt += 1
                        _persist_incremental_checkpoint()
            except JobCancelledError:
                _persist_incremental_checkpoint()
                raise
            except Exception:  # noqa: BLE001
                pass
            finally:
                for h_item in handles:
                    ai.cleanup_media(h_item)
            return b_idx, tagged_cnt

        done_batches = 0
        with ThreadPoolExecutor(max_workers=max_batch_workers) as pool:
            fut_map = {}
            for b_idx, grp in enumerate(batches):
                ctx = contextvars.copy_context()
                fut_map[pool.submit(ctx.run, _process_one_batch, b_idx, grp)] = b_idx

            for fut in as_completed(fut_map):
                try:
                    fut.result()
                except JobCancelledError:
                    for pending in fut_map:
                        pending.cancel()
                    _persist_incremental_checkpoint()
                    raise
                done_batches += 1
                if on_progress:
                    on_progress(
                        round(0.32 + 0.65 * (done_batches / float(total_batches)), 3),
                        f"AI tagged {category} contact-sheet batch ({done_batches}/{total_batches}, Flex -50%)...",
                    )

    # Mark all entries complete at the end of a full scan (including mock/offline runs)
    entries = [e if e.ai_analyzed else e.model_copy(update={"ai_analyzed": True}) for e in entries]

    result = FolderVaultIndex(
        folder_path=str(root),
        folder_category=category,
        intel_dir=str(intel_dir),
        total_clips=len(entries),
        newly_analyzed_count=len(newly_added_positions),
        cached_skipped_count=cached_count,
        dialogue_count=sum(1 for e in entries if e.triage_bucket == "dialogue_clip"),
        pure_broll_count=sum(1 for e in entries if e.triage_bucket == "pure_broll_silent"),
        comedy_meme_count=sum(1 for e in entries if e.triage_bucket == "comedy_meme"),
        clips=entries,
    )
    _write_folder_index(result, intel_dir)
    if on_progress:
        on_progress(1.0, f"Indexed {len(entries)} {category} clip(s) ({len(newly_added_positions)} new).")
    return result


def detect_broll_windows_in_long_video(
    video_path: Path,
    *,
    duration_sec: float,
    min_window_sec: float = 3.0,
    max_clip_sec: float = 8.0,
    max_cuts: int = 6,
) -> list[tuple[float, float]]:
    """Detect clean non-dialogue B-roll intervals (>= 3s) inside a long video using $0 local FFmpeg silencedetect."""
    if duration_sec < 12.0 or not video_path.is_file():
        return []
    scan_limit = min(duration_sec, 1800.0)
    try:
        proc = subprocess.run(
            [
                "ffmpeg",
                "-nostdin",
                "-hide_banner",
                "-i",
                str(video_path),
                "-t",
                f"{scan_limit:.2f}",
                "-vn",
                "-af",
                f"silencedetect=noise=-34dB:d={min_window_sec:.2f}",
                "-f",
                "null",
                "-",
            ],
            capture_output=True,
            text=True,
            timeout=90,
            check=False,
        )
        stderr = proc.stderr or ""
    except Exception:  # noqa: BLE001
        return []

    starts = [float(m.group(1)) for m in re.finditer(r"silence_start:\s*([0-9.]+)", stderr)]
    ends = [float(m.group(1)) for m in re.finditer(r"silence_end:\s*([0-9.]+)", stderr)]
    raw_windows: list[tuple[float, float]] = []
    for idx, st in enumerate(starts):
        en = ends[idx] if idx < len(ends) else scan_limit
        # Trim 0.35s safety margin on both ends so we never clip a speaker's word
        s_trim = max(0.0, st + 0.35)
        e_trim = min(duration_sec, en - 0.35)
        if e_trim - s_trim >= min_window_sec:
            raw_windows.append((round(s_trim, 2), round(min(e_trim, s_trim + max_clip_sec), 2)))

    # Prefer longest clean visual stretches, sorted chronologically, capped at `max_cuts`
    raw_windows.sort(key=lambda pair: pair[1] - pair[0], reverse=True)
    chosen = sorted(raw_windows[:max_cuts], key=lambda pair: pair[0])
    return chosen


def _cut_broll_subclip_ffmpeg(src: Path, dest: Path, start_sec: float, end_sec: float) -> bool:
    """Cut a frame-exact B-roll sub-clip from a long video into `dest` so no speaker dialogue leaks in."""
    from app.core.ffmpeg_utils import run_ffmpeg_adaptive_encode

    dur = max(0.5, end_sec - start_sec)
    try:
        run_ffmpeg_adaptive_encode(
            ["-y", "-ss", f"{start_sec:.3f}", "-i", str(src), "-t", f"{dur:.3f}"],
            ["-c:a", "aac", "-b:a", "128k", "-movflags", "+faststart", str(dest)],
            quality="veryfast",
            crf=21,
            hwaccel_decode=True,
            timeout=120,
        )
        return dest.is_file() and dest.stat().st_size > 8_192
    except Exception:  # noqa: BLE001
        return False


def detect_ai_broll_cuts_in_long_video(
    video_path: Path,
    *,
    clip: VaultClipEntry,
    silent_windows: list[tuple[float, float]],
    project_id: str | None = None,
    provider: AIProvider | None = None,
    max_cuts: int = 6,
) -> list[_AIBrollCutProposal]:
    """Use cheapest non-lite Flex multimodal vision (Gemini 3.8 Flash -> 3.6 Flash -> 2.5 Flash fallback) on ONE
    timestamped contact sheet to pick ONLY genuine, high-quality B-roll portions (rejecting blurry/floor/awkward
    silent talking-head shots, while catching great visual B-roll even over background music/crowd noise)."""
    settings = get_settings()
    ai = provider or get_ai_provider()

    def _fallback_proposals() -> list[_AIBrollCutProposal]:
        return [
            _AIBrollCutProposal(
                start_sec=s,
                end_sec=e,
                slug_title="scene",
                visual_summary=f"Silent visual B-roll segment ({s:.1f}s–{e:.1f}s) from {clip.filename}",
                subjects=list(clip.subjects[:4]),
                tags=["broll", "auto_cut", *clip.tags[:4]],
                quality_score=7,
                audio_profile="silent",
                recommended_insert_mode="overlay_muted",
            )
            for s, e in silent_windows[:max_cuts]
        ]

    # Skip AI if explicitly mock (unless a custom test provider was injected directly)
    is_mock_ai = ai.__class__.__name__ == "MockAIProvider" or (
        provider is None and settings.ai_provider.lower() == "mock"
    )
    img_path = Path(clip.contact_sheet_path or clip.thumbnail_path or "")
    if is_mock_ai or not img_path.is_file():
        return _fallback_proposals()

    sys_prompt = (
        "You are an expert B-roll assistant editor inspecting a single timestamped contact sheet of a long video. "
        "Your job is to pick ONLY the best reusable visual B-roll portions (3.0s to 8.5s each, up to 6 cuts) to save "
        "into the user's permanent Shared B-Roll Library.\n"
        "RULES:\n"
        "1. REJECT garbage frames (score <= 5): blurry/out-of-focus camera shake, floor/ceiling/pocket shots, "
        "dark empty frames, or an awkward speaker just standing silently waiting for the mic.\n"
        "2. KEEP great reusable visual shots (score 6-10): products, cars, venue/stage wide shots, crowd reactions/"
        "applause, close-ups of hands/actions, signage, branding, awards, scenic establishing pans — EVEN IF there was "
        "ambient music/crowd noise (not in silent_windows) as long as it is a visual cutaway, not close-up talking.\n"
        "3. When a great shot overlaps one of the provided `silent_windows`, snap `start_sec`/`end_sec` inside that "
        "silent window so zero speaker dialogue leaks in.\n"
        "4. Give each cut a short clean lowercase `slug_title` (2-4 words, underscores, e.g. `showroom_car_pan`, "
        "`crowd_applause_wide`), accurate `visual_summary`, `subjects`, searchable `tags`, `quality_score` (1-10), "
        "`audio_profile`, and `recommended_insert_mode` (`overlay_muted` or `overlay_ducked_sfx`)."
    )
    user_payload = {
        "filename": clip.filename,
        "duration_sec": round(clip.duration_sec, 2),
        "silent_windows_sec": [[s, e] for s, e in silent_windows],
        "scene_timestamps_sec": [
            {"start": sc.start_sec, "end": sc.end_sec, "shot": sc.motion_level, "lighting": sc.lighting}
            for sc in (clip.scenes or [])[:16]
        ],
    }

    handle: UploadedMediaHandle | None = None
    try:
        handle = ai.upload_media(img_path, mime_type="image/jpeg")
        # Gemini 3.8 Flash Flex primary (never lite or <3.8 models)
        models_to_try = [settings.gemini_model_clip_intel, "gemini-3.8-flash"]
        ordered_models = list(
            dict.fromkeys(m for m in models_to_try if m and "lite" not in m.lower() and "2.5" not in m and "2.0" not in m)
        )
        resp: _AIBrollCutResponse | None = None
        with api_cost_context(project_id, "broll_extractor"):
            for mdl in ordered_models:
                try:
                    resp = ai.generate_structured(
                        system_prompt=sys_prompt,
                        user_prompt=(
                            "Select the best reusable B-roll cut windows from this timestamped contact sheet:\n"
                            f"```json\n{json.dumps(user_payload)}\n```"
                        ),
                        response_model=_AIBrollCutResponse,
                        model=mdl,
                        media=[handle],
                        max_retries=2,
                    )
                    if resp is not None:
                        break
                except Exception:  # noqa: BLE001
                    continue

        if resp is None:
            return _fallback_proposals()

        # Filter to quality >= 6, clamp within video duration, enforce 2.5s..9.0s, deduplicate overlaps
        accepted: list[_AIBrollCutProposal] = []
        for item in sorted(resp.cuts, key=lambda c: c.quality_score, reverse=True):
            if item.quality_score < 6:
                continue
            s = max(0.0, min(clip.duration_sec - 2.5, float(item.start_sec)))
            e = max(s + 2.5, min(clip.duration_sec, float(item.end_sec)))
            if e - s > 9.0:
                e = s + 8.0
            if e - s < 2.5:
                continue
            if any(not (e <= prev.start_sec or s >= prev.end_sec) for prev in accepted):
                continue
            clean_slug = re.sub(r"[^a-z0-9]+", "_", item.slug_title.lower()).strip("_")[:28] or "scene"
            accepted.append(
                item.model_copy(
                    update={
                        "start_sec": round(s, 2),
                        "end_sec": round(e, 2),
                        "slug_title": clean_slug,
                    }
                )
            )
            if len(accepted) >= max_cuts:
                break
        accepted.sort(key=lambda c: c.start_sec)
        return accepted
    except Exception:  # noqa: BLE001
        return _fallback_proposals()
    finally:
        if handle is not None:
            try:
                ai.cleanup_media(handle)
            except Exception:  # noqa: BLE001
                pass


def export_working_brolls_to_shared_folder(
    working_index: FolderVaultIndex,
    shared_broll_folder: str | Path,
    *,
    project_id: str | None = None,
    faces_folder: str | Path | None = None,
    extract_from_long_videos: bool = True,
    force_refresh: bool = False,
    provider: AIProvider | None = None,
    on_progress: ProgressFn | None = None,
) -> dict[str, Any]:
    """Save pure B-roll clips AND Video-AI-segregated B-roll highlights from long Working videos into Shared B-Roll."""
    from app.services.video_broll_segregator import segregate_and_save_brolls_from_video

    target_dir = Path(shared_broll_folder).resolve()
    target_dir.mkdir(parents=True, exist_ok=True)
    target_intel = folder_intel_dir(target_dir)

    # Prune any clips the user manually deleted directly from the Shared B-Roll Folder!
    existing = load_folder_vault_index(target_dir)
    existing_clips = [c for c in (existing.clips if existing else []) if Path(c.file_path).is_file()]
    existing_names = {c.filename.lower() for c in existing_clips}
    copied: list[str] = []
    extracted_cuts: list[str] = []
    skipped_cached: list[str] = []
    total_work = max(1, len(working_index.clips))

    for w_idx, clip in enumerate(working_index.clips):
        src = Path(clip.file_path)
        if not src.is_file():
            continue

        # Case A: Long continuous raw video (>= 15s) — INCLUDING party/event/pure-B-roll recordings!
        # Slice into distinct labeled moments (entering room, welcoming, cake cutting, laughing, hugs, decor, etc.)
        segregated_ok = False
        if extract_from_long_videos and clip.duration_sec >= 15.0:
            if copied:
                _write_folder_index(
                    FolderVaultIndex(
                        folder_path=str(target_dir),
                        folder_category="broll",
                        intel_dir=str(target_intel),
                        total_clips=len(existing_clips),
                        clips=existing_clips,
                    ),
                    target_intel,
                )
            base_p = w_idx / float(total_work)
            span_p = 1.0 / float(total_work)
            seg_res = segregate_and_save_brolls_from_video(
                src,
                target_dir,
                project_id=project_id,
                faces_folder=faces_folder,
                force_refresh=force_refresh,
                provider=provider,
                on_progress=(
                    (lambda p, m, b=base_p, s=span_p: on_progress(round(min(0.99, b + s * p), 3), m))
                    if on_progress
                    else None
                ),
            )
            if seg_res.get("skipped") and seg_res.get("reason") == "already_segregated_cached":
                skipped_cached.append(clip.filename)
                segregated_ok = True
            else:
                new_cuts = seg_res.get("extracted_cuts") or []
                if new_cuts:
                    segregated_ok = True
                    extracted_cuts.extend(new_cuts)
                    refreshed = load_folder_vault_index(target_dir)
                    if refreshed:
                        existing_clips = [c for c in refreshed.clips if Path(c.file_path).is_file()]
                        existing_names = {c.filename.lower() for c in existing_clips}

        # Case B: Short pure B-roll clip (< 15s), OR long pure B-roll that yielded 0 sub-cuts -> copy whole clip!
        if (not segregated_ok) and (clip.triage_bucket == "pure_broll_silent" or clip.usable_as_broll):
            dest = target_dir / sanitize_filename(src.name)
            if dest.name.lower() in existing_names and dest.is_file():
                continue
            try:
                shutil.copy2(src, dest)
                copied.append(dest.name)
                src_clip_intel = clip_folder_for_asset(Path(working_index.intel_dir), clip.clip_id, clip.filename)
                dst_clip_intel = clip_folder_for_asset(target_intel, clip.clip_id, dest.name)
                if src_clip_intel.is_dir() and src_clip_intel != dst_clip_intel:
                    shutil.copytree(src_clip_intel, dst_clip_intel, dirs_exist_ok=True)
                new_entry = clip.model_copy(
                    update={
                        "file_path": str(dest),
                        "filename": dest.name,
                        "folder_category": "broll",
                        "fingerprint": _file_fingerprint(dest),
                        "usable_as_broll": True,
                    }
                )
                existing_clips.append(new_entry)
                existing_names.add(dest.name.lower())
            except Exception:  # noqa: BLE001
                continue

    updated = FolderVaultIndex(
        folder_path=str(target_dir),
        folder_category="broll",
        intel_dir=str(target_intel),
        total_clips=len(existing_clips),
        newly_analyzed_count=len(copied) + len(extracted_cuts),
        cached_skipped_count=max(0, len(existing_clips) - len(copied) - len(extracted_cuts)),
        dialogue_count=sum(1 for e in existing_clips if e.triage_bucket == "dialogue_clip"),
        pure_broll_count=sum(1 for e in existing_clips if e.triage_bucket == "pure_broll_silent"),
        comedy_meme_count=sum(1 for e in existing_clips if e.triage_bucket == "comedy_meme"),
        clips=existing_clips,
    )
    _write_folder_index(updated, target_intel)

    return {
        "copied_count": len(copied),
        "copied_files": copied,
        "extracted_cuts_count": len(extracted_cuts),
        "extracted_cuts": extracted_cuts,
        "skipped_already_segregated": skipped_cached,
        "shared_broll_total": len(existing_clips),
    }


def _parse_broll_source_interval(path_str: str) -> tuple[str, float, float] | None:
    """Parse `<src_stem>_broll_<slug>_0012s_0018s.mp4` into `(src_stem, start_sec, end_sec)` to stop overlap repeats."""
    name = Path(path_str).name.lower()
    m = re.match(r"^(.+?)_broll_.+?_(\d{3,5})s_(\d{3,5})s\.mp4$", name)
    if not m:
        return None
    return (m.group(1), float(int(m.group(2))), float(int(m.group(3))))


_DOMAIN_FAMILY_CUES = frozenset(
    {
        "birthday",
        "cake",
        "balloons",
        "balloon",
        "toddler",
        "baby",
        "child",
        "children",
        "kid",
        "kids",
        "daughter",
        "son",
        "party",
        "celebration",
        "kitkat",
        "chocolate",
        "chocolates",
        "candles",
        "hanvika",
        "hanshika",
        "dupatta",
        "grandma",
        "grandpa",
        "feeding",
        "toy",
        "toys",
        "janmadin",
    }
)
_DOMAIN_FOOD_CUES = frozenset(
    {
        "food",
        "noodle",
        "noodles",
        "meal",
        "eat",
        "eating",
        "dinner",
        "lunch",
        "breakfast",
        "restaurant",
        "cafe",
        "kitchen",
        "dish",
        "plate",
        "bowl",
        "biryani",
        "snack",
        "snacks",
        "hong",
        "hongs",
        "chowmein",
        "dining",
        "khana",
    }
)
_DOMAIN_CARD_CUES = frozenset(
    {
        "visiting",
        "pamnani",
        "brochure",
        "pamphlet",
        "qrcode",
        "gstin",
        "khasra",
        "letterhead",
        "flyer",
    }
)
_DOMAIN_VEHICLE_CUES = frozenset(
    {
        "car",
        "cars",
        "suv",
        "vinfast",
        "hyundai",
        "mpv",
        "vehicle",
        "vehicles",
        "scooter",
        "scooters",
        "bike",
        "bikes",
        "motorcycle",
        "showroom",
        "steering",
        "headlights",
        "ev",
        "skandaa",
    }
)
_DOMAIN_EMBASSY_CUES = frozenset(
    {
        "embassy",
        "consulate",
        "visa",
        "passport",
        "immigration",
        "customs",
    }
)
_DOMAIN_TRAVEL_CUES = frozenset(
    {
        "airport",
        "flight",
        "airplane",
        "boarding",
        "luggage",
        "suitcase",
        "terminal",
        "runway",
        "hotel",
    }
)
_UNUSABLE_SUMMARY_PHRASES = (
    "empty stage",
    "mostly empty",
    "running away",
    "running in the corner",
    "corner of the frame",
    "partially visible",
    "barely visible",
    "out of focus",
    "blurry floor",
    "shaky floor",
    "pocket shot",
    "visiting card",
    "business card",
    "contact card",
    "phone number",
    "arpit pamnani",
    "sanjay international",
    "empty wall",
    "empty room",
    "empty floor",
)


def infer_clip_domain_category(blob_words: set[str], blob_text: str = "", existing: str = "") -> str:
    """Deterministically infer a strict B-roll domain category even on pre-existing cached vault entries."""
    low = (blob_text or "").lower()
    ex = (existing or "").strip().lower()
    if ex and ex != "lifestyle_general":
        return ex
    if (
        bool(blob_words & _DOMAIN_CARD_CUES)
        or "visiting card" in low
        or "business card" in low
        or "contact card" in low
    ):
        return "business_card_or_text"
    if bool(blob_words & _DOMAIN_FAMILY_CUES):
        return "family_birthday"
    if bool(blob_words & _DOMAIN_FOOD_CUES):
        return "food_dining"
    if bool(blob_words & _DOMAIN_VEHICLE_CUES):
        return "ev_auto_expo"
    if bool(blob_words & _DOMAIN_EMBASSY_CUES):
        return "embassy_government"
    if bool(blob_words & _DOMAIN_TRAVEL_CUES):
        return "travel_airport"
    return ex or "lifestyle_general"


def detect_unusable_broll_from_metadata(clip: VaultClipEntry) -> tuple[bool, str]:
    """Return `(is_unusable, reason)` from stored AI quality scores OR deterministic visual-summary cues."""
    if bool(getattr(clip, "is_unusable_broll", False)):
        return True, str(getattr(clip, "unusable_reason", "") or "Flagged unusable by AI quality gate")
    fq = int(getattr(clip, "framing_quality_score", 7) or 7)
    if fq <= 4:
        return True, str(getattr(clip, "unusable_reason", "") or f"Low framing quality ({fq}/10)")
    dom = str(getattr(clip, "domain_category", "") or "").strip().lower()
    if dom == "unusable":
        return True, str(getattr(clip, "unusable_reason", "") or "Unusable / empty framing")
    if dom == "business_card_or_text":
        return True, str(getattr(clip, "unusable_reason", "") or "Close-up visiting/business card")
    summary_low = " ".join(
        [
            str(clip.filename or ""),
            str(clip.visual_summary or ""),
            " ".join(clip.subjects or []),
            " ".join(clip.tags or []),
        ]
    ).lower()
    for phrase in _UNUSABLE_SUMMARY_PHRASES:
        if phrase in summary_low:
            return True, f"Unusable B-roll cue detected ({phrase})"
    blob_words = set(re.split(r"[^a-z0-9]+", summary_low))
    if bool(blob_words & _DOMAIN_CARD_CUES):
        return True, "Third-party visiting card / brochure"
    return False, ""


def search_vault_folders(
    query: str,
    *,
    working_folder: str | Path | None = None,
    broll_folder: str | Path | None = None,
    comedy_memes_folder: str | Path | None = None,
    prefer_comedy_meme: bool = False,
    active_speaker_face_ids: set[str] | None = None,
    active_speaker_people: list[str] | None = None,
    exclude_paths: set[str] | None = None,
    round_broll_usage: dict[str, int] | None = None,
) -> VaultClipEntry | None:
    """Semantically match best clip + exact scene, boosting B-rolls containing the on-screen speaker's face!"""
    _STOP = {
        "the",
        "and",
        "for",
        "with",
        "from",
        "that",
        "this",
        "into",
        "over",
        "clip",
        "video",
        "broll",
        "working",
        "shot",
        "scene",
        "visual",
        "cinematic",
        "overlay",
        # Generic cross-project words that must NEVER trigger unrelated B-roll (e.g. a car in a water-filter talk!)
        "business",
        "company",
        "people",
        "indian",
        "india",
        "money",
        "price",
        "cost",
        "work",
        "time",
        "day",
        "good",
        "best",
        "high",
        "low",
        "new",
        "show",
        "look",
        "make",
        "help",
        "growth",
        "quality",
        "modern",
        "lifestyle",
        "close",
        "frame",
        "presentation",
        "meeting",
        "stage",
        "hall",
        "room",
        "man",
        "person",
        "suit",
        "office",
        "building",
        "event",
        "member",
        "members",
        "provide",
        "just",
        "fix",
        "save",
        "detail",
        "details",
        "explain",
        "connect",
        "asset",
        "income",
        "only",
        "more",
        "very",
        "your",
        "our",
        "their",
        "about",
        "how",
        "why",
        "what",
        "auto",
        "cut",
        "usable",
    }
    _OTHER_SPEAKER_CUES = (
        "microphone",
        "holding a mic",
        "holding mic",
        "speaking into",
        "speaker talking",
        "presenter speaking",
        "talking to camera",
        "delivering speech",
        "at podium",
        "bni member speaking",
        "man speaking",
        "woman speaking",
    )
    _VEHICLE_DOMAIN_TOKENS = {
        "car",
        "cars",
        "suv",
        "vinfast",
        "hyundai",
        "mpv",
        "vehicle",
        "vehicles",
        "scooter",
        "scooters",
        "bike",
        "bikes",
        "motorcycle",
        "showroom",
        "driving",
        "highway",
        "headlights",
        "steering",
        "ev",
        "auto",
        "automotive",
        "skandaa",
    }
    _FAMILY_PARTY_DOMAIN_TOKENS = {
        "birthday",
        "cake",
        "balloons",
        "balloon",
        "butterfly",
        "toddler",
        "baby",
        "child",
        "children",
        "kid",
        "kids",
        "daughter",
        "son",
        "party",
        "celebration",
        "decorations",
        "bunting",
        "grandma",
        "grandpa",
        "feeding",
        "kitkat",
        "chocolate",
        "chocolates",
        "dupatta",
        "candles",
        "hanvika",
        "hanshika",
        "toy",
        "toys",
        "kiddie",
        "girl",
        "boy",
        "janmadin",
        "parivaar",
        "beti",
        "beta",
        "shaadi",
        "mummy",
        "papa",
        "dadi",
        "dada",
        "family",
    }
    _FOOD_DINING_DOMAIN_TOKENS = {
        "food",
        "noodle",
        "noodles",
        "meal",
        "eat",
        "eating",
        "dinner",
        "lunch",
        "breakfast",
        "restaurant",
        "cafe",
        "kitchen",
        "dish",
        "plate",
        "bowl",
        "biryani",
        "snack",
        "snacks",
        "coffee",
        "tea",
        "hong",
        "hongs",
        "chowmein",
        "fried",
        "menu",
        "dining",
        "cooking",
        "chef",
        "khana",
        "nashta",
    }
    _VISITING_CARD_TOKENS = {
        "visiting",
        "pamnani",
        "brochure",
        "pamphlet",
        "qrcode",
        "gstin",
        "khasra",
        "letterhead",
        "flyer",
    }
    _EMBASSY_GOV_TOKENS = {
        "embassy",
        "consulate",
        "visa",
        "passport",
        "queue",
        "security",
        "appointment",
        "government",
        "immigration",
        "customs",
        "document",
        "documents",
        "paperwork",
        "procedure",
        "official",
        "interview",
        "counter",
        "check",
    }
    _BUSINESS_TECH_DOMAIN_TOKENS = {
        "marketing",
        "sales",
        "budget",
        "startup",
        "software",
        "automation",
        "editing",
        "editor",
        "script",
        "prompt",
        "prompts",
        "pipeline",
        "coding",
        "laptop",
        "analytics",
        "revenue",
        "profit",
        "client",
        "agency",
        "strategy",
        "scaling",
        "algorithm",
        "advertisement",
        "advertisements",
        "brand",
        "product",
        "dimensions",
        "specs",
        "expo",
        "exhibition",
        "business",
        "vyapar",
        "dukan",
        "munafa",
        "nivesh",
    }
    _GENERIC_NON_TOPICAL = {
        "office",
        "room",
        "table",
        "standing",
        "people",
        "person",
        "delhi",
        "india",
        "waiting",
        "door",
        "doors",
        "hand",
        "hands",
        "inside",
        "outside",
        "line",
        "card",
        "man",
        "woman",
        "men",
        "women",
        "talking",
        "walking",
        "floor",
        "building",
        "time",
        "day",
        "first",
        "front",
        "back",
        "wall",
        "chair",
        "desk",
        "glass",
        "looking",
        "holding",
        "showing",
        "video",
        "clip",
        "shot",
        "scene",
        "opening",
        "open",
        "close",
        "closed",
        "place",
        "area",
        "hall",
        "street",
        "city",
        "right",
        "left",
        "center",
        "background",
        "camera",
        "frame",
        "wearing",
        "shirt",
        "black",
        "white",
        "blue",
        "red",
        "yellow",
        "green",
        "light",
        "dark",
        "indoor",
        "outdoor",
        "group",
        "crowd",
    }
    _SPECIFIC_SUBPART_TOKENS = {
        "window",
        "windows",
        "sunroof",
        "trunk",
        "climate",
        "vent",
        "vents",
        "adas",
        "radar",
        "highway",
        "lane",
        "brake",
        "braking",
        "charging",
        "battery",
        "seat",
        "seats",
        "headlights",
    }
    _STORY_ACTION_SYNONYM_GROUPS: dict[str, set[str]] = {
        "story_celebration": {
            "party",
            "celebration",
            "celebrate",
            "birthday",
            "cake",
            "cutting",
            "candles",
            "balloons",
            "decorations",
            "decor",
            "confetti",
            "clapping",
            "cheering",
            "cheers",
            "toast",
            "festival",
            "wedding",
            "anniversary",
            "surprise",
            "gifts",
        },
        "story_welcome_arrival": {
            "entering",
            "enter",
            "arrival",
            "arriving",
            "arrive",
            "door",
            "doorway",
            "welcome",
            "welcoming",
            "greeting",
            "greet",
            "hello",
            "hi",
            "waving",
            "wave",
            "namaste",
            "swagat",
            "handshake",
            "guests",
            "guest",
            "opening",
        },
        "story_joy_laughter": {
            "laugh",
            "laughing",
            "laughter",
            "smile",
            "smiling",
            "happy",
            "joy",
            "joyful",
            "fun",
            "giggle",
            "excited",
            "cheerful",
            "reaction",
            "reactions",
        },
        "story_affection_family": {
            "hug",
            "hugging",
            "embrace",
            "feeding",
            "feed",
            "family",
            "friends",
            "bond",
            "love",
            "warm",
            "holding",
            "kiss",
            "blessing",
            "together",
            "reunion",
        },
        "story_high_action_play": {
            "playing",
            "play",
            "running",
            "run",
            "dancing",
            "dance",
            "jumping",
            "jump",
            "sports",
            "workout",
            "gym",
            "action",
            "energetic",
            "kids",
            "children",
            "chase",
            "game",
        },
        "story_drama_emotion": {
            "crying",
            "cry",
            "tears",
            "tearful",
            "emotional",
            "sad",
            "fighting",
            "fight",
            "arguing",
            "argument",
            "angry",
            "tension",
            "shock",
            "shocked",
            "surprised",
            "dramatic",
        },
    }

    def _expand_story_concepts(words: set[str]) -> set[str]:
        out_c: set[str] = set()
        for cname, cset in _STORY_ACTION_SYNONYM_GROUPS.items():
            if words & cset:
                out_c.add(cname)
        return out_c

    tokens = {t for t in re.split(r"[^a-z0-9]+", query.lower()) if len(t) >= 3 and t not in _STOP}
    topical_tokens = {t for t in tokens if t not in _GENERIC_NON_TOPICAL}
    query_low = query.lower()
    query_has_vehicle = bool(tokens & _VEHICLE_DOMAIN_TOKENS)
    query_has_family = bool(tokens & _FAMILY_PARTY_DOMAIN_TOKENS)
    query_has_food = bool(tokens & _FOOD_DINING_DOMAIN_TOKENS)
    query_has_embassy = bool(tokens & _EMBASSY_GOV_TOKENS)
    query_has_business = bool(tokens & _BUSINESS_TECH_DOMAIN_TOKENS)
    query_asks_visiting_card = "visiting card" in query_low or "business card" in query_low
    # Only activate story-action synonym groups (welcome/door/arrival/joy) when NOT an embassy/biz/vehicle query!
    allow_story_synonyms = bool(
        prefer_comedy_meme or query_has_family or not (query_has_embassy or query_has_business or query_has_vehicle)
    )
    query_concepts = _expand_story_concepts(tokens) if allow_story_synonyms else set()
    query_subparts = tokens & _SPECIFIC_SUBPART_TOKENS
    speaker_fids = active_speaker_face_ids or set()
    speaker_terms = {
        t
        for person in (active_speaker_people or [])
        for t in re.split(r"[^a-z0-9]+", person.lower())
        if len(t) >= 3 and t not in _STOP
    }
    excluded = {str(Path(p).resolve()).lower() for p in (exclude_paths or set()) if p}
    excluded_intervals = [iv for iv in (_parse_broll_source_interval(p) for p in excluded) if iv is not None]
    usage_map = round_broll_usage or {}

    candidates: list[tuple[float, VaultClipEntry]] = []
    folders_to_check: list[tuple[str | Path | None, float]] = (
        [(comedy_memes_folder, 3.0), (broll_folder, 1.0), (working_folder, 0.8)]
        if prefer_comedy_meme
        else [(working_folder, 1.5), (broll_folder, 1.4), (comedy_memes_folder, 0.5)]
    )

    for folder_p, prio_bonus in folders_to_check:
        idx = load_folder_vault_index(folder_p)
        if not idx:
            continue
        for clip in idx.clips:
            fp = Path(clip.file_path)
            if not fp.is_file():
                continue
            resolved_low = str(fp.resolve()).lower()
            if resolved_low in excluded:
                continue
            # Hard Guard: Never reuse an overlapping subclip from the same raw moment in the same video!
            cand_iv = _parse_broll_source_interval(resolved_low)
            if cand_iv is not None and any(
                iv[0] == cand_iv[0] and not (cand_iv[2] <= iv[1] + 0.5 or cand_iv[1] >= iv[2] - 0.5)
                for iv in excluded_intervals
            ):
                continue
            if not prefer_comedy_meme and clip.folder_category == "working":
                if not clip.usable_as_broll or clip.triage_bucket != "pure_broll_silent":
                    continue
            # Hard Guard #0: NEVER return a dialogue clip OR unusable/badly-framed clip as B-roll!
            if not prefer_comedy_meme and clip.triage_bucket == "dialogue_clip":
                continue
            if not prefer_comedy_meme:
                unusable_flag, _ = detect_unusable_broll_from_metadata(clip)
                if unusable_flag:
                    continue
            scene_blob = " ".join(f"{sc.visual_summary} {' '.join(sc.subjects)}" for sc in (clip.scenes or []))
            people_blob = " ".join(clip.detected_people or [])
            blob = " ".join(
                [
                    clip.filename,
                    clip.visual_summary,
                    " ".join(clip.subjects),
                    clip.emotions,
                    " ".join(clip.actions or []),
                    " ".join(clip.objects_and_decor or []),
                    " ".join(clip.audio_events or []),
                    " ".join(clip.story_beats or []),
                    str(clip.action_energy or ""),
                    str(clip.domain_category or ""),
                    " ".join(clip.tags),
                    clip.dialogue_text,
                    clip.english_meaning,
                    " ".join(clip.punchline_triggers),
                    people_blob,
                    scene_blob,
                ]
            ).lower()
            blob_words = set(re.split(r"[^a-z0-9]+", blob))
            clip_domain = infer_clip_domain_category(blob_words, blob, existing=str(clip.domain_category or ""))
            clip_concepts = _expand_story_concepts(blob_words) if allow_story_synonyms else set()
            concept_hits = len(query_concepts & clip_concepts)
            # Only topical (non-generic) tokens count as strong matches — prevents "door"/"room"/"people"/"delhi" leaks!
            topical_hits = sum(1 for tok in topical_tokens if tok in blob_words)
            generic_hits = sum(1 for tok in (tokens - topical_tokens) if tok in blob_words)
            hits = topical_hits + (1 if (topical_hits >= 1 and generic_hits >= 1) else 0)
            effective_hits = hits + concept_hits * 2
            face_matched = bool(
                not prefer_comedy_meme
                and (
                    (speaker_fids and (speaker_fids & set(clip.detected_face_ids or [])))
                    or (speaker_terms and any(st in people_blob.lower() for st in speaker_terms))
                )
            )
            # Hard Guard #1: NEVER insert another speaker talking on a microphone over a different speaker!
            if not prefer_comedy_meme and not face_matched:
                if clip.triage_bucket == "dialogue_clip" or any(cue in blob for cue in _OTHER_SPEAKER_CUES):
                    continue
            # Hard Guard #2 (Strict Restricted-Domain Lock): NEVER leak family/birthday, food/noodles,
            # third-party visiting cards, or EV/car clips into unrelated videos (e.g., Embassy/Visa/Expo/Business)!
            if not prefer_comedy_meme:
                clip_is_family = clip_domain == "family_birthday" or bool(blob_words & _FAMILY_PARTY_DOMAIN_TOKENS)
                clip_is_food = clip_domain == "food_dining" or bool(blob_words & _FOOD_DINING_DOMAIN_TOKENS)
                clip_is_vehicle = clip_domain == "ev_auto_expo" or bool(blob_words & _VEHICLE_DOMAIN_TOKENS)
                clip_is_card = (
                    clip_domain == "business_card_or_text"
                    or bool(blob_words & _VISITING_CARD_TOKENS)
                    or "visiting card" in blob
                    or "business card" in blob
                    or "contact card" in blob
                )
                clip_is_biz = clip_domain == "office_business" or bool(blob_words & _BUSINESS_TECH_DOMAIN_TOKENS)
                if clip_is_card and not query_asks_visiting_card:
                    continue
                if clip_is_family and not query_has_family:
                    continue
                if clip_is_food and not query_has_food:
                    continue
                if clip_is_vehicle and not query_has_vehicle:
                    continue
                if query_has_family and not query_has_business and not query_has_vehicle and clip_is_biz:
                    continue

            # Strict Domain Relevance Gate: ALWAYS require >=2 effective hits (NEVER let face_matched bypass relevance!)
            if query_subparts and not prefer_comedy_meme and not (blob_words & query_subparts):
                continue
            min_required_hits = 2 if len(topical_tokens) >= 2 else 1
            if (
                effective_hits < min_required_hits
                and not (prefer_comedy_meme and clip.folder_category == "comedy_memes")
            ):
                continue

            prior_batch_uses = int(usage_map.get(resolved_low, 0))
            score = float(hits) * 2.0 + float(concept_hits) * 3.5 + prio_bonus - (prior_batch_uses * 5.0)
            # Face-Identity Tie-Breaker ONLY (never overrides topic relevance or repeats stale clips!)
            if face_matched:
                score += 2.0 if (speaker_fids and (speaker_fids & set(clip.detected_face_ids or []))) else 1.5
            if prefer_comedy_meme and clip.folder_category == "comedy_memes":
                score += 2.0
            if clip.safe_for_story_pause:
                score += 1.0

            # Pick the highest-scoring timestamped scene inside this clip so exact frames are used!
            matched_clip = clip
            if clip.scenes:
                best_sc = max(
                    clip.scenes,
                    key=lambda sc: sum(
                        1 for tok in tokens if tok in f"{sc.visual_summary} {' '.join(sc.subjects)}".lower()
                    ),
                )
                sc_hits = sum(
                    1 for tok in tokens if tok in f"{best_sc.visual_summary} {' '.join(best_sc.subjects)}".lower()
                )
                if sc_hits > 0:
                    matched_clip = clip.model_copy(
                        update={"best_start_sec": best_sc.start_sec, "best_end_sec": best_sc.end_sec}
                    )
            candidates.append((score, matched_clip))

    if not candidates:
        return None
    candidates.sort(key=lambda pair: pair[0], reverse=True)
    return candidates[0][1]


def search_vault_montage_clips(
    query: str,
    *,
    working_folder: str | Path | None = None,
    broll_folder: str | Path | None = None,
    active_speaker_face_ids: set[str] | None = None,
    active_speaker_people: list[str] | None = None,
    exclude_paths: set[str] | None = None,
    round_broll_usage: dict[str, int] | None = None,
    max_clips: int = 3,
) -> list[VaultClipEntry]:
    """Return up to `max_clips` distinct REAL vault B-roll clips matching a story moment (for micro-montages!)."""
    picked: list[VaultClipEntry] = []
    running_excl = set(exclude_paths or set())
    for _ in range(max(1, int(max_clips))):
        hit = search_vault_folders(
            query,
            working_folder=working_folder,
            broll_folder=broll_folder,
            comedy_memes_folder=None,
            prefer_comedy_meme=False,
            active_speaker_face_ids=active_speaker_face_ids,
            active_speaker_people=active_speaker_people,
            exclude_paths=running_excl,
            round_broll_usage=round_broll_usage,
        )
        if hit is None:
            break
        picked.append(hit)
        running_excl.add(str(Path(hit.file_path).resolve()))
    return picked


def list_real_story_broll_catalog(
    *,
    working_folder: str | Path | None = None,
    broll_folder: str | Path | None = None,
    max_items: int = 24,
) -> list[dict[str, Any]]:
    """Return compact catalog of REAL camera B-roll clips (actions/emotions/objects/audio) for Creative Director."""
    out: list[dict[str, Any]] = []
    seen: set[str] = set()
    for folder_p in (broll_folder, working_folder):
        idx = load_folder_vault_index(folder_p)
        if not idx:
            continue
        for clip in idx.clips:
            fp = Path(clip.file_path)
            if not fp.is_file():
                continue
            norm = str(fp.resolve()).lower()
            if norm in seen:
                continue
            if clip.triage_bucket == "dialogue_clip" or not clip.usable_as_broll:
                continue
            seen.add(norm)
            out.append(
                {
                    "filename": clip.filename,
                    "duration_sec": round(float(clip.duration_sec or 0.0), 1),
                    "visual_summary": (clip.visual_summary or "")[:140],
                    "actions": list(clip.actions or [])[:6],
                    "emotions": clip.emotions or "",
                    "objects_and_decor": list(clip.objects_and_decor or [])[:6],
                    "audio_events": list(clip.audio_events or [])[:5],
                    "action_energy": clip.action_energy or "medium",
                    "story_beats": list(clip.story_beats or [])[:4],
                    "audio_profile": clip.audio_profile,
                    "safe_for_story_pause": bool(clip.safe_for_story_pause),
                }
            )
            if len(out) >= max_items:
                return out
    return out
