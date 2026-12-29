"""B-Roll Library Manager: browse, preview, edit, delete (file + metadata + cache), and index existing B-rolls."""

from __future__ import annotations

import hashlib
import io
import json
import logging
import re
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from PIL import Image

from app.config import get_settings
from app.core.cost_tracker import api_cost_context, get_billing_settings
from app.core.ffmpeg_utils import probe_media
from app.core.queue import check_not_cancelled
from app.core.storage import StorageManager
from app.services.broll_engine import (
    _AI_IMAGE_INDEX_LOCK,
    _AI_IMAGE_LIBRARY_SUBDIR,
    _AI_VIDEO_INDEX_LOCK,
    _AI_VIDEO_LIBRARY_SUBDIR,
    _aspect_ratio_str,
    _load_ai_image_index_locked,
    _load_ai_video_index_locked,
    _write_ai_image_index_locked,
    _write_ai_video_index_locked,
    extract_concept_tags,
    extract_prompt_content_tokens,
)
from app.services.folder_vault import (
    IGNORED_SUBDIRS,
    VIDEO_EXTS,
    detect_unusable_broll_from_metadata,
    folder_intel_dir,
    infer_clip_domain_category,
    load_folder_vault_index,
    scan_and_index_folder,
)

logger = logging.getLogger(__name__)
ProgressFn = Callable[[float, str], None]

_IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp"}


def _collect_library_roots(
    *,
    working_folder: Path | None = None,
    broll_folder: Path | None = None,
) -> dict[str, list[Path]]:
    """Collect deduplicated candidate directories for AI images, AI videos, and vault B-roll clips."""
    broll_roots: list[Path] = []
    seen_roots: set[str] = set()

    def _add_root(p: Path | None) -> None:
        if p is None:
            return
        try:
            rp = p.resolve()
        except Exception:  # noqa: BLE001
            return
        key = str(rp).lower()
        if key not in seen_roots:
            seen_roots.add(key)
            broll_roots.append(rp)

    if broll_folder is not None:
        _add_root(broll_folder)
    if working_folder is not None and working_folder.is_dir():
        _add_root(working_folder / "B-Roll_Highlights")

    ai_img_dirs: list[Path] = []
    ai_vid_dirs: list[Path] = []
    for r in broll_roots:
        ai_img_dirs.append(r / _AI_IMAGE_LIBRARY_SUBDIR)
        ai_vid_dirs.append(r / _AI_VIDEO_LIBRARY_SUBDIR)

    return {
        "broll_roots": broll_roots,
        "ai_image_dirs": ai_img_dirs,
        "ai_video_dirs": ai_vid_dirs,
    }


def _item_id(category: str, fp: Path) -> str:
    raw = f"{category}|{str(fp.resolve()).lower()}"
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()[:16]


def _is_under_any(target: Path, allowed_dirs: list[Path]) -> bool:
    try:
        resolved = target.resolve()
    except Exception:  # noqa: BLE001
        return False
    for d in allowed_dirs:
        try:
            rd = d.resolve()
            if resolved == rd or rd in resolved.parents:
                return True
        except Exception:  # noqa: BLE001
            continue
    return False


def _image_dimensions(fp: Path) -> tuple[int, int]:
    try:
        with Image.open(fp) as im:
            return int(im.size[0]), int(im.size[1])
    except Exception:  # noqa: BLE001
        return 0, 0


def list_broll_library_items(
    *,
    working_folder: Path | None = None,
    broll_folder: Path | None = None,
    storage: StorageManager | None = None,
) -> dict[str, Any]:
    """List ALL AI-generated images, AI-generated videos, & vault B-roll clips with metadata & preview URLs."""
    st_mgr = storage or StorageManager()
    roots = _collect_library_roots(working_folder=working_folder, broll_folder=broll_folder)
    items: list[dict[str, Any]] = []
    seen_files: set[str] = set()

    # 1. AI Generated Images
    for img_dir in roots["ai_image_dirs"]:
        if not img_dir.is_dir():
            continue
        with _AI_IMAGE_INDEX_LOCK:
            meta_by_name = {
                str(e.get("image_file") or ""): e for e in _load_ai_image_index_locked(img_dir) if e.get("image_file")
            }
        for fp in sorted(img_dir.iterdir(), key=lambda p: p.stat().st_mtime if p.is_file() else 0, reverse=True):
            if not fp.is_file() or fp.suffix.lower() not in _IMAGE_EXTS:
                continue
            norm = str(fp.resolve()).lower()
            if norm in seen_files:
                continue
            seen_files.add(norm)
            meta = meta_by_name.get(fp.name) or {}
            st = fp.stat()
            w, h = _image_dimensions(fp)
            aspect = str(meta.get("aspect") or (_aspect_ratio_str(w, h) if (w and h) else ""))
            prompt_txt = str(meta.get("prompt") or "").strip()
            tr_txt = str(meta.get("spoken_transcript") or "").strip()
            tags_raw = meta.get("tags") if isinstance(meta.get("tags"), list) else []
            concepts_raw = meta.get("concept_tags") if isinstance(meta.get("concept_tags"), list) else []
            has_meta = bool(prompt_txt and (concepts_raw or meta.get("content_tokens") or tags_raw))
            url = st_mgr.to_media_url(fp)
            items.append(
                {
                    "item_id": _item_id("ai_image", fp),
                    "category": "ai_image",
                    "filename": fp.name,
                    "file_path": str(fp.resolve()),
                    "folder_path": str(img_dir.resolve()),
                    "media_url": url,
                    "thumbnail_url": url,
                    "file_size_mb": round(st.st_size / (1024 * 1024), 2),
                    "duration_sec": 0.0,
                    "width": w,
                    "height": h,
                    "aspect": aspect,
                    "art_style": str(meta.get("art_style") or "photorealistic"),
                    "model": str(meta.get("model") or ""),
                    "prompt": prompt_txt,
                    "spoken_transcript": tr_txt,
                    "tags": [str(t) for t in tags_raw],
                    "concept_tags": [str(c) for c in concepts_raw],
                    "reference_entity": meta.get("reference_entity"),
                    "reuse_count": int(meta.get("reuse_count") or 0),
                    "created_at": str(
                        meta.get("created_at") or datetime.fromtimestamp(st.st_mtime, tz=UTC).isoformat()
                    ),
                    "last_used_at": str(meta.get("last_used_at") or ""),
                    "has_metadata": has_meta,
                    "domain_category": str(meta.get("domain_category") or "lifestyle_general"),
                    "framing_quality_score": int(meta.get("framing_quality_score") or 8),
                    "is_unusable_broll": False,
                    "unusable_reason": "",
                }
            )

    # 2. AI Generated Videos
    for vid_dir in roots["ai_video_dirs"]:
        if not vid_dir.is_dir():
            continue
        with _AI_VIDEO_INDEX_LOCK:
            meta_by_name = {
                str(e.get("video_file") or ""): e for e in _load_ai_video_index_locked(vid_dir) if e.get("video_file")
            }
        for fp in sorted(vid_dir.iterdir(), key=lambda p: p.stat().st_mtime if p.is_file() else 0, reverse=True):
            if not fp.is_file() or fp.suffix.lower() not in VIDEO_EXTS:
                continue
            norm = str(fp.resolve()).lower()
            if norm in seen_files:
                continue
            seen_files.add(norm)
            meta = meta_by_name.get(fp.name) or {}
            st = fp.stat()
            prompt_txt = str(meta.get("prompt") or "").strip()
            tr_txt = str(meta.get("spoken_transcript") or "").strip()
            tags_raw = meta.get("tags") if isinstance(meta.get("tags"), list) else []
            concepts_raw = meta.get("concept_tags") if isinstance(meta.get("concept_tags"), list) else []
            has_meta = bool(prompt_txt and (concepts_raw or meta.get("content_tokens") or tags_raw))
            url = st_mgr.to_media_url(fp)
            items.append(
                {
                    "item_id": _item_id("ai_video", fp),
                    "category": "ai_video",
                    "filename": fp.name,
                    "file_path": str(fp.resolve()),
                    "folder_path": str(vid_dir.resolve()),
                    "media_url": url,
                    "thumbnail_url": None,
                    "file_size_mb": round(st.st_size / (1024 * 1024), 2),
                    "duration_sec": float(meta.get("duration_sec") or 0.0),
                    "width": 0,
                    "height": 0,
                    "aspect": str(meta.get("aspect") or ""),
                    "art_style": "",
                    "model": str(meta.get("model") or ""),
                    "prompt": prompt_txt,
                    "spoken_transcript": tr_txt,
                    "tags": [str(t) for t in tags_raw],
                    "concept_tags": [str(c) for c in concepts_raw],
                    "reference_entity": meta.get("reference_entity"),
                    "reuse_count": int(meta.get("reuse_count") or 0),
                    "created_at": str(
                        meta.get("created_at") or datetime.fromtimestamp(st.st_mtime, tz=UTC).isoformat()
                    ),
                    "last_used_at": str(meta.get("last_used_at") or ""),
                    "has_metadata": has_meta,
                    "domain_category": str(meta.get("domain_category") or "lifestyle_general"),
                    "framing_quality_score": int(meta.get("framing_quality_score") or 8),
                    "is_unusable_broll": False,
                    "unusable_reason": "",
                }
            )

    # 3. Vault / Segregated / Dropped B-Roll Video Clips
    for br_root in roots["broll_roots"]:
        if not br_root.is_dir():
            continue
        vault_idx = load_folder_vault_index(br_root)
        vault_by_path: dict[str, Any] = {}
        if vault_idx:
            for c in vault_idx.clips:
                try:
                    vault_by_path[str(Path(c.file_path).resolve()).lower()] = c
                except Exception:  # noqa: BLE001
                    continue
        for fp in sorted(br_root.rglob("*"), key=lambda p: p.stat().st_mtime if p.is_file() else 0, reverse=True):
            if not fp.is_file() or fp.suffix.lower() not in VIDEO_EXTS:
                continue
            if any(part in IGNORED_SUBDIRS for part in fp.relative_to(br_root).parts[:-1]):
                continue
            norm = str(fp.resolve()).lower()
            if norm in seen_files:
                continue
            seen_files.add(norm)
            vc = vault_by_path.get(norm)
            st = fp.stat()
            summary_txt = str(getattr(vc, "visual_summary", "") or "").strip() if vc else ""
            tags_raw = list(getattr(vc, "tags", []) or []) if vc else []
            subjects_raw = list(getattr(vc, "subjects", []) or []) if vc else []
            all_tags = sorted(set([str(t) for t in tags_raw + subjects_raw if str(t).strip()]))
            thumb_p = getattr(vc, "thumbnail_path", None) if vc else None
            thumb_url = st_mgr.to_media_url(thumb_p) if (thumb_p and Path(thumb_p).is_file()) else None
            has_meta = bool(vc is not None and (summary_txt or all_tags))
            blob_txt = f"{fp.name} {summary_txt} {' '.join(all_tags)}".lower()
            blob_words = set(re.split(r"[^a-z0-9]+", blob_txt))
            raw_dom = str(getattr(vc, "domain_category", "") or "") if vc else ""
            dom_cat = infer_clip_domain_category(blob_words, blob_txt, existing=raw_dom)
            fq_score = int(getattr(vc, "framing_quality_score", 7) or 7) if vc else 7
            unusable_flag, unusable_why = (
                detect_unusable_broll_from_metadata(vc)
                if vc is not None
                else (
                    dom_cat in ("unusable", "business_card_or_text"),
                    "Unusable / visiting card" if dom_cat == "business_card_or_text" else "",
                )
            )
            if (
                vc is not None
                and not getattr(vc, "usable_as_broll", True)
                and getattr(vc, "triage_bucket", "") != "dialogue_clip"
            ):
                unusable_flag = True
                unusable_why = unusable_why or "Marked unusable by AI B-roll quality check"
            items.append(
                {
                    "item_id": _item_id("vault_broll", fp),
                    "category": "vault_broll",
                    "filename": fp.name,
                    "file_path": str(fp.resolve()),
                    "folder_path": str(br_root.resolve()),
                    "media_url": st_mgr.to_media_url(fp),
                    "thumbnail_url": thumb_url,
                    "file_size_mb": round(st.st_size / (1024 * 1024), 2),
                    "duration_sec": float(getattr(vc, "duration_sec", 0.0) or 0.0) if vc else 0.0,
                    "width": int(getattr(vc, "width", 0) or 0) if vc else 0,
                    "height": int(getattr(vc, "height", 0) or 0) if vc else 0,
                    "aspect": (
                        _aspect_ratio_str(int(vc.width), int(vc.height))
                        if (vc and getattr(vc, "width", 0) and getattr(vc, "height", 0))
                        else ""
                    ),
                    "art_style": "",
                    "model": "vault_clip",
                    "prompt": summary_txt,
                    "spoken_transcript": str(getattr(vc, "english_meaning", "") or "").strip() if vc else "",
                    "tags": all_tags,
                    "concept_tags": extract_concept_tags(f"{summary_txt} {' '.join(all_tags)}"),
                    "reference_entity": None,
                    "reuse_count": 0,
                    "created_at": str(
                        getattr(vc, "analyzed_at", "") or datetime.fromtimestamp(st.st_mtime, tz=UTC).isoformat()
                    ),
                    "last_used_at": "",
                    "has_metadata": has_meta,
                    "domain_category": dom_cat,
                    "framing_quality_score": fq_score,
                    "is_unusable_broll": bool(unusable_flag),
                    "unusable_reason": unusable_why,
                }
            )

    items.sort(key=lambda x: str(x.get("created_at") or ""), reverse=True)
    counts = {
        "total": len(items),
        "ai_images": sum(1 for x in items if x["category"] == "ai_image"),
        "ai_videos": sum(1 for x in items if x["category"] == "ai_video"),
        "vault_brolls": sum(1 for x in items if x["category"] == "vault_broll"),
        "missing_metadata": sum(1 for x in items if not x["has_metadata"]),
        "unusable": sum(1 for x in items if x.get("is_unusable_broll")),
    }
    return {
        "folders": {
            "broll_roots": [str(p) for p in roots["broll_roots"]],
            "ai_image_dirs": [str(p) for p in roots["ai_image_dirs"]],
            "ai_video_dirs": [str(p) for p in roots["ai_video_dirs"]],
        },
        "counts": counts,
        "items": items,
    }


def _purge_derived_cache_files(stem: str, cache_dirs: list[Path]) -> int:
    removed = 0
    if not stem:
        return 0
    stem_low = stem.lower()
    # Extract 8-char hex digest suffix if present (e.g. `foo_bar_1a2b3c4d`)
    m_dig = re.search(r"_([0-9a-f]{8,12})$", stem_low)
    dig = m_dig.group(1) if m_dig else ""
    for cdir in cache_dirs:
        if not cdir or not cdir.is_dir():
            continue
        for fp in cdir.iterdir():
            if not fp.is_file():
                continue
            fn_low = fp.name.lower()
            if fn_low.startswith(f"ai_reuse_{stem_low}_") or (dig and dig in fn_low and fn_low.startswith("ai_broll_")):
                try:
                    fp.unlink(missing_ok=True)
                    removed += 1
                except OSError:
                    pass
    return removed


def delete_broll_library_items(
    file_paths: list[str],
    *,
    working_folder: Path | None = None,
    broll_folder: Path | None = None,
    cache_dirs: list[Path] | None = None,
) -> dict[str, Any]:
    """Delete selected B-roll file(s) PLUS all JSON metadata entries, thumbnails, and derived Ken Burns caches."""
    roots = _collect_library_roots(working_folder=working_folder, broll_folder=broll_folder)
    allowed_dirs = roots["broll_roots"] + roots["ai_image_dirs"] + roots["ai_video_dirs"]
    eff_caches = list(cache_dirs or [])
    global_cache = get_settings().storage_path / "stock_cache"
    if global_cache not in eff_caches:
        eff_caches.append(global_cache)

    deleted_files: list[str] = []
    cleaned_metadata = 0
    cleaned_caches = 0
    errors: list[str] = []

    norm_targets: list[Path] = []
    for raw_p in file_paths:
        if not raw_p:
            continue
        fp = Path(raw_p)
        if not _is_under_any(fp, allowed_dirs):
            errors.append(f"Blocked path outside project B-roll folders: {raw_p}")
            continue
        norm_targets.append(fp.resolve())

    # 1. Remove files + derived caches
    deleted_names_by_dir: dict[str, set[str]] = {}
    deleted_full_set: set[str] = set()
    for fp in norm_targets:
        parent_key = str(fp.parent.resolve()).lower()
        deleted_names_by_dir.setdefault(parent_key, set()).add(fp.name)
        deleted_full_set.add(str(fp.resolve()).lower())
        try:
            if fp.is_file():
                fp.unlink()
                deleted_files.append(str(fp))
            cleaned_caches += _purge_derived_cache_files(fp.stem, eff_caches)
        except OSError as exc:
            errors.append(f"Could not delete {fp.name}: {exc}")

    # 2. Clean `_ai_image_prompts.json`
    for img_dir in roots["ai_image_dirs"]:
        if not img_dir.is_dir():
            continue
        rm_names = deleted_names_by_dir.get(str(img_dir.resolve()).lower(), set())
        if not rm_names:
            continue
        with _AI_IMAGE_INDEX_LOCK:
            existing = _load_ai_image_index_locked(img_dir)
            kept = [it for it in existing if str(it.get("image_file") or "") not in rm_names]
            diff = len(existing) - len(kept)
            if diff > 0:
                _write_ai_image_index_locked(img_dir, kept)
                cleaned_metadata += diff

    # 3. Clean `_ai_video_prompts.json`
    for vid_dir in roots["ai_video_dirs"]:
        if not vid_dir.is_dir():
            continue
        rm_names = deleted_names_by_dir.get(str(vid_dir.resolve()).lower(), set())
        if not rm_names:
            continue
        with _AI_VIDEO_INDEX_LOCK:
            existing = _load_ai_video_index_locked(vid_dir)
            kept = [it for it in existing if str(it.get("video_file") or "") not in rm_names]
            diff = len(existing) - len(kept)
            if diff > 0:
                _write_ai_video_index_locked(vid_dir, kept)
                cleaned_metadata += diff

    # 4. Clean `folder_intelligence.json` + generated thumbnails/contact sheets for vault B-rolls
    for br_root in roots["broll_roots"]:
        if not br_root.is_dir():
            continue
        vault_idx = load_folder_vault_index(br_root)
        if not vault_idx:
            continue
        kept_clips = []
        removed_clips = []
        for c in vault_idx.clips:
            c_norm = str(Path(c.file_path).resolve()).lower()
            if c_norm in deleted_full_set:
                removed_clips.append(c)
            else:
                kept_clips.append(c)
        if removed_clips:
            for rc in removed_clips:
                for aux_p in (rc.thumbnail_path, rc.contact_sheet_path):
                    if aux_p:
                        try:
                            Path(aux_p).unlink(missing_ok=True)
                            cleaned_caches += 1
                        except OSError:
                            pass
            vault_idx.clips = kept_clips
            vault_idx.total_clips = len(kept_clips)
            vault_idx.dialogue_count = sum(1 for c in kept_clips if c.triage_bucket == "dialogue_clip")
            vault_idx.pure_broll_count = sum(1 for c in kept_clips if c.triage_bucket == "pure_broll_silent")
            vault_idx.comedy_meme_count = sum(1 for c in kept_clips if c.triage_bucket == "comedy_meme")
            vault_idx.updated_at = datetime.now(UTC).isoformat()
            intel_file = folder_intel_dir(br_root) / "folder_intelligence.json"
            intel_file.write_text(vault_idx.model_dump_json(indent=2), encoding="utf-8")
            cleaned_metadata += len(removed_clips)

    return {
        "deleted_count": len(deleted_files),
        "deleted_files": deleted_files,
        "cleaned_metadata_entries": cleaned_metadata,
        "cleaned_cache_files": cleaned_caches,
        "errors": errors,
    }


def _describe_visual_with_vision(
    jpeg_frames: list[bytes],
    *,
    filename: str,
    media_kind: str,
    company_name: str = "",
    business_vertical: str = "",
    allow_vision: bool = True,
) -> dict[str, Any]:
    """Use Gemini Vision (Flex tier) to create reusable prompt + spoken cues + tags for an existing B-roll."""
    stem_clean = re.sub(r"_[0-9a-f]{6,12}$", "", Path(filename).stem)
    stem_words = re.sub(r"[_\-]+", " ", stem_clean).strip()
    fallback_prompt = stem_words or f"{media_kind} b-roll visual"
    fallback_tags = sorted(set(extract_prompt_content_tokens(f"{fallback_prompt} {company_name} {business_vertical}")))[
        :12
    ]
    fallback = {
        "prompt": fallback_prompt,
        "spoken_transcript": "",
        "tags": fallback_tags,
        "concept_tags": extract_concept_tags(f"{fallback_prompt} {' '.join(fallback_tags)}"),
        "analyzed_with_vision": False,
    }
    if not allow_vision or not jpeg_frames:
        return fallback

    settings = get_settings()
    api_key = settings.gemini_api_key
    if not api_key or api_key == "your_gemini_api_key_here" or settings.ai_provider.lower() == "mock":
        return fallback

    try:
        from google import genai
        from google.genai import types

        client = genai.Client(api_key=api_key)
        ctx = (
            f"Brand/Company: '{company_name}'. Industry: '{business_vertical}'."
            if (company_name or business_vertical)
            else ""
        )
        v_prompt = (
            f"Inspect this existing {media_kind} B-roll asset (filename: '{filename}'). {ctx} "
            "Create rich, reusable indexing metadata so an AI video editor can automatically reuse this exact "
            "B-roll in future videos whenever the speaker mentions matching topics.\n"
            "Return STRICT JSON with keys:\n"
            '- "prompt": concise 1-sentence visual description (10-22 words) of what is clearly shown\n'
            '- "spoken_transcript": short comma-separated natural speech phrases/topics where this B-roll fits '
            '(e.g. "electric scooter showroom, modern EV two-wheeler display, test ride")\n'
            '- "tags": list of 6-12 lowercase descriptive keywords\n'
            "Return ONLY valid JSON."
        )
        parts: list[Any] = [types.Part.from_bytes(data=b, mime_type="image/jpeg") for b in jpeg_frames[:3]]
        parts.append(v_prompt)
        billing_cfg = get_billing_settings()
        cfg_kwargs: dict[str, Any] = {
            "response_mime_type": "application/json",
            "temperature": 0.1,
            "max_output_tokens": 260,
        }
        if billing_cfg.service_tier == "flex":
            cfg_kwargs["service_tier"] = "flex"
        model_name = settings.gemini_model_fast or "gemini-3.8-flash"
        resp = client.models.generate_content(
            model=model_name,
            contents=parts,
            config=types.GenerateContentConfig(**cfg_kwargs),
        )
        raw_txt = (getattr(resp, "text", "") or "{}").strip()
        from app.core.cost_tracker import record_generate_content_usage

        record_generate_content_usage(
            resp,
            model=model_name,
            stage="media_indexer",
            prompt_chars=len(v_prompt),
            output_chars=len(raw_txt),
            image_count=len(jpeg_frames[:3]),
            service_tier=billing_cfg.service_tier,
            note=f"B-roll library Vision metadata ({filename})",
        )
        parsed = json.loads(raw_txt)
        if isinstance(parsed, dict):
            pr_txt = str(parsed.get("prompt") or fallback_prompt).strip()[:220]
            sp_txt = str(parsed.get("spoken_transcript") or "").strip()[:220]
            tags_in = parsed.get("tags") if isinstance(parsed.get("tags"), list) else []
            merged_tags = sorted(set(fallback_tags + [str(t).strip().lower() for t in tags_in if str(t).strip()]))[:16]
            return {
                "prompt": pr_txt,
                "spoken_transcript": sp_txt,
                "tags": merged_tags,
                "concept_tags": extract_concept_tags(f"{pr_txt} {sp_txt} {' '.join(merged_tags)}"),
                "analyzed_with_vision": True,
            }
    except Exception as exc:  # noqa: BLE001
        logger.debug("Vision B-roll metadata backfill fell back for %s: %s", filename, exc)
    return fallback


def _sample_video_jpegs(video_path: Path, max_frames: int = 3) -> list[bytes]:
    import cv2

    frames_out: list[bytes] = []
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return frames_out
    try:
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        positions = (
            [int(total * r) for r in (0.18, 0.5, 0.82)][:max_frames]
            if total >= 6
            else [0]
        )
        for fidx in positions:
            cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, fidx))
            ok, frame = cap.read()
            if not ok or frame is None:
                continue
            h, w = frame.shape[:2]
            if max(h, w) > 720:
                sc = 720.0 / float(max(h, w))
                frame = cv2.resize(frame, (max(2, int(w * sc)), max(2, int(h * sc))))
            ok_enc, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 84])
            if ok_enc:
                frames_out.append(buf.tobytes())
    finally:
        cap.release()
    return frames_out


def index_existing_broll_library(
    *,
    working_folder: Path | None = None,
    broll_folder: Path | None = None,
    project_id: str = "",
    company_name: str = "",
    business_vertical: str = "",
    force_refresh: bool = False,
    allow_vision: bool = True,
    on_progress: ProgressFn | None = None,
) -> dict[str, Any]:
    """Create & enrich reusable metadata for ALL existing AI images, AI videos, and B-roll clips."""

    def _prog(p: float, msg: str) -> None:
        if on_progress:
            on_progress(p, msg)

    roots = _collect_library_roots(working_folder=working_folder, broll_folder=broll_folder)
    indexed_images = 0
    enriched_images = 0
    indexed_videos = 0
    enriched_videos = 0
    indexed_vault = 0

    with api_cost_context(project_id or "broll_library", "broll_library_index"):
        # 1. Backfill & enrich `AI_Generated_Images/`
        _prog(0.08, "Scanning AI_Generated_Images/ for unindexed or incomplete items...")
        for img_dir in roots["ai_image_dirs"]:
            if not img_dir.is_dir():
                continue
            with _AI_IMAGE_INDEX_LOCK:
                existing = _load_ai_image_index_locked(img_dir)
                by_name = {str(e.get("image_file") or ""): dict(e) for e in existing if e.get("image_file")}
            changed = False
            files = [fp for fp in sorted(img_dir.iterdir()) if fp.is_file() and fp.suffix.lower() in _IMAGE_EXTS]
            for i, fp in enumerate(files):
                check_not_cancelled()
                prev = by_name.get(fp.name)
                has_prompt = bool(prev and str(prev.get("prompt") or "").strip())
                has_concepts = bool(prev and isinstance(prev.get("concept_tags"), list) and prev.get("concept_tags"))
                if prev is not None and has_prompt and has_concepts and not force_refresh:
                    continue

                # If entry already has a solid prompt and only needs `concept_tags`/`content_tokens`, enrich at ₹0!
                if prev is not None and has_prompt and not force_refresh:
                    p_txt = str(prev.get("prompt") or "")
                    tr_txt = str(prev.get("spoken_transcript") or "")
                    prev["content_tokens"] = sorted(set(extract_prompt_content_tokens(f"{p_txt} {tr_txt}")))
                    prev["concept_tags"] = extract_concept_tags(f"{p_txt} {tr_txt}")
                    by_name[fp.name] = prev
                    enriched_images += 1
                    changed = True
                    continue

                _prog(
                    round(0.10 + 0.30 * ((i + 1) / float(max(1, len(files)))), 3),
                    f"Creating reusable data for image ({i + 1}/{len(files)}): {fp.name}...",
                )
                jpeg_bytes: list[bytes] = []
                w, h = 0, 0
                try:
                    with Image.open(fp) as im:
                        w, h = im.size
                        rgb = im.convert("RGB")
                        rgb.thumbnail((840, 840), Image.Resampling.LANCZOS)
                        buf = io.BytesIO()
                        rgb.save(buf, format="JPEG", quality=85)
                        jpeg_bytes.append(buf.getvalue())
                except Exception:  # noqa: BLE001
                    pass

                info = _describe_visual_with_vision(
                    jpeg_bytes,
                    filename=fp.name,
                    media_kind="AI image",
                    company_name=company_name,
                    business_vertical=business_vertical,
                    allow_vision=allow_vision,
                )
                now_iso = datetime.now(UTC).isoformat()
                aspect = (prev or {}).get("aspect") or (_aspect_ratio_str(w, h) if (w and h) else "9:16")
                p_txt = info["prompt"]
                sp_txt = (prev or {}).get("spoken_transcript") or info["spoken_transcript"]
                by_name[fp.name] = {
                    "image_file": fp.name,
                    "prompt": p_txt,
                    "enriched_prompt": (prev or {}).get("enriched_prompt") or p_txt,
                    "spoken_transcript": sp_txt,
                    "tags": info["tags"],
                    "content_tokens": sorted(set(extract_prompt_content_tokens(f"{p_txt} {sp_txt}"))),
                    "concept_tags": info["concept_tags"],
                    "aspect": aspect,
                    "art_style": (prev or {}).get("art_style") or "photorealistic",
                    "model": (prev or {}).get("model") or "existing_image",
                    "reference_entity": (prev or {}).get("reference_entity"),
                    "reference_image": (prev or {}).get("reference_image"),
                    "created_at": (prev or {}).get("created_at") or now_iso,
                    "last_used_at": (prev or {}).get("last_used_at") or now_iso,
                    "reuse_count": int((prev or {}).get("reuse_count") or 0),
                }
                indexed_images += 1
                changed = True

            # Prune stale entries for deleted files too
            live_names = {fp.name for fp in files}
            pruned_list = [ent for fn, ent in by_name.items() if fn in live_names]
            if changed or len(pruned_list) != len(existing):
                with _AI_IMAGE_INDEX_LOCK:
                    _write_ai_image_index_locked(img_dir, pruned_list)

        # 2. Backfill & enrich `AI_Generated_Videos/`
        _prog(0.42, "Scanning AI_Generated_Videos/ for unindexed or incomplete videos...")
        for vid_dir in roots["ai_video_dirs"]:
            if not vid_dir.is_dir():
                continue
            with _AI_VIDEO_INDEX_LOCK:
                existing = _load_ai_video_index_locked(vid_dir)
                by_name = {str(e.get("video_file") or ""): dict(e) for e in existing if e.get("video_file")}
            changed = False
            files = [fp for fp in sorted(vid_dir.iterdir()) if fp.is_file() and fp.suffix.lower() in VIDEO_EXTS]
            for i, fp in enumerate(files):
                check_not_cancelled()
                prev = by_name.get(fp.name)
                has_prompt = bool(prev and str(prev.get("prompt") or "").strip())
                has_concepts = bool(prev and isinstance(prev.get("concept_tags"), list) and prev.get("concept_tags"))
                if prev is not None and has_prompt and has_concepts and not force_refresh:
                    continue

                if prev is not None and has_prompt and not force_refresh:
                    p_txt = str(prev.get("prompt") or "")
                    tr_txt = str(prev.get("spoken_transcript") or "")
                    prev["content_tokens"] = sorted(set(extract_prompt_content_tokens(f"{p_txt} {tr_txt}")))
                    prev["concept_tags"] = extract_concept_tags(f"{p_txt} {tr_txt}")
                    by_name[fp.name] = prev
                    enriched_videos += 1
                    changed = True
                    continue

                _prog(
                    round(0.45 + 0.30 * ((i + 1) / float(max(1, len(files)))), 3),
                    f"Creating reusable data for video ({i + 1}/{len(files)}): {fp.name}...",
                )
                v_dur, vw, vh = 4.0, 720, 1280
                try:
                    mi = probe_media(fp)
                    v_dur = float(mi.duration_sec or 4.0)
                    vw = int(mi.width or 720)
                    vh = int(mi.height or 1280)
                except Exception:  # noqa: BLE001
                    pass
                jpegs = _sample_video_jpegs(fp, max_frames=3) if allow_vision else []
                info = _describe_visual_with_vision(
                    jpegs,
                    filename=fp.name,
                    media_kind="moving AI video",
                    company_name=company_name,
                    business_vertical=business_vertical,
                    allow_vision=allow_vision,
                )
                now_iso = datetime.now(UTC).isoformat()
                aspect = (prev or {}).get("aspect") or _aspect_ratio_str(vw, vh)
                p_txt = info["prompt"]
                sp_txt = (prev or {}).get("spoken_transcript") or info["spoken_transcript"]
                by_name[fp.name] = {
                    "video_file": fp.name,
                    "prompt": p_txt,
                    "enriched_prompt": (prev or {}).get("enriched_prompt") or p_txt,
                    "spoken_transcript": sp_txt,
                    "tags": info["tags"],
                    "content_tokens": sorted(set(extract_prompt_content_tokens(f"{p_txt} {sp_txt}"))),
                    "concept_tags": info["concept_tags"],
                    "aspect": aspect,
                    "model": (prev or {}).get("model") or "existing_video",
                    "duration_sec": round(v_dur, 2),
                    "source_image": (prev or {}).get("source_image"),
                    "reference_entity": (prev or {}).get("reference_entity"),
                    "created_at": (prev or {}).get("created_at") or now_iso,
                    "last_used_at": (prev or {}).get("last_used_at") or now_iso,
                    "reuse_count": int((prev or {}).get("reuse_count") or 0),
                }
                indexed_videos += 1
                changed = True

            live_names = {fp.name for fp in files}
            pruned_list = [ent for fn, ent in by_name.items() if fn in live_names]
            if changed or len(pruned_list) != len(existing):
                with _AI_VIDEO_INDEX_LOCK:
                    _write_ai_video_index_locked(vid_dir, pruned_list)

        # 3. Backfill & index any unindexed B-Roll video clips inside the B-Roll folder(s)
        _prog(0.78, "Indexing B-Roll folder clips into searchable Intelligence Vault...")
        for br_root in roots["broll_roots"]:
            if not br_root.is_dir():
                continue
            check_not_cancelled()
            try:
                v_idx = scan_and_index_folder(
                    br_root,
                    category="broll",
                    project_id=project_id,
                    force_refresh=force_refresh,
                )
                indexed_vault += int(v_idx.newly_analyzed_count or 0)
            except Exception as exc:  # noqa: BLE001
                logger.warning("Vault B-roll backfill failed for %s: %s", br_root, exc)

    _prog(1.0, "Existing B-roll data created & ready for reuse!")
    return {
        "indexed_images": indexed_images,
        "enriched_images": enriched_images,
        "indexed_videos": indexed_videos,
        "enriched_videos": enriched_videos,
        "indexed_vault_clips": indexed_vault,
        "total_updated": indexed_images + enriched_images + indexed_videos + enriched_videos + indexed_vault,
    }


def update_broll_library_item_metadata(
    *,
    file_path: str,
    prompt: str,
    spoken_transcript: str = "",
    tags: list[str] | None = None,
    working_folder: Path | None = None,
    broll_folder: Path | None = None,
) -> dict[str, Any]:
    """Allow the user to edit prompt, spoken reuse cues, or tags on a kept B-roll item."""
    roots = _collect_library_roots(working_folder=working_folder, broll_folder=broll_folder)
    allowed_dirs = roots["broll_roots"] + roots["ai_image_dirs"] + roots["ai_video_dirs"]
    fp = Path(file_path).resolve()
    if not fp.is_file() or not _is_under_any(fp, allowed_dirs):
        raise ValueError("B-roll file not found inside project B-roll folders")

    p_clean = re.sub(r"\s+", " ", (prompt or "").strip())[:240]
    sp_clean = re.sub(r"\s+", " ", (spoken_transcript or "").strip())[:240]
    tag_list = sorted({str(t).strip().lower() for t in (tags or []) if str(t).strip()})[:18]
    tokens = sorted(set(extract_prompt_content_tokens(f"{p_clean} {sp_clean} {' '.join(tag_list)}")))
    concepts = extract_concept_tags(f"{p_clean} {sp_clean} {' '.join(tag_list)}")
    now_iso = datetime.now(UTC).isoformat()

    # Case A: AI Image
    if fp.parent.name == _AI_IMAGE_LIBRARY_SUBDIR:
        w, h = _image_dimensions(fp)
        with _AI_IMAGE_INDEX_LOCK:
            items = _load_ai_image_index_locked(fp.parent)
            found = False
            for it in items:
                if it.get("image_file") == fp.name:
                    it["prompt"] = p_clean
                    it["spoken_transcript"] = sp_clean
                    it["tags"] = tag_list
                    it["content_tokens"] = tokens
                    it["concept_tags"] = concepts
                    it["last_used_at"] = now_iso
                    found = True
                    break
            if not found:
                items.append(
                    {
                        "image_file": fp.name,
                        "prompt": p_clean,
                        "enriched_prompt": p_clean,
                        "spoken_transcript": sp_clean,
                        "tags": tag_list,
                        "content_tokens": tokens,
                        "concept_tags": concepts,
                        "aspect": _aspect_ratio_str(w, h) if (w and h) else "9:16",
                        "art_style": "photorealistic",
                        "model": "manual_edit",
                        "reference_entity": None,
                        "reference_image": None,
                        "created_at": now_iso,
                        "last_used_at": now_iso,
                        "reuse_count": 0,
                    }
                )
            _write_ai_image_index_locked(fp.parent, items)
        return {"updated": True, "category": "ai_image", "filename": fp.name}

    # Case B: AI Video
    if fp.parent.name == _AI_VIDEO_LIBRARY_SUBDIR:
        with _AI_VIDEO_INDEX_LOCK:
            items = _load_ai_video_index_locked(fp.parent)
            found = False
            for it in items:
                if it.get("video_file") == fp.name:
                    it["prompt"] = p_clean
                    it["spoken_transcript"] = sp_clean
                    it["tags"] = tag_list
                    it["content_tokens"] = tokens
                    it["concept_tags"] = concepts
                    it["last_used_at"] = now_iso
                    found = True
                    break
            if not found:
                v_dur, vw, vh = 4.0, 720, 1280
                try:
                    mi = probe_media(fp)
                    v_dur = float(mi.duration_sec or 4.0)
                    vw, vh = int(mi.width or 720), int(mi.height or 1280)
                except Exception:  # noqa: BLE001
                    pass
                items.append(
                    {
                        "video_file": fp.name,
                        "prompt": p_clean,
                        "enriched_prompt": p_clean,
                        "spoken_transcript": sp_clean,
                        "tags": tag_list,
                        "content_tokens": tokens,
                        "concept_tags": concepts,
                        "aspect": _aspect_ratio_str(vw, vh),
                        "model": "manual_edit",
                        "duration_sec": round(v_dur, 2),
                        "source_image": None,
                        "reference_entity": None,
                        "created_at": now_iso,
                        "last_used_at": now_iso,
                        "reuse_count": 0,
                    }
                )
            _write_ai_video_index_locked(fp.parent, items)
        return {"updated": True, "category": "ai_video", "filename": fp.name}

    # Case C: Vault B-Roll Clip
    for br_root in roots["broll_roots"]:
        if _is_under_any(fp, [br_root]):
            vault_idx = load_folder_vault_index(br_root)
            if vault_idx:
                norm = str(fp.resolve()).lower()
                for c in vault_idx.clips:
                    if str(Path(c.file_path).resolve()).lower() == norm:
                        c.visual_summary = p_clean
                        c.english_meaning = sp_clean
                        c.tags = tag_list
                        c.usable_as_broll = True
                        vault_idx.updated_at = now_iso
                        intel_file = folder_intel_dir(br_root) / "folder_intelligence.json"
                        intel_file.write_text(vault_idx.model_dump_json(indent=2), encoding="utf-8")
                        return {"updated": True, "category": "vault_broll", "filename": fp.name}
    raise ValueError("Run 'Create Data for Existing B-Rolls' first to initialize vault metadata for this clip.")
