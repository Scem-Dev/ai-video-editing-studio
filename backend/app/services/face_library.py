"""Local ₹0 Face Detection, Clustering, Filename-Based Identity Vault (`Person_Name__Business_Vertical.jpg`),
and Automatic Face-to-B-Roll / Speaker Matching."""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from pydantic import BaseModel, Field

from app.core.storage import sanitize_filename
from app.services.folder_vault import (
    _write_folder_index,
    load_folder_vault_index,
)

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp"}
ProgressFn = Callable[[float, str], None]

_CASCADE: cv2.CascadeClassifier | None = None


def _get_face_cascade() -> cv2.CascadeClassifier:
    global _CASCADE
    if _CASCADE is None:
        xml = Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"
        _CASCADE = cv2.CascadeClassifier(str(xml))
    return _CASCADE


class FaceIdentityEntry(BaseModel):
    face_id: str
    filename: str
    file_path: str
    person_name: str = ""
    business_vertical: str = ""
    is_named: bool = False
    embedding: list[float] = Field(default_factory=list)
    sample_source_clip: str = ""
    matched_clip_paths: list[str] = Field(default_factory=list)
    updated_at: str = Field(default_factory=lambda: datetime.now(UTC).isoformat())

    @property
    def display_label(self) -> str:
        if self.person_name and self.business_vertical:
            return f"{self.person_name} ({self.business_vertical})"
        if self.person_name:
            return self.person_name
        return Path(self.filename).stem


class FaceDirectoryIndex(BaseModel):
    schema_version: str = "1.0"
    faces_folder: str
    updated_at: str = Field(default_factory=lambda: datetime.now(UTC).isoformat())
    faces: list[FaceIdentityEntry] = Field(default_factory=list)


def resolve_faces_folder(
    *,
    explicit_faces_folder: str | Path | None = None,
    working_folder: str | Path | None = None,
    fallback_dir: Path | None = None,
) -> Path:
    """Resolve or auto-create the Faces Directory near the Working Folder (never on C: if working is on D:/E:)."""
    from app.core.drive_resolver import resolve_path_across_drives, safe_is_dir

    if explicit_faces_folder and str(explicit_faces_folder).strip():
        raw_f = str(explicit_faces_folder).strip().strip('"').strip("'")
        p = Path(raw_f)
        if not safe_is_dir(p):
            resolved, remapped, _ = resolve_path_across_drives(raw_f, expect_dir=True)
            if remapped and resolved is not None:
                p = resolved
        p = p.resolve()
        p.mkdir(parents=True, exist_ok=True)
        return p
    if working_folder and str(working_folder).strip():
        raw_w = str(working_folder).strip()
        wf = Path(raw_w)
        if not safe_is_dir(wf):
            resolved_w, remapped_w, _ = resolve_path_across_drives(raw_w, expect_dir=True)
            if remapped_w and resolved_w is not None:
                wf = resolved_w
        wf = wf.resolve()
        # Place `Faces_Directory` right beside the Working Folder (or inside it if Working Folder is a drive root)
        parent = wf.parent if wf.parent != wf else wf
        cand = parent / "Faces_Directory"
        try:
            cand.mkdir(parents=True, exist_ok=True)
            return cand
        except OSError:
            alt = wf / "Faces_Directory"
            alt.mkdir(parents=True, exist_ok=True)
            return alt
    base = (fallback_dir or Path.cwd()).resolve() / "Faces_Directory"
    base.mkdir(parents=True, exist_ok=True)
    return base


def parse_name_and_vertical_from_filename(filename: str) -> tuple[str, str, bool]:
    """Parse `Person_Name__Business_Vertical.jpg` or `Person Name - Vertical.jpg` into (name, vertical, is_named)."""
    stem = Path(filename).stem.strip()
    if re.match(r"^(unlabeled_face|face|unknown_face)[_\-\s]*\d+$", stem, re.IGNORECASE):
        return "", "", False
    if "__" in stem:
        parts = [p.strip() for p in stem.split("__", 1)]
        name = parts[0].replace("_", " ").strip()
        vert = parts[1].replace("_", " ").strip() if len(parts) > 1 else ""
        return name, vert, bool(name)
    if " - " in stem:
        parts = [p.strip() for p in stem.split(" - ", 1)]
        return parts[0].replace("_", " ").strip(), parts[1].replace("_", " ").strip(), bool(parts[0])
    clean = stem.replace("_", " ").strip()
    return clean, "", bool(clean)


def build_face_filename(person_name: str, business_vertical: str, ext: str = ".jpg") -> str:
    """Build clean filesystem-safe `<Person_Name>__<Business_Vertical>.jpg` filename."""
    clean_n = sanitize_filename(person_name.strip()).replace(" ", "_")
    clean_v = sanitize_filename(business_vertical.strip()).replace(" ", "_")
    if clean_n and clean_v:
        return f"{clean_n}__{clean_v}{ext}"
    if clean_n:
        return f"{clean_n}{ext}"
    return f"Unlabeled_Face{ext}"


def compute_face_embedding(face_bgr: np.ndarray) -> list[float]:
    """Compute a fast, lighting-tolerant L2-normalized local face descriptor (CLAHE grid + HSV histogram)."""
    if face_bgr is None or face_bgr.size == 0:
        return []
    resized = cv2.resize(face_bgr, (96, 96), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4))
    eq = clahe.apply(gray)
    # 12x12 structural brightness grid (144 dims, centered + normalized)
    grid = cv2.resize(eq, (12, 12), interpolation=cv2.INTER_AREA).astype(np.float32).flatten()
    grid = grid - float(np.mean(grid))
    g_norm = float(np.linalg.norm(grid))
    if g_norm > 1e-6:
        grid = grid / g_norm

    # Center-crop HSV color/skin-tone histogram (24 dims)
    center = resized[16:80, 16:80]
    hsv = cv2.cvtColor(center, cv2.COLOR_BGR2HSV)
    hist_h = cv2.calcHist([hsv], [0], None, [12], [0, 180]).flatten().astype(np.float32)
    hist_s = cv2.calcHist([hsv], [1], None, [12], [0, 256]).flatten().astype(np.float32)
    h_vec = np.concatenate([hist_h, hist_s])
    h_norm = float(np.linalg.norm(h_vec))
    if h_norm > 1e-6:
        h_vec = (h_vec / h_norm) * 0.45

    combined = np.concatenate([grid, h_vec])
    c_norm = float(np.linalg.norm(combined))
    if c_norm > 1e-6:
        combined = combined / c_norm
    return [round(float(v), 5) for v in combined]


def cosine_similarity(a: list[float], b: list[float]) -> float:
    if not a or not b or len(a) != len(b):
        return 0.0
    va = np.asarray(a, dtype=np.float32)
    vb = np.asarray(b, dtype=np.float32)
    denom = float(np.linalg.norm(va) * np.linalg.norm(vb))
    if denom <= 1e-6:
        return 0.0
    return float(np.dot(va, vb) / denom)


def detect_faces_in_frame(frame_bgr: np.ndarray, *, min_face_px: int = 44) -> list[tuple[np.ndarray, float]]:
    """Detect faces via bundled `face_detection_yunet_2023mar.onnx` (Haar fallback); returns `(crop_bgr, sharpness)`."""
    if frame_bgr is None or frame_bgr.size == 0:
        return []
    h, w = frame_bgr.shape[:2]

    # 1. Primary: fast bundled MIT YuNet ONNX neural face detector (handles angles, glasses & hall lighting!)
    from app.services.visual_analysis import detect_faces_and_eyes_yunet

    yunet_hits = detect_faces_and_eyes_yunet(frame_bgr, max_det_dim=640, min_face_px=max(24, min_face_px))
    boxes_orig: list[tuple[int, int, int, int]] = [item["box"] for item in yunet_hits]

    # 2. Emergency fallback: OpenCV Haar cascade only if YuNet ONNX is unavailable
    if not boxes_orig and not yunet_hits:
        from app.services.visual_analysis import _YUNET_MODEL_PATH

        if not _YUNET_MODEL_PATH.is_file():
            scale = 1.0
            work = frame_bgr
            if max(h, w) > 960:
                scale = 960.0 / float(max(h, w))
                work = cv2.resize(frame_bgr, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
            gray = cv2.equalizeHist(cv2.cvtColor(work, cv2.COLOR_BGR2GRAY))
            cascade = _get_face_cascade()
            if not cascade.empty():
                raw_boxes = cascade.detectMultiScale(
                    gray,
                    scaleFactor=1.12,
                    minNeighbors=5,
                    minSize=(min_face_px, min_face_px),
                )
                for bx, by, bw, bh in raw_boxes:
                    boxes_orig.append((int(bx / scale), int(by / scale), int(bw / scale), int(bh / scale)))

    out: list[tuple[np.ndarray, float]] = []
    for ox, oy, ow, oh in boxes_orig:
        # Generous portrait padding around detected face so saved headshot looks great!
        pad_x = int(ow * 0.30)
        pad_top = int(oh * 0.40)
        pad_bot = int(oh * 0.28)
        x1 = max(0, ox - pad_x)
        y1 = max(0, oy - pad_top)
        x2 = min(w, ox + ow + pad_x)
        y2 = min(h, oy + oh + pad_bot)
        crop = frame_bgr[y1:y2, x1:x2]
        if crop.size == 0:
            continue
        sharp = float(cv2.Laplacian(cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var())
        out.append((crop, sharp))
    return out


def _index_file(faces_folder: Path) -> Path:
    return faces_folder / "faces_index.json"


def load_face_directory(faces_folder: str | Path) -> FaceDirectoryIndex:
    from app.core.drive_resolver import (
        resolve_path_across_drives,
        rewrite_paths_in_json_obj,
        safe_is_dir,
        split_windows_drive,
    )

    root = Path(faces_folder)
    if not safe_is_dir(root):
        resolved, remapped, _ = resolve_path_across_drives(root, expect_dir=True)
        if remapped and resolved is not None:
            root = resolved
    root = root.resolve()
    root.mkdir(parents=True, exist_ok=True)
    idx_p = _index_file(root)
    if idx_p.is_file():
        try:
            raw_data = json.loads(idx_p.read_text(encoding="utf-8"))
            stored_root = str(raw_data.get("faces_folder") or "").strip() if isinstance(raw_data, dict) else ""
            if stored_root and stored_root.rstrip("\\/").lower() != str(root).rstrip("\\/").lower():
                replacements: list[tuple[str, str]] = [(stored_root, str(root))]
                old_sp = split_windows_drive(stored_root)
                new_sp = split_windows_drive(str(root))
                if old_sp and new_sp and old_sp[0] != new_sp[0] and old_sp[1].lower() == new_sp[1].lower():
                    replacements.append((old_sp[0], new_sp[0]))
                raw_data, changed = rewrite_paths_in_json_obj(raw_data, replacements)
                idx_obj = FaceDirectoryIndex.model_validate(raw_data)
                if changed:
                    try:
                        save_face_directory(idx_obj)
                    except OSError:
                        pass
                return idx_obj
            return FaceDirectoryIndex.model_validate(raw_data)
        except Exception:  # noqa: BLE001
            pass
    return FaceDirectoryIndex(faces_folder=str(root), faces=[])


def save_face_directory(index: FaceDirectoryIndex) -> None:
    root = Path(index.faces_folder).resolve()
    root.mkdir(parents=True, exist_ok=True)
    index.updated_at = datetime.now(UTC).isoformat()
    _index_file(root).write_text(
        json.dumps(index.model_dump(mode="json"), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def sync_faces_folder_from_disk(faces_folder: str | Path) -> FaceDirectoryIndex:
    """Reconcile `faces_index.json` with actual `.jpg`/`.png` files in `faces_folder` (picks up Explorer renames!)."""
    root = Path(faces_folder).resolve()
    root.mkdir(parents=True, exist_ok=True)
    idx = load_face_directory(root)
    by_name = {f.filename.lower(): f for f in idx.faces}
    synced: list[FaceIdentityEntry] = []

    for img_p in sorted(p for p in root.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS):
        existing = by_name.get(img_p.name.lower())
        p_name, b_vert, is_named = parse_name_and_vertical_from_filename(img_p.name)
        emb = existing.embedding if (existing and existing.embedding) else []
        if not emb:
            bgr = cv2.imread(str(img_p))
            if bgr is not None:
                emb = compute_face_embedding(bgr)
        fid = (
            existing.face_id
            if existing
            else f"face_{hashlib.sha1(img_p.name.lower().encode('utf-8')).hexdigest()[:10]}"
        )
        synced.append(
            FaceIdentityEntry(
                face_id=fid,
                filename=img_p.name,
                file_path=str(img_p),
                person_name=p_name or (existing.person_name if existing else ""),
                business_vertical=b_vert or (existing.business_vertical if existing else ""),
                is_named=bool(p_name or (existing and existing.is_named)),
                embedding=emb,
                sample_source_clip=existing.sample_source_clip if existing else "",
                matched_clip_paths=existing.matched_clip_paths if existing else [],
            )
        )

    out = FaceDirectoryIndex(faces_folder=str(root), faces=synced)
    save_face_directory(out)
    return out


def _sample_video_frames_for_faces(video_path: Path, max_frames: int = 8) -> list[np.ndarray]:
    frames: list[np.ndarray] = []
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return frames
    try:
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        if total <= 0:
            ok, fr = cap.read()
            if ok and fr is not None:
                frames.append(fr)
            return frames
        step = max(1, total // max(1, max_frames))
        for idx in range(0, total, step):
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ok, fr = cap.read()
            if ok and fr is not None:
                frames.append(fr)
            if len(frames) >= max_frames:
                break
    finally:
        cap.release()
    return frames


def scan_and_catalog_faces(
    *,
    faces_folder: str | Path,
    working_folder: str | Path | None = None,
    broll_folder: str | Path | None = None,
    extra_video_paths: list[Path] | None = None,
    similarity_threshold: float = 0.78,
    on_progress: ProgressFn | None = None,
) -> dict[str, Any]:
    """Detect distinct faces across Working & B-Roll clips, save portraits into `faces_folder`, and tag all clips!"""
    root = Path(faces_folder).resolve()
    root.mkdir(parents=True, exist_ok=True)
    idx = sync_faces_folder_from_disk(root)
    known_faces = list(idx.faces)

    # Collect clips to scan from Working Folder, Shared B-Roll Folder, and any explicitly linked assets
    clip_targets: list[tuple[Path, list[Path]]] = []
    seen_clip_paths: set[str] = set()

    for f_path in (working_folder, broll_folder):
        if not f_path:
            continue
        v_idx = load_folder_vault_index(f_path)
        if v_idx:
            for c in v_idx.clips:
                cp = Path(c.file_path)
                if not cp.is_file():
                    continue
                key = str(cp.resolve()).lower()
                if key in seen_clip_paths:
                    continue
                seen_clip_paths.add(key)
                kf_paths = [
                    Path(sc.keyframe_path) for sc in c.scenes if sc.keyframe_path and Path(sc.keyframe_path).is_file()
                ]
                if not kf_paths and c.thumbnail_path and Path(c.thumbnail_path).is_file():
                    kf_paths = [Path(c.thumbnail_path)]
                clip_targets.append((cp, kf_paths))

    for ep in extra_video_paths or []:
        if ep.is_file():
            key = str(ep.resolve()).lower()
            if key not in seen_clip_paths:
                seen_clip_paths.add(key)
                clip_targets.append((ep, []))

    new_faces_saved = 0
    clip_to_face_ids: dict[str, set[str]] = {}
    total_clips = max(1, len(clip_targets))

    for c_idx, (clip_path, kf_paths) in enumerate(clip_targets):
        if on_progress:
            on_progress(
                round(0.10 + 0.72 * (c_idx / float(total_clips)), 3),
                f"Detecting faces ({c_idx + 1}/{len(clip_targets)}): {clip_path.name}...",
            )
        frames: list[np.ndarray] = []
        for kfp in kf_paths[:8]:
            img = cv2.imread(str(kfp))
            if img is not None:
                frames.append(img)
        if not frames:
            frames = _sample_video_frames_for_faces(clip_path, max_frames=6)

        norm_clip = str(clip_path.resolve())
        matched_ids: set[str] = set()
        for fr in frames:
            for crop_bgr, _sharp in detect_faces_in_frame(fr):
                emb = compute_face_embedding(crop_bgr)
                if not emb:
                    continue
                best_sim = -1.0
                best_face: FaceIdentityEntry | None = None
                for kf in known_faces:
                    sim = cosine_similarity(emb, kf.embedding)
                    if sim > best_sim:
                        best_sim = sim
                        best_face = kf

                if best_face is not None and best_sim >= similarity_threshold:
                    matched_ids.add(best_face.face_id)
                else:
                    # Brand-new person -> save clean 240x240 portrait JPEG inside Faces Folder!
                    next_num = len(known_faces) + 1
                    fname = f"Unlabeled_Face_{next_num:02d}.jpg"
                    while (root / fname).exists():
                        next_num += 1
                        fname = f"Unlabeled_Face_{next_num:02d}.jpg"
                    dest = root / fname
                    portrait = cv2.resize(crop_bgr, (240, 240), interpolation=cv2.INTER_AREA)
                    cv2.imwrite(str(dest), portrait, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
                    fid = f"face_{hashlib.sha1(f'{fname}_{datetime.now(UTC).isoformat()}'.encode()).hexdigest()[:10]}"
                    entry = FaceIdentityEntry(
                        face_id=fid,
                        filename=fname,
                        file_path=str(dest),
                        person_name="",
                        business_vertical="",
                        is_named=False,
                        embedding=emb,
                        sample_source_clip=clip_path.name,
                        matched_clip_paths=[norm_clip],
                    )
                    known_faces.append(entry)
                    matched_ids.add(fid)
                    new_faces_saved += 1

        if matched_ids:
            clip_to_face_ids[norm_clip.lower()] = matched_ids
            for kf in known_faces:
                if kf.face_id in matched_ids and norm_clip not in kf.matched_clip_paths:
                    kf.matched_clip_paths.append(norm_clip)

    updated_dir = FaceDirectoryIndex(faces_folder=str(root), faces=known_faces)
    save_face_directory(updated_dir)

    if on_progress:
        on_progress(0.88, "Linking detected speakers & faces to Working & B-Roll indexes...")

    tagged_count = tag_folder_clips_with_faces(
        updated_dir,
        working_folder=working_folder,
        broll_folder=broll_folder,
        clip_to_face_ids=clip_to_face_ids,
    )

    if on_progress:
        on_progress(
            1.0, f"Detected {len(known_faces)} face(s) ({new_faces_saved} new) & tagged {tagged_count} clip(s)."
        )

    return {
        "faces_folder": str(root),
        "total_faces": len(known_faces),
        "new_faces_saved": new_faces_saved,
        "named_faces": sum(1 for f in known_faces if f.is_named),
        "tagged_clips": tagged_count,
    }


def tag_folder_clips_with_faces(
    face_dir: FaceDirectoryIndex,
    *,
    working_folder: str | Path | None = None,
    broll_folder: str | Path | None = None,
    clip_to_face_ids: dict[str, set[str]] | None = None,
) -> int:
    """Write matched face IDs & `Person Name (Business Vertical)` labels into Working & B-Roll `folder_index.json`."""
    by_id = {f.face_id: f for f in face_dir.faces}
    # Build reverse map from matched_clip_paths as well so renaming a face immediately updates all clip indexes!
    clip_map: dict[str, set[str]] = {}
    for f in face_dir.faces:
        for cp in f.matched_clip_paths:
            clip_map.setdefault(str(Path(cp).resolve()).lower(), set()).add(f.face_id)
    if clip_to_face_ids:
        for k, fids in clip_to_face_ids.items():
            clip_map.setdefault(k, set()).update(fids)

    tagged_total = 0
    for folder_p in (working_folder, broll_folder):
        if not folder_p:
            continue
        v_idx = load_folder_vault_index(folder_p)
        if not v_idx:
            continue
        changed = False
        new_clips = []
        for clip in v_idx.clips:
            norm_k = str(Path(clip.file_path).resolve()).lower()
            fids = sorted(clip_map.get(norm_k, set()))
            if fids:
                labels = [by_id[fid].display_label for fid in fids if fid in by_id]
                new_tags = list(
                    dict.fromkeys(
                        [
                            *clip.tags,
                            *(
                                by_id[fid].person_name.lower()
                                for fid in fids
                                if fid in by_id and by_id[fid].person_name
                            ),
                            *(
                                by_id[fid].business_vertical.lower()
                                for fid in fids
                                if fid in by_id and by_id[fid].business_vertical
                            ),
                        ]
                    )
                )[:20]
                clip = clip.model_copy(update={"detected_face_ids": fids, "detected_people": labels, "tags": new_tags})
                changed = True
                tagged_total += 1
            new_clips.append(clip)
        if changed:
            updated_v = v_idx.model_copy(update={"clips": new_clips})
            _write_folder_index(updated_v, Path(v_idx.intel_dir))
    return tagged_total


def rename_face_identity(
    faces_folder: str | Path,
    face_id: str,
    *,
    person_name: str,
    business_vertical: str,
    working_folder: str | Path | None = None,
    broll_folder: str | Path | None = None,
) -> FaceIdentityEntry:
    """Rename a detected face on disk to `<Person_Name>__<Business_Vertical>.jpg` and refresh all clip tags!"""
    root = Path(faces_folder).resolve()
    idx = sync_faces_folder_from_disk(root)
    target_pos = next((i for i, f in enumerate(idx.faces) if f.face_id == face_id), None)
    if target_pos is None:
        raise FileNotFoundError(f"Face '{face_id}' not found in {root}")

    cur = idx.faces[target_pos]
    old_path = Path(cur.file_path)
    ext = old_path.suffix.lower() if old_path.suffix else ".jpg"
    desired_name = build_face_filename(person_name, business_vertical, ext=ext)
    new_path = root / desired_name
    if new_path.resolve() != old_path.resolve() and new_path.exists():
        stem = new_path.stem
        counter = 2
        while (root / f"{stem}_{counter}{ext}").exists():
            counter += 1
        new_path = root / f"{stem}_{counter}{ext}"

    if old_path.is_file() and new_path.resolve() != old_path.resolve():
        old_path.rename(new_path)

    updated_entry = cur.model_copy(
        update={
            "filename": new_path.name,
            "file_path": str(new_path),
            "person_name": person_name.strip(),
            "business_vertical": business_vertical.strip(),
            "is_named": bool(person_name.strip()),
            "updated_at": datetime.now(UTC).isoformat(),
        }
    )
    idx.faces[target_pos] = updated_entry
    save_face_directory(idx)
    tag_folder_clips_with_faces(idx, working_folder=working_folder, broll_folder=broll_folder)
    return updated_entry


def delete_face_identity(faces_folder: str | Path, face_id: str) -> bool:
    root = Path(faces_folder).resolve()
    idx = sync_faces_folder_from_disk(root)
    kept: list[FaceIdentityEntry] = []
    removed = False
    for f in idx.faces:
        if f.face_id == face_id:
            p = Path(f.file_path)
            if p.is_file():
                p.unlink(missing_ok=True)
            removed = True
        else:
            kept.append(f)
    if removed:
        idx.faces = kept
        save_face_directory(idx)
    return removed


def identify_speakers_in_video(
    video_path: Path,
    faces_folder: str | Path | None,
    *,
    similarity_threshold: float = 0.76,
) -> list[FaceIdentityEntry]:
    """Identify which known people from `faces_folder` appear on screen in `video_path` (e.g., stitched A-roll)."""
    if not faces_folder or not video_path.is_file():
        return []
    root = Path(faces_folder)
    if not root.is_dir():
        return []
    idx = sync_faces_folder_from_disk(root)
    if not idx.faces:
        return []

    frames = _sample_video_frames_for_faces(video_path, max_frames=6)
    matched: dict[str, tuple[float, FaceIdentityEntry]] = {}
    for fr in frames:
        for crop_bgr, _sharp in detect_faces_in_frame(fr):
            emb = compute_face_embedding(crop_bgr)
            if not emb:
                continue
            for kf in idx.faces:
                sim = cosine_similarity(emb, kf.embedding)
                if sim >= similarity_threshold:
                    prev = matched.get(kf.face_id)
                    if prev is None or sim > prev[0]:
                        matched[kf.face_id] = (sim, kf)
    ordered = sorted(matched.values(), key=lambda pair: pair[0], reverse=True)
    return [entry for _, entry in ordered]
