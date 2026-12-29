"""External drive detection, drive-letter remapping, and portable project discovery.

Handles the common Windows external hard disk scenario where a USB / external drive
mounted as e.g. `H:` when a project was created later mounts as `E:`, `F:`, or `G:`.
Remaps Project folders, MediaAssets, ArtifactVersions, in-workspace JSON artifacts,
checkpoints, folder vaults, face libraries, and brand profiles automatically.
"""

from __future__ import annotations

import ctypes
import json
import os
import re
import sys
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.db.models import ArtifactVersion, Job, MediaAsset, Project

PROJECT_MANIFEST_FILENAME = "project_manifest.json"

_DRIVE_RE = re.compile(r"^([A-Za-z]:)(?:[\\/]+(.*))?$")

_SKIP_SCAN_DIRS = {
    "$recycle.bin",
    "system volume information",
    "windows",
    "program files",
    "program files (x86)",
    "programdata",
    "appdata",
    "node_modules",
    ".git",
    ".venv",
    "__pycache__",
    "recovery",
    "msocache",
    "perflogs",
}

_DRIVE_TYPE_NAMES = {
    2: "removable",
    3: "fixed",
    4: "remote",
    5: "cdrom",
    6: "ramdisk",
}


@dataclass(frozen=True)
class DriveMount:
    """Represents a currently mounted filesystem root / Windows drive."""

    drive_letter: str  # e.g. "E:" (uppercase, no trailing slash)
    root_path: Path  # e.g. Path("E:\\") in production, or a virtual root in tests
    volume_serial: str | None = None  # e.g. "1A2B-3C4D"
    volume_label: str | None = None
    drive_type: str = "fixed"  # removable | fixed | remote | ramdisk | unknown
    is_system_drive: bool = False


def normalize_drive_letter(drive: str) -> str:
    d = drive.strip().rstrip("\\/").upper()
    if len(d) == 1 and d.isalpha():
        return f"{d}:"
    return d


def split_windows_drive(path_str: str | Path | None) -> tuple[str, str] | None:
    """Split `'H:\\tiral\\Expo\\clip.mp4'` into `('H:', 'tiral/Expo/clip.mp4')` (POSIX-ish rel path)."""
    if not path_str:
        return None
    raw = str(path_str).strip()
    m = _DRIVE_RE.match(raw)
    if not m:
        return None
    drive = m.group(1).upper()
    rest = (m.group(2) or "").replace("\\", "/").lstrip("/")
    return drive, rest


def _mount_path_for_relative(mount: DriveMount, rel_posix: str) -> Path:
    if not rel_posix:
        return mount.root_path
    parts = [p for p in rel_posix.split("/") if p]
    return mount.root_path.joinpath(*parts)


def _format_volume_serial(serial_int: int) -> str:
    hi = (serial_int >> 16) & 0xFFFF
    lo = serial_int & 0xFFFF
    return f"{hi:04X}-{lo:04X}"


def list_mounted_drives() -> list[DriveMount]:
    """Enumerate currently mounted drives with volume serial numbers & labels (Windows-safe, no popups)."""
    if sys.platform != "win32":
        return []

    kernel32 = ctypes.windll.kernel32  # type: ignore[attr-defined]
    # Prevent Windows from showing "Insert a disk into drive X:" modal dialogs for empty card readers
    SEM_FAILCRITICALERRORS = 0x0001
    SEM_NOOPENFILEERRORBOX = 0x8000
    old_mode = ctypes.c_uint(0)
    has_thread_mode = hasattr(kernel32, "SetThreadErrorMode")
    if has_thread_mode:
        kernel32.SetThreadErrorMode(SEM_FAILCRITICALERRORS | SEM_NOOPENFILEERRORBOX, ctypes.byref(old_mode))

    sys_drive = normalize_drive_letter(os.environ.get("SystemDrive", "C:"))
    mounts: list[DriveMount] = []
    try:
        bitmask = int(kernel32.GetLogicalDrives())
        for idx in range(26):
            if not (bitmask & (1 << idx)):
                continue
            letter = f"{chr(ord('A') + idx)}:"
            root_str = f"{letter}\\"
            dtype_code = int(kernel32.GetDriveTypeW(root_str))
            if dtype_code in (0, 1, 5):  # unknown, no root dir, or CD-ROM
                continue
            drive_type = _DRIVE_TYPE_NAMES.get(dtype_code, "unknown")

            vol_name_buf = ctypes.create_unicode_buffer(261)
            fs_name_buf = ctypes.create_unicode_buffer(261)
            serial_num = ctypes.c_uint32(0)
            max_comp_len = ctypes.c_uint32(0)
            fs_flags = ctypes.c_uint32(0)

            ok = kernel32.GetVolumeInformationW(
                root_str,
                vol_name_buf,
                len(vol_name_buf),
                ctypes.byref(serial_num),
                ctypes.byref(max_comp_len),
                ctypes.byref(fs_flags),
                fs_name_buf,
                len(fs_name_buf),
            )
            if not ok:
                # Drive letter exists but media is not ready / inaccessible
                continue

            label = vol_name_buf.value.strip() or None
            serial_hex = _format_volume_serial(int(serial_num.value)) if serial_num.value else None
            mounts.append(
                DriveMount(
                    drive_letter=letter,
                    root_path=Path(root_str),
                    volume_serial=serial_hex,
                    volume_label=label,
                    drive_type=drive_type,
                    is_system_drive=(letter == sys_drive),
                )
            )
    finally:
        if has_thread_mode:
            kernel32.SetThreadErrorMode(old_mode.value, None)

    return mounts


def get_volume_identity(
    path: str | Path | None,
    *,
    mounts: list[DriveMount] | None = None,
) -> DriveMount | None:
    """Return the `DriveMount` owning `path` (by matching `root_path` or Windows drive letter)."""
    if not path:
        return None
    active_mounts = mounts if mounts is not None else list_mounted_drives()
    if not active_mounts:
        return None

    p_obj = Path(path)
    p_str = str(p_obj)
    # 1. Exact root_path prefix match (supports virtual roots in tests as well as real Windows drives)
    best_match: DriveMount | None = None
    best_len = -1
    for m in active_mounts:
        try:
            r_str = str(m.root_path.resolve())
            p_res = str(p_obj.resolve())
            if p_res.lower() == r_str.lower() or p_res.lower().startswith(r_str.rstrip("\\/").lower() + os.sep):
                if len(r_str) > best_len:
                    best_match = m
                    best_len = len(r_str)
        except OSError:
            continue
    if best_match is not None:
        return best_match

    # 2. Match by Windows drive letter
    split = split_windows_drive(p_str)
    if split:
        drive_letter, _ = split
        for m in active_mounts:
            if m.drive_letter.upper() == drive_letter:
                return m
    return None


def safe_is_dir(path: Path) -> bool:
    try:
        return path.is_dir()
    except OSError:
        return False


def safe_is_file(path: Path) -> bool:
    try:
        return path.is_file()
    except OSError:
        return False


def safe_exists(path: Path) -> bool:
    try:
        return path.exists()
    except OSError:
        return False


def _matches_kind(cand: Path, expect_dir: bool | None) -> bool:
    if expect_dir is True:
        return safe_is_dir(cand)
    if expect_dir is False:
        return safe_is_file(cand)
    return safe_exists(cand)


def _order_candidate_mounts(
    active_mounts: list[DriveMount],
    *,
    preferred_volume_serial: str | None = None,
) -> list[DriveMount]:
    pref = (preferred_volume_serial or "").strip().upper()

    def _rank(m: DriveMount) -> tuple[int, int, str]:
        serial_hit = 0 if (pref and (m.volume_serial or "").upper() == pref) else 1
        # Prefer removable / non-system fixed drives over C: system drive
        if m.drive_type == "removable":
            type_rank = 0
        elif not m.is_system_drive and m.drive_type == "fixed":
            type_rank = 1
        elif not m.is_system_drive:
            type_rank = 2
        else:
            type_rank = 3
        return (serial_hit, type_rank, m.drive_letter)

    return sorted(active_mounts, key=_rank)


def _split_against_mount_or_drive(
    stored_path: str | Path,
    mounts: list[DriveMount],
) -> tuple[str, str] | None:
    """Extract `(old_prefix, rel_posix)` from either a Windows drive path or a virtual mount path."""
    p_str = str(stored_path).strip()
    split = split_windows_drive(p_str)
    if split is not None:
        return split
    # Fallback for POSIX / virtual-root paths in cross-platform tests
    for m in mounts:
        r_str = str(m.root_path).rstrip("\\/")
        if p_str.startswith(r_str + os.sep) or p_str.startswith(r_str + "/"):
            rel = p_str[len(r_str) + 1 :].replace("\\", "/").lstrip("/")
            return m.drive_letter, rel
    return None


def resolve_path_across_drives(
    stored_path: str | Path | None,
    *,
    expect_dir: bool | None = None,
    preferred_volume_serial: str | None = None,
    mounts: list[DriveMount] | None = None,
) -> tuple[Path | None, bool, DriveMount | None]:
    """Resolve `stored_path` directly or by probing mounted drives when an external drive letter changed.

    Returns `(resolved_path, was_remapped, matched_mount)`.
    """
    if not stored_path:
        return None, False, None

    raw_str = str(stored_path).strip()
    if not raw_str:
        return None, False, None

    direct = Path(raw_str)
    active_mounts = mounts if mounts is not None else list_mounted_drives()
    if _matches_kind(direct, expect_dir):
        return direct, False, get_volume_identity(direct, mounts=active_mounts)

    if not active_mounts:
        return None, False, None

    split = _split_against_mount_or_drive(raw_str, active_mounts)
    if not split:
        return None, False, None
    _old_drive, rel_posix = split
    if not rel_posix:
        return None, False, None

    for mount in _order_candidate_mounts(active_mounts, preferred_volume_serial=preferred_volume_serial):
        cand = _mount_path_for_relative(mount, rel_posix)
        if _matches_kind(cand, expect_dir):
            return cand, True, mount

    return None, False, None


def is_drive_root_available(path: str | Path | None, *, mounts: list[DriveMount] | None = None) -> bool:
    """Return True if the drive/root containing `path` is currently mounted and accessible."""
    if not path:
        return False
    p = Path(path)
    try:
        if p.exists():
            return True
    except OSError:
        return False
    split = split_windows_drive(str(p))
    if split:
        drive_letter, _ = split
        if mounts is not None:
            for m in mounts:
                if m.drive_letter.upper() == drive_letter:
                    return m.root_path.exists()
            return False
        try:
            return Path(f"{drive_letter}\\").exists()
        except OSError:
            return False
    # Check ancestor existence for non-drive paths
    probe = p
    while probe.parent != probe:
        if safe_exists(probe):
            return True
        probe = probe.parent
    return safe_exists(probe)


def _make_drive_regex(old_drive: str) -> re.Pattern[str]:
    letter = normalize_drive_letter(old_drive).rstrip(":")
    return re.compile(rf"(?<![A-Za-z0-9_]){re.escape(letter)}:(?=[\\/])", re.IGNORECASE)


def rewrite_drive_in_string(text: str, old_prefix: str, new_prefix: str) -> str:
    """Rewrite a Windows drive letter (`H:` -> `E:`) or full folder prefix inside a path/text string."""
    if not text or not old_prefix or not new_prefix:
        return text
    if old_prefix.lower() == new_prefix.lower():
        return text

    # Case 1: Pure drive-letter replacement ("H:" -> "E:")
    if re.fullmatch(r"[A-Za-z]:", old_prefix.strip()) and re.fullmatch(r"[A-Za-z]:", new_prefix.strip()):
        pat = _make_drive_regex(old_prefix)
        target = normalize_drive_letter(new_prefix)
        return pat.sub(target, text)

    # Case 2: Full path prefix replacement (also supports virtual mount paths like `tmp_path/drive_E`)
    old_clean = old_prefix.rstrip("\\/")
    new_clean = new_prefix.rstrip("\\/")
    is_drive_only = bool(re.fullmatch(r"[A-Za-z]:", old_clean))
    out = text
    variants = [
        (old_clean, new_clean),
        (old_clean.replace("\\", "/"), new_clean.replace("\\", "/")),
        (old_clean.replace("/", "\\"), new_clean.replace("/", "\\")),
    ]
    seen: set[tuple[str, str]] = set()
    for src_v, dst_v in variants:
        if (src_v, dst_v) in seen or not src_v or src_v == dst_v:
            continue
        seen.add((src_v, dst_v))
        prefix_guard = r"(?<![A-Za-z0-9_])" if is_drive_only else ""
        suffix_guard = r"(?=[\\/])" if is_drive_only else r"(?=$|[\\/])"
        pat = re.compile(prefix_guard + re.escape(src_v) + suffix_guard, re.IGNORECASE)
        out = pat.sub(lambda _m, rep=dst_v: rep, out)
    return out


def rewrite_paths_in_json_obj(obj: Any, replacements: list[tuple[str, str]]) -> tuple[Any, bool]:
    """Recursively rewrite path prefixes inside any parsed JSON value. Returns `(new_obj, changed)`."""
    if not replacements:
        return obj, False
    if isinstance(obj, str):
        updated = obj
        for old_p, new_p in replacements:
            updated = rewrite_drive_in_string(updated, old_p, new_p)
        return updated, (updated != obj)
    if isinstance(obj, list):
        changed = False
        new_list = []
        for item in obj:
            ni, ch = rewrite_paths_in_json_obj(item, replacements)
            if ch:
                changed = True
            new_list.append(ni)
        return (new_list if changed else obj), changed
    if isinstance(obj, dict):
        changed = False
        new_dict = {}
        for k, v in obj.items():
            nv, ch = rewrite_paths_in_json_obj(v, replacements)
            if ch:
                changed = True
            new_dict[k] = nv
        return (new_dict if changed else obj), changed
    return obj, False


def rewrite_json_file_paths(json_path: Path, replacements: list[tuple[str, str]]) -> bool:
    """Safely rewrite path prefixes inside a JSON file on disk using atomic replacement."""
    if not replacements or not json_path.is_file():
        return False
    try:
        raw = json_path.read_text(encoding="utf-8")
        data = json.loads(raw)
    except Exception:  # noqa: BLE001
        return False

    updated, changed = rewrite_paths_in_json_obj(data, replacements)
    if not changed:
        return False

    try:
        tmp = json_path.with_suffix(json_path.suffix + ".tmp")
        tmp.write_text(json.dumps(updated, indent=2, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, json_path)
        return True
    except OSError:
        return False


def _derive_original_footage_dir(ws_path: Path) -> Path:
    for parent in [ws_path, *ws_path.parents]:
        if parent.name == "_ai_studio_data":
            return parent.parent
    return ws_path.parent


def _relative_to_drive(path_str: str | None, mount: DriveMount | None) -> str | None:
    if not path_str or not mount:
        return None
    p = Path(path_str)
    try:
        rel = p.resolve().relative_to(mount.root_path.resolve()).as_posix()
        return rel
    except Exception:  # noqa: BLE001
        split = split_windows_drive(path_str)
        if split and split[0].upper() == mount.drive_letter.upper():
            return split[1]
    return None


def write_project_manifest(
    project: Project,
    workspace_dir: str | Path | None = None,
    *,
    mounts: list[DriveMount] | None = None,
) -> Path | None:
    """Write a lightweight portable `project_manifest.json` inside `<workspace_dir>` for drive-letter recovery."""
    ws_str = str(workspace_dir or getattr(project, "workspace_dir", None) or "").strip()
    if not ws_str:
        return None
    ws_path = Path(ws_str)
    if not ws_path.is_dir():
        return None

    mount = get_volume_identity(ws_path, mounts=mounts)
    orig_dir = _derive_original_footage_dir(ws_path)
    payload: dict[str, Any] = {
        "schema_version": "1.0",
        "project_id": project.id,
        "name": project.name,
        "audio_mode": project.audio_mode,
        "style_profile": getattr(project, "style_profile", "auto") or "auto",
        "subtitles_enabled": bool(getattr(project, "subtitles_enabled", True)),
        "subtitle_mode": getattr(project, "subtitle_mode", "english_clause") or "english_clause",
        "editing_intensity": getattr(project, "editing_intensity", "medium") or "medium",
        "visual_style_mode": getattr(project, "visual_style_mode", "ai_all_combined") or "ai_all_combined",
        "color_palette_id": getattr(project, "color_palette_id", "auto") or "auto",
        "brand_profile_id": getattr(project, "brand_profile_id", None),
        "company_name": getattr(project, "company_name", None),
        "speaker_name": getattr(project, "speaker_name", None),
        "business_vertical": getattr(project, "business_vertical", None),
        "social_handle": getattr(project, "social_handle", None),
        "key_terms": getattr(project, "key_terms", None),
        "audio_enhance_preset": getattr(project, "audio_enhance_preset", "agency_broadcast") or "agency_broadcast",
        "allow_paid_ai_broll": bool(getattr(project, "allow_paid_ai_broll", True)),
        "pause_trim_sec": float(getattr(project, "pause_trim_sec", 0.55) or 0.55),
        "current_stage": int(getattr(project, "current_stage", 1) or 1),
        "status": getattr(project, "status", "created") or "created",
        "last_drive_letter": mount.drive_letter if mount else (split_windows_drive(ws_str) or (None, None))[0],
        "volume_serial": mount.volume_serial if mount else getattr(project, "workspace_volume_serial", None),
        "volume_label": mount.volume_label if mount else getattr(project, "workspace_volume_label", None),
        "original_footage_rel": _relative_to_drive(str(orig_dir), mount),
        "broll_folder_rel": _relative_to_drive(getattr(project, "broll_folder_path", None), mount),
        "comedy_memes_folder_rel": _relative_to_drive(getattr(project, "comedy_memes_folder_path", None), mount),
        "faces_folder_rel": _relative_to_drive(getattr(project, "faces_folder_path", None), mount),
        "updated_at": datetime.now(UTC).isoformat(),
    }
    manifest_file = ws_path / PROJECT_MANIFEST_FILENAME
    try:
        tmp = ws_path / f"{PROJECT_MANIFEST_FILENAME}.tmp"
        tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, manifest_file)
        return manifest_file
    except OSError:
        return None


def _compute_replacement_pair(old_path_str: str, new_path: Path, matched_mount: DriveMount | None) -> tuple[str, str]:
    """Build `(old_prefix, new_prefix)` that maps `old_path_str` onto `new_path`."""
    old_split = split_windows_drive(old_path_str)
    new_split = split_windows_drive(str(new_path))
    if old_split and new_split and old_split[1].lower() == new_split[1].lower():
        # Classic Windows drive-letter change: "H:" -> "E:"
        return old_split[0], new_split[0]

    # Fallback when virtual test roots are used (`H:\tiral\Expo` -> `C:\Users\...\drive_E\tiral\Expo`)
    if old_split and matched_mount is not None:
        return old_split[0], str(matched_mount.root_path).rstrip("\\/")
    return old_path_str, str(new_path)


def _apply_replacements_to_path_str(
    path_str: str | None,
    replacements: list[tuple[str, str]],
    *,
    expect_dir: bool | None = None,
    preferred_volume_serial: str | None = None,
    mounts: list[DriveMount] | None = None,
) -> tuple[str | None, bool, tuple[str, str] | None]:
    """Update a stored path using known replacements or direct drive probing."""
    if not path_str or not str(path_str).strip():
        return path_str, False, None

    raw = str(path_str).strip()
    if _matches_kind(Path(raw), expect_dir):
        return raw, False, None

    # 1. Try known drive replacements first
    for old_p, new_p in replacements:
        cand_str = rewrite_drive_in_string(raw, old_p, new_p)
        if cand_str != raw and _matches_kind(Path(cand_str), expect_dir):
            return str(Path(cand_str)), True, None

    # 2. Independently probe mounted drives (handles e.g. B-Roll on a second external disk G: -> F:)
    resolved, remapped, mount = resolve_path_across_drives(
        raw,
        expect_dir=expect_dir,
        preferred_volume_serial=preferred_volume_serial,
        mounts=mounts,
    )
    if remapped and resolved is not None:
        pair = _compute_replacement_pair(raw, resolved, mount)
        return str(resolved), True, pair

    # 3. Even if the individual file doesn't exist right now (e.g. deleted proxy), rewrite prefix if it belonged
    #    to a confirmed remapped drive so paths stay consistent with the workspace!
    for old_p, new_p in replacements:
        cand_str = rewrite_drive_in_string(raw, old_p, new_p)
        if cand_str != raw:
            return cand_str, True, None

    return raw, False, None


def _rewrite_workspace_json_files(workspace_dir: Path, replacements: list[tuple[str, str]]) -> int:
    """Rewrite stale drive prefixes inside all project JSON artifacts, checkpoints, and clip intel files."""
    if not replacements or not workspace_dir.is_dir():
        return 0
    rewritten = 0
    candidate_files: list[Path] = []
    for top_name in ("autopilot_checkpoint.json", "autopilot_preview_manifest.json"):
        p = workspace_dir / top_name
        if p.is_file():
            candidate_files.append(p)
    for sub_name in ("artifacts", "clip_intel"):
        sub_dir = workspace_dir / sub_name
        if sub_dir.is_dir():
            candidate_files.extend(sub_dir.rglob("*.json"))

    for jf in candidate_files:
        if rewrite_json_file_paths(jf, replacements):
            rewritten += 1
    return rewritten


def reconcile_project_drives(
    db: Session,
    project: Project,
    *,
    mounts: list[DriveMount] | None = None,
    commit: bool = True,
) -> dict[str, Any]:
    """Detect & automatically remap changed external drive letters for a single project."""
    from app.core.storage import register_project_workspace_dir

    active_mounts = mounts if mounts is not None else list_mounted_drives()
    pref_serial = getattr(project, "workspace_volume_serial", None)
    replacements: list[tuple[str, str]] = []
    updated_fields: list[str] = []
    remapped = False
    old_drive: str | None = None
    new_drive: str | None = None
    db_dirty = False

    ws_raw = getattr(project, "workspace_dir", None)
    storage_available = True

    if ws_raw and str(ws_raw).strip():
        ws_str = str(ws_raw).strip()
        ws_path = Path(ws_str)
        if safe_is_dir(ws_path):
            storage_available = True
            mount = get_volume_identity(ws_path, mounts=active_mounts)
            if mount:
                if mount.volume_serial and getattr(project, "workspace_volume_serial", None) != mount.volume_serial:
                    project.workspace_volume_serial = mount.volume_serial
                    db_dirty = True
                if mount.volume_label and getattr(project, "workspace_volume_label", None) != mount.volume_label:
                    project.workspace_volume_label = mount.volume_label
                    db_dirty = True
            if not safe_is_file(ws_path / PROJECT_MANIFEST_FILENAME):
                write_project_manifest(project, ws_path, mounts=active_mounts)
        else:
            # Workspace directory missing at stored path — probe all mounted drives!
            resolved_ws, was_remapped, matched_mount = resolve_path_across_drives(
                ws_str,
                expect_dir=True,
                preferred_volume_serial=pref_serial,
                mounts=active_mounts,
            )

            # Fallback: if `_ai_studio_data/<slug>` isn't created yet, check if the parent Original Footage Folder
            # exists on a remounted drive AND matches volume serial or already contains `_ai_studio_data`!
            if not was_remapped and resolved_ws is None:
                orig_parent = _derive_original_footage_dir(ws_path)
                res_parent, parent_remapped, parent_mount = resolve_path_across_drives(
                    str(orig_parent),
                    expect_dir=True,
                    preferred_volume_serial=pref_serial,
                    mounts=active_mounts,
                )
                if parent_remapped and res_parent is not None:
                    pair = _compute_replacement_pair(str(orig_parent), res_parent, parent_mount)
                    cand_ws = Path(rewrite_drive_in_string(ws_str, pair[0], pair[1]))
                    has_marker = (
                        safe_is_dir(cand_ws)
                        or safe_is_dir(res_parent / "_ai_studio_data")
                        or (
                            pref_serial
                            and parent_mount is not None
                            and (parent_mount.volume_serial or "").upper() == pref_serial.upper()
                        )
                    )
                    if has_marker:
                        resolved_ws = cand_ws
                        was_remapped = True
                        matched_mount = parent_mount

            if was_remapped and resolved_ws is not None:
                pair = _compute_replacement_pair(ws_str, resolved_ws, matched_mount)
                replacements.append(pair)
                old_split = split_windows_drive(ws_str)
                old_drive = old_split[0] if old_split else pair[0]
                new_drive = matched_mount.drive_letter if matched_mount else pair[1]

                project.workspace_dir = str(resolved_ws)
                if matched_mount:
                    if matched_mount.volume_serial:
                        project.workspace_volume_serial = matched_mount.volume_serial
                    if matched_mount.volume_label:
                        project.workspace_volume_label = matched_mount.volume_label
                register_project_workspace_dir(project.id, resolved_ws)
                remapped = True
                db_dirty = True
                storage_available = True
                updated_fields.append("workspace_dir")
            else:
                storage_available = is_drive_root_available(ws_path, mounts=active_mounts)

    # Reconcile secondary project folders (`broll_folder_path`, `comedy_memes_folder_path`, `faces_folder_path`)
    for col_name in ("broll_folder_path", "comedy_memes_folder_path", "faces_folder_path"):
        cur_val = getattr(project, col_name, None)
        if not cur_val:
            continue
        new_val, changed, extra_pair = _apply_replacements_to_path_str(
            cur_val,
            replacements,
            expect_dir=True,
            preferred_volume_serial=getattr(project, "workspace_volume_serial", None),
            mounts=active_mounts,
        )
        if extra_pair and extra_pair not in replacements:
            replacements.append(extra_pair)
        if changed and new_val and new_val != cur_val:
            setattr(project, col_name, new_val)
            updated_fields.append(col_name)
            remapped = True
            db_dirty = True

    # Reconcile MediaAssets (original_path, proxy_path, synced_path)
    assets = db.scalars(select(MediaAsset).where(MediaAsset.project_id == project.id)).all()
    assets_updated = 0
    for asset in assets:
        asset_changed = False
        for attr in ("original_path", "proxy_path", "synced_path"):
            cur_p = getattr(asset, attr, None)
            if not cur_p:
                continue
            new_p, changed, extra_pair = _apply_replacements_to_path_str(
                cur_p,
                replacements,
                expect_dir=False,
                preferred_volume_serial=getattr(project, "workspace_volume_serial", None),
                mounts=active_mounts,
            )
            if extra_pair and extra_pair not in replacements:
                replacements.append(extra_pair)
            if changed and new_p and new_p != cur_p:
                setattr(asset, attr, new_p)
                asset_changed = True
                remapped = True
                db_dirty = True
        if asset_changed:
            assets_updated += 1
    if assets_updated:
        updated_fields.append(f"media_assets({assets_updated})")

    # Reconcile ArtifactVersions (file_path, metadata_json)
    art_rows = db.scalars(select(ArtifactVersion).where(ArtifactVersion.project_id == project.id)).all()
    artifacts_updated = 0
    for art in art_rows:
        art_changed = False
        new_fp, changed, extra_pair = _apply_replacements_to_path_str(
            art.file_path,
            replacements,
            expect_dir=False,
            preferred_volume_serial=getattr(project, "workspace_volume_serial", None),
            mounts=active_mounts,
        )
        if extra_pair and extra_pair not in replacements:
            replacements.append(extra_pair)
        if changed and new_fp and new_fp != art.file_path:
            art.file_path = new_fp
            art_changed = True
            remapped = True
            db_dirty = True
        if art.metadata_json and replacements:
            try:
                meta_obj = json.loads(art.metadata_json)
                new_meta, meta_ch = rewrite_paths_in_json_obj(meta_obj, replacements)
                if meta_ch:
                    art.metadata_json = json.dumps(new_meta, ensure_ascii=False)
                    art_changed = True
                    db_dirty = True
            except Exception:  # noqa: BLE001
                pass
        if art_changed:
            artifacts_updated += 1
    if artifacts_updated:
        updated_fields.append(f"artifacts({artifacts_updated})")

    # Reconcile Job result_json if drive remapped
    if replacements:
        job_rows = db.scalars(select(Job).where(Job.project_id == project.id)).all()
        for j in job_rows:
            if not j.result_json:
                continue
            try:
                j_obj = json.loads(j.result_json)
                new_j, j_ch = rewrite_paths_in_json_obj(j_obj, replacements)
                if j_ch:
                    j.result_json = json.dumps(new_j, ensure_ascii=False)
                    db_dirty = True
            except Exception:  # noqa: BLE001
                continue

    if db_dirty and commit:
        db.commit()

    # Rewrite in-workspace JSON artifacts & checkpoints on disk
    rewritten_json_files = 0
    cur_ws_final = getattr(project, "workspace_dir", None)
    if replacements and cur_ws_final:
        ws_final_p = Path(cur_ws_final)
        if safe_is_dir(ws_final_p):
            rewritten_json_files = _rewrite_workspace_json_files(ws_final_p, replacements)
            write_project_manifest(project, ws_final_p, mounts=active_mounts)

    return {
        "project_id": project.id,
        "name": project.name,
        "remapped": remapped,
        "storage_available": storage_available,
        "old_drive": old_drive,
        "new_drive": new_drive,
        "workspace_dir": getattr(project, "workspace_dir", None),
        "updated_fields": updated_fields,
        "rewritten_json_files": rewritten_json_files,
    }


def reconcile_all_projects_drives(
    db: Session,
    *,
    mounts: list[DriveMount] | None = None,
) -> dict[str, Any]:
    """Reconcile external drive letters for all projects in SQLite and all Brand Profiles."""
    from app.services.brand_profiles import reconcile_brand_profile_drives

    active_mounts = mounts if mounts is not None else list_mounted_drives()
    projects = db.scalars(select(Project)).all()
    remapped_projects: list[dict[str, Any]] = []
    offline_projects: list[dict[str, Any]] = []

    for proj in projects:
        res = reconcile_project_drives(db, proj, mounts=active_mounts, commit=False)
        if res["remapped"]:
            remapped_projects.append(res)
        if not res["storage_available"]:
            offline_projects.append(
                {
                    "project_id": proj.id,
                    "name": proj.name,
                    "workspace_dir": proj.workspace_dir,
                }
            )
    db.commit()

    brands_remapped = reconcile_brand_profile_drives(mounts=active_mounts)

    return {
        "checked_projects": len(projects),
        "remapped_projects": remapped_projects,
        "offline_projects": offline_projects,
        "brands_remapped": brands_remapped,
    }


def _scan_mount_for_studio_data_dirs(root: Path, *, max_depth: int = 3) -> list[Path]:
    """Bounded shallow scan of a drive root for `<anything>/_ai_studio_data/<project_folder>` directories."""
    found: list[Path] = []
    if not root.is_dir():
        return found

    def _walk(cur: Path, depth: int) -> None:
        if depth > max_depth:
            return
        try:
            entries = list(cur.iterdir())
        except OSError:
            return
        for entry in entries:
            try:
                if not entry.is_dir():
                    continue
            except OSError:
                continue
            name_low = entry.name.lower()
            if name_low == "_ai_studio_data":
                try:
                    for proj_dir in entry.iterdir():
                        if proj_dir.is_dir() and not proj_dir.name.startswith("."):
                            found.append(proj_dir)
                except OSError:
                    pass
                continue
            if name_low in _SKIP_SCAN_DIRS or name_low.startswith("$") or name_low.startswith("."):
                continue
            if depth < max_depth:
                _walk(entry, depth + 1)

    _walk(root, 0)
    return found


def _infer_project_meta_from_dir(proj_dir: Path) -> dict[str, Any]:
    """Read `project_manifest.json` if present, else infer project ID & name from `<slug>_<short_id>`."""
    manifest_file = proj_dir / PROJECT_MANIFEST_FILENAME
    if manifest_file.is_file():
        try:
            data = json.loads(manifest_file.read_text(encoding="utf-8"))
            if isinstance(data, dict) and data.get("project_id"):
                return data
        except Exception:  # noqa: BLE001
            pass

    # Fallback for projects created before `project_manifest.json` existed:
    # folder name format from `compute_studio_subfolder_inside_original`: `<slug>_<8hex>`
    folder_name = proj_dir.name
    m = re.match(r"^(.+)_([0-9a-fA-F]{8})$", folder_name)
    if m:
        slug, short_hex = m.group(1), m.group(2).lower()
        name = slug.replace("_", " ").strip() or folder_name
        return {
            "project_id": f"proj_{short_hex}",
            "short_id": short_hex,
            "name": name,
            "inferred": True,
        }
    return {
        "project_id": None,
        "short_id": None,
        "name": folder_name.replace("_", " ").strip() or "Recovered Project",
        "inferred": True,
    }


def _restore_artifacts_from_workspace(db: Session, project_id: str, ws_dir: Path) -> int:
    """Register any `<artifact_type>_v{n}.json` files found in `<ws_dir>/artifacts/` into SQLite."""
    art_dir = ws_dir / "artifacts"
    if not art_dir.is_dir():
        return 0
    existing_keys = {
        (a.artifact_type, a.version)
        for a in db.scalars(select(ArtifactVersion).where(ArtifactVersion.project_id == project_id)).all()
    }
    added = 0
    pat = re.compile(r"^(.+)_v(\d+)\.json$")
    for jf in sorted(art_dir.glob("*.json")):
        m = pat.match(jf.name)
        if not m:
            continue
        art_type, ver = m.group(1), int(m.group(2))
        if (art_type, ver) in existing_keys:
            continue
        db.add(
            ArtifactVersion(
                project_id=project_id,
                artifact_type=art_type,
                version=ver,
                file_path=str(jf),
            )
        )
        existing_keys.add((art_type, ver))
        added += 1
    return added


def discover_external_projects(
    db: Session,
    *,
    mounts: list[DriveMount] | None = None,
    include_system_drive: bool = False,
    max_depth: int = 3,
    auto_register: bool = True,
) -> dict[str, Any]:
    """Scan mounted external drives for existing `_ai_studio_data/<project>` folders and reconnect/import them."""
    from app.core.storage import register_project_workspace_dir

    active_mounts = mounts if mounts is not None else list_mounted_drives()
    scan_mounts = [m for m in active_mounts if include_system_drive or not m.is_system_drive]

    existing_projects = db.scalars(select(Project)).all()
    by_id: dict[str, Project] = {p.id: p for p in existing_projects}
    by_short_id: dict[str, Project] = {p.id.replace("proj_", "")[:8].lower(): p for p in existing_projects}
    by_ws_lower: dict[str, Project] = {
        str(Path(p.workspace_dir).resolve()).lower(): p
        for p in existing_projects
        if p.workspace_dir
    }

    reconnected: list[dict[str, Any]] = []
    discovered_new: list[dict[str, Any]] = []

    for mount in scan_mounts:
        studio_proj_dirs = _scan_mount_for_studio_data_dirs(mount.root_path, max_depth=max_depth)
        for proj_dir in studio_proj_dirs:
            # Verify this really looks like a studio workspace folder
            has_studio_subdirs = any(
                (proj_dir / sub).exists()
                for sub in (PROJECT_MANIFEST_FILENAME, "artifacts", "renders", "proxies", "raw", "transcripts")
            )
            if not has_studio_subdirs:
                continue

            resolved_str = str(proj_dir.resolve())
            if resolved_str.lower() in by_ws_lower:
                # Already connected at this exact path
                continue

            meta = _infer_project_meta_from_dir(proj_dir)
            pid = meta.get("project_id")
            short_id = (meta.get("short_id") or (str(pid).replace("proj_", "")[:8] if pid else "")).lower()

            matched_proj = (by_id.get(str(pid)) if pid else None) or (by_short_id.get(short_id) if short_id else None)

            if matched_proj is not None:
                # Existing DB project found at a new drive / moved path! Reconnect it!
                old_ws = matched_proj.workspace_dir
                replacements: list[tuple[str, str]] = []
                if old_ws:
                    old_orig = _derive_original_footage_dir(Path(old_ws))
                    new_orig = _derive_original_footage_dir(proj_dir)
                    old_split = split_windows_drive(old_ws)
                    new_split = split_windows_drive(str(proj_dir))
                    if old_split and new_split and old_split[1].lower() == new_split[1].lower():
                        replacements.append((old_split[0], new_split[0]))
                    else:
                        replacements.append((str(old_orig), str(new_orig)))
                        replacements.append((old_ws, str(proj_dir)))

                matched_proj.workspace_dir = str(proj_dir)
                if mount.volume_serial:
                    matched_proj.workspace_volume_serial = mount.volume_serial
                if mount.volume_label:
                    matched_proj.workspace_volume_label = mount.volume_label
                register_project_workspace_dir(matched_proj.id, proj_dir)

                if replacements:
                    # Rewrite project secondary folders, media assets, artifacts, and JSON files
                    for col_name in ("broll_folder_path", "comedy_memes_folder_path", "faces_folder_path"):
                        val = getattr(matched_proj, col_name, None)
                        if val:
                            nv, ch, _ = _apply_replacements_to_path_str(
                                val, replacements, expect_dir=True, mounts=active_mounts
                            )
                            if ch and nv:
                                setattr(matched_proj, col_name, nv)
                    for asset in db.scalars(select(MediaAsset).where(MediaAsset.project_id == matched_proj.id)).all():
                        for attr in ("original_path", "proxy_path", "synced_path"):
                            val = getattr(asset, attr, None)
                            if val:
                                nv, ch, _ = _apply_replacements_to_path_str(
                                    val, replacements, expect_dir=False, mounts=active_mounts
                                )
                                if ch and nv:
                                    setattr(asset, attr, nv)
                    for art in db.scalars(
                        select(ArtifactVersion).where(ArtifactVersion.project_id == matched_proj.id)
                    ).all():
                        nv, ch, _ = _apply_replacements_to_path_str(
                            art.file_path, replacements, expect_dir=False, mounts=active_mounts
                        )
                        if ch and nv:
                            art.file_path = nv
                        if art.metadata_json:
                            try:
                                mo = json.loads(art.metadata_json)
                                nmo, mch = rewrite_paths_in_json_obj(mo, replacements)
                                if mch:
                                    art.metadata_json = json.dumps(nmo, ensure_ascii=False)
                            except Exception:  # noqa: BLE001
                                pass
                    _rewrite_workspace_json_files(proj_dir, replacements)

                write_project_manifest(matched_proj, proj_dir, mounts=active_mounts)
                by_ws_lower[resolved_str.lower()] = matched_proj
                reconnected.append(
                    {
                        "project_id": matched_proj.id,
                        "name": matched_proj.name,
                        "old_workspace_dir": old_ws,
                        "workspace_dir": str(proj_dir),
                        "drive_letter": mount.drive_letter,
                    }
                )
            elif auto_register:
                # Project exists on external drive but wasn't in `studio.db` yet -> import & register it!
                new_id = str(pid) if (pid and str(pid) not in by_id) else None
                broll_rel = meta.get("broll_folder_rel")
                comedy_rel = meta.get("comedy_memes_folder_rel")
                faces_rel = meta.get("faces_folder_rel")

                def _resolve_rel(rel_val: Any) -> str | None:
                    if not rel_val or not isinstance(rel_val, str):
                        return None
                    cand = _mount_path_for_relative(mount, rel_val)
                    return str(cand) if cand.is_dir() else None

                new_proj = Project(
                    **(dict(id=new_id) if new_id else {}),
                    name=str(meta.get("name") or proj_dir.name),
                    audio_mode=str(meta.get("audio_mode") or "embedded"),
                    style_profile=str(meta.get("style_profile") or "auto"),
                    subtitles_enabled=bool(meta.get("subtitles_enabled", True)),
                    subtitle_mode=str(meta.get("subtitle_mode") or "english_clause"),
                    editing_intensity=str(meta.get("editing_intensity") or "medium"),
                    visual_style_mode=str(meta.get("visual_style_mode") or "ai_all_combined"),
                    color_palette_id=str(meta.get("color_palette_id") or "auto"),
                    workspace_dir=str(proj_dir),
                    workspace_volume_serial=mount.volume_serial,
                    workspace_volume_label=mount.volume_label,
                    broll_folder_path=_resolve_rel(broll_rel),
                    comedy_memes_folder_path=_resolve_rel(comedy_rel),
                    faces_folder_path=_resolve_rel(faces_rel),
                    brand_profile_id=meta.get("brand_profile_id"),
                    company_name=meta.get("company_name"),
                    speaker_name=meta.get("speaker_name"),
                    business_vertical=meta.get("business_vertical"),
                    social_handle=meta.get("social_handle"),
                    key_terms=meta.get("key_terms"),
                    audio_enhance_preset=str(meta.get("audio_enhance_preset") or "agency_broadcast"),
                    allow_paid_ai_broll=bool(meta.get("allow_paid_ai_broll", True)),
                    pause_trim_sec=float(meta.get("pause_trim_sec", 0.55) or 0.55),
                    current_stage=int(meta.get("current_stage", 1) or 1),
                    status=str(meta.get("status") or "created"),
                )
                db.add(new_proj)
                db.flush()

                # Rewrite internal JSON files if last_drive_letter differs from current mount
                last_drv = meta.get("last_drive_letter")
                if last_drv and normalize_drive_letter(str(last_drv)) != mount.drive_letter:
                    old_d = normalize_drive_letter(str(last_drv))
                    is_real_drive_root = str(mount.root_path).rstrip("\\/").upper() == mount.drive_letter.upper()
                    rep_pair = (
                        (old_d, mount.drive_letter)
                        if is_real_drive_root
                        else (old_d, str(mount.root_path).rstrip("\\/"))
                    )
                    _rewrite_workspace_json_files(proj_dir, [rep_pair])

                restored_arts = _restore_artifacts_from_workspace(db, new_proj.id, proj_dir)
                register_project_workspace_dir(new_proj.id, proj_dir)
                write_project_manifest(new_proj, proj_dir, mounts=active_mounts)
                by_id[new_proj.id] = new_proj
                by_ws_lower[resolved_str.lower()] = new_proj
                discovered_new.append(
                    {
                        "project_id": new_proj.id,
                        "name": new_proj.name,
                        "workspace_dir": str(proj_dir),
                        "drive_letter": mount.drive_letter,
                        "restored_artifacts": restored_arts,
                    }
                )

    if reconnected or discovered_new:
        db.commit()

    return {
        "scanned_drives": [
            {
                "drive_letter": m.drive_letter,
                "volume_label": m.volume_label,
                "volume_serial": m.volume_serial,
                "drive_type": m.drive_type,
            }
            for m in scan_mounts
        ],
        "reconnected_projects": reconnected,
        "discovered_projects": discovered_new,
    }
