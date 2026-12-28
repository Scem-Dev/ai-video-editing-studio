"""Persistent Skill QA Issue Logger (JSONL + human-readable `.txt` log + per-skill health analytics).

Records every skill that fails Pre-Render Visual QA, tracks all 4 replacement attempts with non-duplicate
skills, and persists unresolved issues to:
  1. `<storage>/diagnostics/skill_issues_log.jsonl` (structured database for the UI Skill Issue Log page)
  2. `<storage>/diagnostics/skill_issues_log.txt`   (human-readable plain-text log openable in Notepad)
  3. `<working_folder>/_ai_skill_issues_log.txt`    (optional mirror inside the active video working folder)

This ensures no broken or problematic skill silently goes unused or gets forgotten — users and developers
can review exact failure flags, AI critic feedback, timestamps, and rectify the skill in future updates.
"""

from __future__ import annotations

import json
import threading
import uuid
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from app.config import get_settings

_LOG_LOCK = threading.Lock()
_DIAG_SUBDIR = "diagnostics"
_JSONL_NAME = "skill_issues_log.jsonl"
_TXT_NAME = "skill_issues_log.txt"
_WORKING_MIRROR_TXT = "_ai_skill_issues_log.txt"


class SkillIssueRecord(BaseModel):
    issue_id: str
    timestamp_utc: str
    project_id: str = ""
    project_name: str = ""
    video_title: str = ""
    event_id: str = ""
    event_timestamp_sec: float = 0.0
    failed_effect_id: str
    attempt_number: int = 1
    max_attempts: int = 4
    replaced_with_effect_id: str | None = None
    outcome: str = "replaced_retry"  # replaced_retry | replaced_and_passed | dropped_after_4_attempts
    code_flags: list[str] = Field(default_factory=list)
    ai_feedback: str = ""
    resolution: str = ""
    orientation: str = "portrait"
    resolved: bool = False
    resolved_at: str | None = None
    resolution_note: str = ""


def _resolve_diagnostics_dir(storage_root: Path | None = None) -> Path:
    base = storage_root or get_settings().storage_path
    diag = base / _DIAG_SUBDIR
    diag.mkdir(parents=True, exist_ok=True)
    return diag


def get_skill_issue_log_paths(storage_root: Path | None = None) -> tuple[Path, Path]:
    diag = _resolve_diagnostics_dir(storage_root)
    return diag / _JSONL_NAME, diag / _TXT_NAME


def _format_txt_entry(rec: SkillIssueRecord) -> str:
    flags_s = ", ".join(rec.code_flags) if rec.code_flags else "none"
    rep_s = rec.replaced_with_effect_id or "DROPPED (all 4 attempts exhausted)"
    return (
        f"[{rec.timestamp_utc}] ({rec.issue_id}) "
        f"SKILL='{rec.failed_effect_id}' | attempt={rec.attempt_number}/{rec.max_attempts} | "
        f"outcome={rec.outcome} | replaced_with='{rep_s}' | "
        f"project='{rec.project_name or rec.project_id}' video='{rec.video_title}' "
        f"at {rec.event_timestamp_sec:.2f}s ({rec.resolution} {rec.orientation}) | "
        f"flags=[{flags_s}] | feedback: {rec.ai_feedback}\n"
    )


def record_skill_issue(
    *,
    failed_effect_id: str,
    attempt_number: int,
    outcome: str,
    replaced_with_effect_id: str | None = None,
    code_flags: list[str] | None = None,
    ai_feedback: str = "",
    project_id: str = "",
    project_name: str = "",
    video_title: str = "",
    event_id: str = "",
    event_timestamp_sec: float = 0.0,
    resolution: str = "",
    orientation: str = "portrait",
    max_attempts: int = 4,
    working_folder: Path | None = None,
    storage_root: Path | None = None,
) -> SkillIssueRecord:
    """Append a structured skill QA failure record to JSONL + `.txt` logs (thread-safe)."""
    rec = SkillIssueRecord(
        issue_id=f"sk_{uuid.uuid4().hex[:10]}",
        timestamp_utc=datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        project_id=str(project_id or ""),
        project_name=str(project_name or ""),
        video_title=str(video_title or ""),
        event_id=str(event_id or ""),
        event_timestamp_sec=round(float(event_timestamp_sec or 0.0), 2),
        failed_effect_id=str(failed_effect_id or "unknown"),
        attempt_number=int(attempt_number),
        max_attempts=int(max_attempts),
        replaced_with_effect_id=replaced_with_effect_id,
        outcome=outcome,
        code_flags=list(code_flags or []),
        ai_feedback=str(ai_feedback or "").strip()[:400],
        resolution=str(resolution or ""),
        orientation=str(orientation or "portrait"),
    )
    jsonl_p, txt_p = get_skill_issue_log_paths(storage_root)
    line_txt = _format_txt_entry(rec)
    with _LOG_LOCK:
        jsonl_p.parent.mkdir(parents=True, exist_ok=True)
        with jsonl_p.open("a", encoding="utf-8") as jf:
            jf.write(json.dumps(rec.model_dump(mode="json"), ensure_ascii=False) + "\n")
        with txt_p.open("a", encoding="utf-8") as tf:
            tf.write(line_txt)
        if working_folder is not None:
            try:
                wf = Path(working_folder)
                if wf.is_dir():
                    with (wf / _WORKING_MIRROR_TXT).open("a", encoding="utf-8") as mtf:
                        mtf.write(line_txt)
            except Exception:  # noqa: BLE001
                pass
    return rec


def _read_all_records_locked(jsonl_p: Path) -> list[SkillIssueRecord]:
    if not jsonl_p.is_file():
        return []
    out: list[SkillIssueRecord] = []
    for raw in jsonl_p.read_text(encoding="utf-8", errors="ignore").splitlines():
        s = raw.strip()
        if not s:
            continue
        try:
            out.append(SkillIssueRecord.model_validate_json(s))
        except Exception:  # noqa: BLE001
            continue
    return out


def _write_all_records_locked(jsonl_p: Path, records: list[SkillIssueRecord]) -> None:
    jsonl_p.parent.mkdir(parents=True, exist_ok=True)
    with jsonl_p.open("w", encoding="utf-8") as jf:
        for r in records:
            jf.write(json.dumps(r.model_dump(mode="json"), ensure_ascii=False) + "\n")


def mark_skill_replacement_passed(
    issue_ids: list[str],
    final_effect_id: str,
    *,
    storage_root: Path | None = None,
) -> None:
    """Update retry entries for an event once one of its replacement attempts passes AI Visual QA."""
    if not issue_ids:
        return
    id_set = set(issue_ids)
    jsonl_p, _ = get_skill_issue_log_paths(storage_root)
    with _LOG_LOCK:
        recs = _read_all_records_locked(jsonl_p)
        changed = False
        for idx, r in enumerate(recs):
            if r.issue_id in id_set and r.outcome == "replaced_retry":
                recs[idx] = r.model_copy(
                    update={
                        "outcome": "replaced_and_passed",
                        "replaced_with_effect_id": r.replaced_with_effect_id or final_effect_id,
                    }
                )
                changed = True
        if changed:
            _write_all_records_locked(jsonl_p, recs)


def list_skill_issues(
    *,
    include_resolved: bool = True,
    limit: int = 200,
    storage_root: Path | None = None,
) -> dict[str, Any]:
    """Return recent skill issues + aggregated per-skill health summary for the UI Log page."""
    jsonl_p, txt_p = get_skill_issue_log_paths(storage_root)
    with _LOG_LOCK:
        all_recs = _read_all_records_locked(jsonl_p)

    # Aggregate per-skill health stats across ALL unresolved (and total) issues
    by_skill: dict[str, list[SkillIssueRecord]] = {}
    for r in all_recs:
        by_skill.setdefault(r.failed_effect_id, []).append(r)

    skill_summary: list[dict[str, Any]] = []
    for sid, recs in by_skill.items():
        unresolved = [r for r in recs if not r.resolved]
        drops = sum(1 for r in recs if r.outcome == "dropped_after_4_attempts")
        replaced_ok = sum(1 for r in recs if r.outcome == "replaced_and_passed")
        flag_counts = Counter(fl for r in recs for fl in (r.code_flags or []))
        top_flags = [f for f, _ in flag_counts.most_common(4)]
        latest = recs[-1]
        skill_summary.append(
            {
                "effect_id": sid,
                "total_failures": len(recs),
                "unresolved_count": len(unresolved),
                "replaced_and_passed_count": replaced_ok,
                "dropped_after_4_count": drops,
                "top_flags": top_flags,
                "last_feedback": latest.ai_feedback,
                "last_seen_utc": latest.timestamp_utc,
            }
        )
    skill_summary.sort(key=lambda x: (x["unresolved_count"], x["total_failures"]), reverse=True)

    filtered = [r for r in reversed(all_recs) if include_resolved or not r.resolved][: max(1, min(1000, limit))]
    return {
        "log_txt_path": str(txt_p),
        "log_jsonl_path": str(jsonl_p),
        "total_logged": len(all_recs),
        "unresolved_total": sum(1 for r in all_recs if not r.resolved),
        "unique_skills_flagged": len(by_skill),
        "skill_health_summary": skill_summary,
        "issues": [r.model_dump(mode="json") for r in filtered],
    }


def resolve_skill_issue(issue_id: str, *, note: str = "", storage_root: Path | None = None) -> bool:
    jsonl_p, _ = get_skill_issue_log_paths(storage_root)
    now_iso = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    with _LOG_LOCK:
        recs = _read_all_records_locked(jsonl_p)
        found = False
        for idx, r in enumerate(recs):
            if r.issue_id == issue_id:
                recs[idx] = r.model_copy(
                    update={"resolved": True, "resolved_at": now_iso, "resolution_note": note.strip()[:240]}
                )
                found = True
                break
        if found:
            _write_all_records_locked(jsonl_p, recs)
        return found


def resolve_all_for_skill(effect_id: str, *, note: str = "", storage_root: Path | None = None) -> int:
    jsonl_p, _ = get_skill_issue_log_paths(storage_root)
    now_iso = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    with _LOG_LOCK:
        recs = _read_all_records_locked(jsonl_p)
        count = 0
        for idx, r in enumerate(recs):
            if r.failed_effect_id == effect_id and not r.resolved:
                recs[idx] = r.model_copy(
                    update={"resolved": True, "resolved_at": now_iso, "resolution_note": note.strip()[:240]}
                )
                count += 1
        if count:
            _write_all_records_locked(jsonl_p, recs)
        return count


def clear_resolved_skill_issues(*, storage_root: Path | None = None) -> int:
    jsonl_p, _ = get_skill_issue_log_paths(storage_root)
    with _LOG_LOCK:
        recs = _read_all_records_locked(jsonl_p)
        kept = [r for r in recs if not r.resolved]
        removed = len(recs) - len(kept)
        if removed:
            _write_all_records_locked(jsonl_p, kept)
        return removed


def read_skill_issue_raw_text(*, storage_root: Path | None = None, max_chars: int = 120_000) -> str:
    _, txt_p = get_skill_issue_log_paths(storage_root)
    if not txt_p.is_file():
        return "No skill QA issues recorded yet.\n"
    txt = txt_p.read_text(encoding="utf-8", errors="ignore")
    return txt[-max_chars:] if len(txt) > max_chars else txt
