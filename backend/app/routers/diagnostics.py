"""Diagnostics API: Persistent Skill QA Issue Log & Per-Skill Health Summary."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException, Query
from fastapi.responses import PlainTextResponse
from pydantic import BaseModel

from app.services.skill_issue_logger import (
    clear_resolved_skill_issues,
    list_skill_issues,
    read_skill_issue_raw_text,
    resolve_all_for_skill,
    resolve_skill_issue,
)

router = APIRouter(prefix="/api/diagnostics", tags=["diagnostics"])


class ResolveIssueRequest(BaseModel):
    note: str = ""


@router.get("/skill-issues")
def get_skill_issues(
    include_resolved: bool = Query(True),
    limit: int = Query(200, ge=1, le=1000),
):
    """Return persistent Skill QA issues, per-skill failure summary, and `.txt` log file path."""
    return list_skill_issues(include_resolved=include_resolved, limit=limit)


@router.get("/skill-issues/raw-text", response_class=PlainTextResponse)
def get_skill_issues_raw_text():
    """Return the human-readable `skill_issues_log.txt` contents directly."""
    return PlainTextResponse(content=read_skill_issue_raw_text(), media_type="text/plain; charset=utf-8")


@router.post("/skill-issues/{issue_id}/resolve")
def post_resolve_skill_issue(issue_id: str, payload: ResolveIssueRequest | None = None):
    ok = resolve_skill_issue(issue_id, note=(payload.note if payload else ""))
    if not ok:
        raise HTTPException(status_code=404, detail=f"Skill issue '{issue_id}' not found")
    return {"resolved": True, "issue_id": issue_id}


@router.post("/skill-issues/skill/{effect_id}/resolve-all")
def post_resolve_all_for_skill(effect_id: str, payload: ResolveIssueRequest | None = None):
    count = resolve_all_for_skill(effect_id, note=(payload.note if payload else ""))
    return {"resolved_count": count, "effect_id": effect_id}


@router.delete("/skill-issues/resolved")
def delete_resolved_skill_issues():
    removed = clear_resolved_skill_issues()
    return {"removed_count": removed}
