"""REST APIs for Self-Evolving Graphic Skills, Learned Preferences, and 60-Day Unused Auto-Cleanup."""

from __future__ import annotations

import shutil
from pathlib import Path

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from app.services.effect_registry import get_effect_registry
from app.services.skill_evolution import (
    DEFAULT_MAX_IDLE_DAYS,
    list_learned_skills_and_rules,
    prune_unused_skills_and_memories,
    record_learned_preference,
    synthesize_learned_graphic_skill,
)

router = APIRouter(prefix="/api/skills", tags=["skills"])


class CreateSkillRequest(BaseModel):
    prompt: str = Field(..., min_length=3, max_length=600)
    reference_paths: list[str] = Field(default_factory=list)
    project_id: str | None = None
    save_preference_rule: bool = True


class PruneSkillsRequest(BaseModel):
    max_idle_days: float = Field(default=DEFAULT_MAX_IDLE_DAYS, ge=0.0, le=3650.0)


@router.get("/learned")
def get_learned_skills():
    return list_learned_skills_and_rules()


@router.post("/create")
def create_learned_skill_endpoint(body: CreateSkillRequest):
    refs = [Path(p) for p in body.reference_paths if p]
    skill = synthesize_learned_graphic_skill(
        prompt=body.prompt,
        reference_paths=refs,
        project_id=body.project_id,
    )
    if body.save_preference_rule:
        record_learned_preference(body.prompt, stage="style")
    return {"skill": skill}


@router.delete("/learned/{effect_id}")
def delete_learned_skill(effect_id: str):
    if not effect_id.startswith("learned_"):
        raise HTTPException(status_code=400, detail="Only user-learned skills (`learned_*`) can be removed.")
    reg = get_effect_registry()
    target = reg.registry_dir / effect_id
    if target.is_dir():
        shutil.rmtree(target, ignore_errors=True)
    prune_unused_skills_and_memories(max_idle_days=DEFAULT_MAX_IDLE_DAYS)
    reg.reload()
    return {"deleted": effect_id}


@router.post("/prune")
def run_unused_skills_cleanup(body: PruneSkillsRequest | None = None):
    days = body.max_idle_days if body else DEFAULT_MAX_IDLE_DAYS
    return prune_unused_skills_and_memories(max_idle_days=days)
