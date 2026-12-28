"""Stage 5 Multimodal QA Critic AI Agent, safe RFC 6902 JSON Patch engine, and bounded auto-refinement loop."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from app.ai import AIProvider, get_ai_provider
from app.config import get_settings
from app.core.cost_tracker import api_cost_context
from app.schemas.composition import CompositionDocument
from app.schemas.qa_report import JSONPatchOp, QACritiqueReport, QAPatchProposal
from app.schemas.transcript import TranscriptDocument
from app.services.effect_registry import EffectRegistry

PROMPT_PATH = Path(__file__).resolve().parent.parent / "ai" / "prompts" / "qa_critic.md"


def _unescape_pointer(token: str) -> str:
    return token.replace("~1", "/").replace("~0", "~")


def _apply_single_op(doc: dict[str, Any], op: JSONPatchOp) -> None:
    """Apply one RFC 6902 operation (`add`, `replace`, `remove`) in-place onto `doc`."""
    if not op.path.startswith("/"):
        raise ValueError(f"Invalid JSON Pointer path: '{op.path}'")
    parts = [_unescape_pointer(p) for p in op.path.split("/")[1:]]
    if not parts:
        raise ValueError("Cannot patch root document directly")

    parent: Any = doc
    for key in parts[:-1]:
        if isinstance(parent, list):
            idx = int(key)
            parent = parent[idx]
        elif isinstance(parent, dict):
            if key not in parent:
                raise KeyError(f"Path segment '{key}' not found in '{op.path}'")
            parent = parent[key]
        else:
            raise TypeError(f"Cannot traverse into non-container at '{key}'")

    last = parts[-1]
    if isinstance(parent, list):
        if op.op == "add":
            if last == "-":
                parent.append(copy.deepcopy(op.value))
            else:
                parent.insert(int(last), copy.deepcopy(op.value))
        elif op.op == "replace":
            idx = int(last)
            if idx < 0 or idx >= len(parent):
                raise IndexError(f"Index {idx} out of bounds in '{op.path}'")
            parent[idx] = copy.deepcopy(op.value)
        elif op.op == "remove":
            idx = int(last)
            if idx < 0 or idx >= len(parent):
                raise IndexError(f"Index {idx} out of bounds in '{op.path}'")
            parent.pop(idx)
    elif isinstance(parent, dict):
        if op.op == "add":
            parent[last] = copy.deepcopy(op.value)
        elif op.op == "replace":
            if last not in parent:
                raise KeyError(f"Cannot replace missing key '{last}' in '{op.path}'")
            parent[last] = copy.deepcopy(op.value)
        elif op.op == "remove":
            if last not in parent:
                raise KeyError(f"Cannot remove missing key '{last}' in '{op.path}'")
            del parent[last]
    else:
        raise TypeError(f"Target parent is not a dict or list for path '{op.path}'")


def apply_qa_patches(
    composition: CompositionDocument,
    patches: list[QAPatchProposal],
    *,
    registry: EffectRegistry,
    selected_patch_ids: list[str] | None = None,
    total_duration_sec: float | None = None,
    next_version: int | None = None,
) -> tuple[CompositionDocument, list[str], list[str]]:
    """Atomically apply each valid patch proposal and re-validate against Pydantic + Effects Registry.

    Returns `(patched_composition, applied_patch_ids, rejected_patch_reasons)`.
    """
    selected_set = set(selected_patch_ids) if selected_patch_ids is not None else None
    working = composition.model_dump(mode="json")
    applied: list[str] = []
    rejected: list[str] = []

    for patch in patches:
        if selected_set is not None and patch.patch_id not in selected_set:
            continue
        candidate = copy.deepcopy(working)
        try:
            for op in patch.operations:
                _apply_single_op(candidate, op)
            validated = CompositionDocument.model_validate(candidate)
            reg_errs = registry.validate_composition(validated, total_duration_sec=total_duration_sec)
            if reg_errs:
                raise ValueError("; ".join(reg_errs))
            working = candidate
            applied.append(patch.patch_id)
        except (ValueError, KeyError, IndexError, TypeError, ValidationError) as exc:
            rejected.append(f"{patch.patch_id}: {exc}")

    target_version = next_version if next_version is not None else (composition.composition_version + 1)
    working["parent_version"] = composition.composition_version
    working["composition_version"] = target_version
    final_comp = CompositionDocument.model_validate(working)
    return final_comp, applied, rejected


def evaluate_rendered_video(
    *,
    rendered_video_path: Path,
    composition: CompositionDocument,
    stitched_transcript: TranscriptDocument | None = None,
    iteration: int = 1,
    provider: AIProvider | None = None,
) -> QACritiqueReport:
    """Pass the actual rendered final video into the QA Critic AI for multimodal rubric & patch evaluation."""
    settings = get_settings()
    ai = provider or get_ai_provider()
    system_prompt = PROMPT_PATH.read_text(encoding="utf-8")

    payload = {
        "project_id": composition.project_id,
        "iteration": iteration,
        "composition": composition.model_dump(mode="json"),
        "stitched_transcript": stitched_transcript.model_dump(mode="json") if stitched_transcript else None,
    }
    user_prompt = (
        "Watch the rendered composed video carefully and evaluate it across Visual Obstruction, "
        "Timing & Sync, Pacing & Visual Fatigue, and Audio Balance. Output a strict QACritiqueReport JSON "
        "with timestamped issues and valid RFC 6902 JSON patches against `composition`.\n\n"
        f"```json\n{json.dumps(payload, indent=2)}\n```"
    )

    with api_cost_context(composition.project_id, "qa_critic"):
        report = ai.analyze_video_structured(
            video_path=rendered_video_path,
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            response_model=QACritiqueReport,
            model=settings.gemini_model_qa_critic,
        )
    return report.model_copy(
        update={
            "project_id": composition.project_id,
            "composition_version_reviewed": composition.composition_version,
            "iteration": iteration,
        }
    )
