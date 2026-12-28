"""Stage 2 Script Director AI Agent orchestration."""

from __future__ import annotations

import json
from pathlib import Path

from app.ai import AIProvider, get_ai_provider
from app.config import get_settings
from app.core.cost_tracker import api_cost_context
from app.schemas.script import ScriptProposalDocument
from app.schemas.transcript import TranscriptDocument
from app.services.multilingual_understanding import (
    deduplicate_repetitive_segments,
    ensure_bilingual_transcript,
)

PROMPT_PATH = Path(__file__).resolve().parent.parent / "ai" / "prompts" / "script_director.md"


def _clamp_proposal_to_clip_bounds(
    proposal: ScriptProposalDocument,
    transcript: TranscriptDocument,
) -> ScriptProposalDocument:
    """Guarantee all AI-emitted take timestamps fall within real source clip bounds."""
    durations = {clip.asset_id: clip.duration_sec for clip in transcript.clips}
    valid_segments = []

    for idx, seg in enumerate(proposal.segments):
        valid_takes = []
        for take in seg.takes:
            max_dur = durations.get(take.asset_id)
            if max_dur is None or max_dur <= 0.05:
                continue
            start_s = max(0.0, min(take.start_sec, max_dur - 0.05))
            end_s = max(start_s + 0.05, min(take.end_sec, max_dur))
            valid_takes.append(take.model_copy(update={"start_sec": round(start_s, 3), "end_sec": round(end_s, 3)}))
        if not valid_takes:
            continue
        selected_id = seg.selected_take_id
        if selected_id not in {t.take_id for t in valid_takes}:
            selected_id = valid_takes[0].take_id
        valid_segments.append(
            seg.model_copy(
                update={
                    "order": idx,
                    "takes": valid_takes,
                    "selected_take_id": selected_id,
                }
            )
        )

    return proposal.model_copy(update={"segments": valid_segments})


def generate_script_proposal(
    transcript: TranscriptDocument,
    transcript_version: int,
    *,
    clip_visual_intel: list[dict] | None = None,
    learned_preferences_prompt: str = "",
    provider: AIProvider | None = None,
) -> ScriptProposalDocument:
    """Analyze raw word-level transcripts + per-clip visual intelligence and return a ranked ScriptProposalDocument."""
    settings = get_settings()
    ai = provider or get_ai_provider()
    enriched_tr = ensure_bilingual_transcript(transcript, provider=ai)
    system_prompt = PROMPT_PATH.read_text(encoding="utf-8")

    payload = {
        "project_id": enriched_tr.project_id,
        "transcript_version": transcript_version,
        "clips": [c.model_dump(mode="json") for c in enriched_tr.clips],
        "clip_visual_intelligence": clip_visual_intel or [],
    }
    pref_block = f"\nLEARNED USER PREFERENCES:\n{learned_preferences_prompt}\n" if learned_preferences_prompt else ""
    user_prompt = (
        "Analyze the following multilingual word-level timestamped transcript, English translations, "
        "per-clip visual intelligence (`shot_type`, `subjects`, `emotions`, `learned_facts`), and silence map. "
        "1. Inventory every promised/enumerated point in `key_points_covered`—making sure implicit Point #1 is NEVER "
        "missed when Point #2 / Point #3 follow! "
        "2. Eliminate ALL repetitive dialogue, verbal throat-clearing openers, stumbles, and repeated takes so the "
        f"A-roll cut is ultra-crisp and engaging.{pref_block}\n\n"
        f"```json\n{json.dumps(payload, ensure_ascii=False, indent=2)}\n```"
    )

    with api_cost_context(enriched_tr.project_id, "script_director"):
        proposal = ai.generate_structured(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            response_model=ScriptProposalDocument,
            model=settings.gemini_model_script_director,
        )
    deduped_segs = deduplicate_repetitive_segments(proposal.segments)
    langs = proposal.detected_languages or sorted({c.language for c in enriched_tr.clips if c.language})
    proposal = proposal.model_copy(
        update={
            "project_id": enriched_tr.project_id,
            "transcript_version": transcript_version,
            "detected_languages": langs,
            "segments": deduped_segs,
        }
    )
    return _clamp_proposal_to_clip_bounds(proposal, enriched_tr)
