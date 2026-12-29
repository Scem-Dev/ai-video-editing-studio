"""Self-Evolving Skills, Reference-to-Graphic Synthesizer & 60-Day Unused Auto-Cleanup Manager.

- Learns reusable editing preferences (`learned_memory.json`) from user prompts across stages.
- Synthesizes brand-new Zero-Touch graphic plugins (`effects_registry/learned_<slug>/`) from user prompts
  and uploaded reference images or videos!
- Tracks `last_used_at` and `use_count` in `usage_ledger.json`, and AUTOMATICALLY deletes any learned skill,
  custom graphic plugin, or stale reference file unused for >= 60 days (2 months) so the app stays fast & small!
"""

from __future__ import annotations

import json
import re
import shutil
import uuid
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, Literal

import cv2
import numpy as np
from pydantic import BaseModel, Field

from app.ai import AIProvider, get_ai_provider
from app.config import get_settings
from app.core.cost_tracker import api_cost_context
from app.services.effect_registry import EffectRegistry, get_effect_registry

DEFAULT_MAX_IDLE_DAYS = 60.0


class LearnedStyleBlueprint(BaseModel):
    skill_name: str = "Custom Editorial Highlight"
    ai_summary: str = "User-learned custom colorful motion graphic style."
    layout_archetype: Literal[
        "neon_callout_card",
        "glass_quote_banner",
        "split_versus_card",
        "floating_stat_pill",
        "handdrawn_sketch_note",
        "gradient_kinetic_stamp",
        "cyber_hud_frame",
        "liquid_glass_morph",
        "stop_motion_collage",
        "kinetic_3d_ribbon",
        "editorial_magazine_tear",
    ] = "neon_callout_card"
    bg_hex: str = "#0f172a"
    accent_hex: str = "#facc15"
    secondary_hex: str = "#ec4899"
    text_hex: str = "#ffffff"
    corner_radius: int = Field(default=24, ge=4, le=48)
    entrance_motion: Literal["spring_pop", "slide_up", "zoom_snap", "sweep_right"] = "spring_pop"
    font_role: Literal["sans_bold", "serif_italic", "script", "display_condensed"] = "sans_bold"
    badge_label: str = "KEY POINT"
    sample_headline: str = "STANDOUT IDEA"
    tags: list[str] = Field(default_factory=lambda: ["learned", "custom", "colorful"])


class LearnedPreferenceRule(BaseModel):
    id: str
    stage: Literal["script", "storyboard", "style", "general"] = "general"
    rule_text: str
    created_at: str
    last_used_at: str
    use_count: int = 1


def _learned_store_dir(storage_root: Path | None = None) -> Path:
    root = (storage_root or get_settings().storage_path).resolve()
    d = root / "learned_skills"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _parse_iso(ts: str | None) -> datetime:
    if not ts:
        return datetime.now(UTC)
    try:
        dt = datetime.fromisoformat(ts.replace("Z", "+00:00"))
        return dt if dt.tzinfo else dt.replace(tzinfo=UTC)
    except Exception:  # noqa: BLE001
        return datetime.now(UTC)


def _load_json_dict(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:  # noqa: BLE001
        return {}


def record_learned_preference(
    rule_text: str,
    *,
    stage: Literal["script", "storyboard", "style", "general"] = "general",
    storage_root: Path | None = None,
) -> LearnedPreferenceRule | None:
    """Save or refresh a concise reusable editing preference learned from a user's prompt."""
    cleaned = " ".join(rule_text.strip().split())
    if len(cleaned) < 6:
        return None
    store = _learned_store_dir(storage_root)
    mem_file = store / "learned_memory.json"
    raw = _load_json_dict(mem_file)
    rules = [LearnedPreferenceRule.model_validate(r) for r in raw.get("rules", [])]

    now_iso = datetime.now(UTC).isoformat()
    norm_new = re.sub(r"[^a-z0-9 ]", "", cleaned.lower())
    for idx, existing in enumerate(rules):
        norm_ex = re.sub(r"[^a-z0-9 ]", "", existing.rule_text.lower())
        if norm_ex == norm_new or (len(norm_new) > 16 and norm_new in norm_ex):
            updated = existing.model_copy(update={"last_used_at": now_iso, "use_count": existing.use_count + 1})
            rules[idx] = updated
            mem_file.write_text(
                json.dumps({"rules": [r.model_dump(mode="json") for r in rules]}, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            return updated

    new_rule = LearnedPreferenceRule(
        id=f"pref_{uuid.uuid4().hex[:8]}",
        stage=stage,
        rule_text=cleaned[:240],
        created_at=now_iso,
        last_used_at=now_iso,
        use_count=1,
    )
    rules.append(new_rule)
    # Cap at 40 most recent rules so prompt context stays ultra-lean
    rules = sorted(rules, key=lambda r: r.last_used_at, reverse=True)[:40]
    mem_file.write_text(
        json.dumps({"rules": [r.model_dump(mode="json") for r in rules]}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return new_rule


def get_active_preferences_prompt(
    *,
    stage: Literal["script", "storyboard", "style", "general"] | None = None,
    touch_usage: bool = True,
    storage_root: Path | None = None,
) -> str:
    """Return active learned user preferences formatted for AI stage prompts."""
    store = _learned_store_dir(storage_root)
    mem_file = store / "learned_memory.json"
    raw = _load_json_dict(mem_file)
    rules = [LearnedPreferenceRule.model_validate(r) for r in raw.get("rules", [])]
    if not rules:
        return ""

    matched = [r for r in rules if stage is None or r.stage in (stage, "general", "style")]
    if not matched:
        return ""

    if touch_usage:
        now_iso = datetime.now(UTC).isoformat()
        matched_ids = {r.id for r in matched[:10]}
        updated_all = [r.model_copy(update={"last_used_at": now_iso}) if r.id in matched_ids else r for r in rules]
        mem_file.write_text(
            json.dumps({"rules": [r.model_dump(mode="json") for r in updated_all]}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    return "\n".join(f"- [{r.stage.upper()}] {r.rule_text}" for r in matched[:10])


def _extract_colors_from_reference_media(ref_path: Path) -> tuple[str, str, str]:
    """Sample background, primary vibrant accent, and secondary accent hex from an image or video frame."""
    frame: np.ndarray | None = None
    ext = ref_path.suffix.lower()
    if ext in (".mp4", ".mov", ".webm", ".mkv", ".avi"):
        cap = cv2.VideoCapture(str(ref_path))
        if cap.isOpened():
            total = max(1, int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 1))
            cap.set(cv2.CAP_PROP_POS_FRAMES, total // 3)
            ok, fr = cap.read()
            if ok and fr is not None:
                frame = fr
            cap.release()
    else:
        frame = cv2.imread(str(ref_path))

    if frame is None or frame.size == 0:
        return "#0f172a", "#facc15", "#ec4899"

    small = cv2.resize(frame, (80, 80), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    px = small.reshape(-1, 3)
    sat = hsv[:, :, 1].reshape(-1)
    val = hsv[:, :, 2].reshape(-1)

    dark_mask = val < 90
    if np.any(dark_mask):
        b, g, r = [int(x) for x in np.median(px[dark_mask], axis=0)]
        bg_hex = f"#{r:02x}{g:02x}{b:02x}"
    else:
        bg_hex = "#111827"

    vivid_mask = (sat > 95) & (val > 95)
    if np.any(vivid_mask):
        vivid_px = px[vivid_mask]
        b1, g1, r1 = [int(x) for x in np.percentile(vivid_px, 75, axis=0)]
        b2, g2, r2 = [int(x) for x in np.percentile(vivid_px, 25, axis=0)]
        acc_hex = f"#{r1:02x}{g1:02x}{b1:02x}"
        sec_hex = f"#{r2:02x}{g2:02x}{b2:02x}"
        if acc_hex == sec_hex:
            sec_hex = "#38bdf8"
        return bg_hex, acc_hex, sec_hex

    return bg_hex, "#facc15", "#ec4899"


def _write_learned_plugin_files(
    plugin_dir: Path,
    effect_id: str,
    blueprint: LearnedStyleBlueprint,
) -> None:
    plugin_dir.mkdir(parents=True, exist_ok=True)
    bp_file = plugin_dir / "blueprint.json"
    bp_file.write_text(json.dumps(blueprint.model_dump(mode="json"), ensure_ascii=False, indent=2), encoding="utf-8")

    manifest = {
        "id": effect_id,
        "version": "1.0.0",
        "name": f"Learned: {blueprint.skill_name[:48]}",
        "category": "ui_graphic",
        "engine": "ffmpeg_cv",
        "default_track": "motion_graphics",
        "ai_summary": blueprint.ai_summary[:220],
        "ai_usage_guidelines": (
            f"Custom user-learned graphic style ({blueprint.layout_archetype}). "
            "Use when matching the user's preferred custom/reference visual look."
        ),
        "tags": list(dict.fromkeys(["learned", "custom", *blueprint.tags]))[:8],
        "visual_requirements": {
            "requires_face_track": False,
            "requires_subject_mask": False,
            "prefers_negative_space": True,
            "supports_3d": False,
        },
        "recommended_sfx": ["ui_pop", "whoosh_soft"],
        "constraints": {
            "min_duration_sec": 0.8,
            "max_duration_sec": 12.0,
            "mutually_exclusive_categories": [],
        },
        "parameters_schema": {
            "type": "object",
            "properties": {
                "headline": {"type": "string", "default": blueprint.sample_headline},
                "subtitle": {"type": "string", "default": ""},
                "badge_text": {"type": "string", "default": blueprint.badge_label},
                "accent_color": {"type": "string", "default": blueprint.accent_hex},
                "secondary_color": {"type": "string", "default": blueprint.secondary_hex},
                "bg_color": {"type": "string", "default": blueprint.bg_hex},
                "text_color": {"type": "string", "default": blueprint.text_hex},
            },
        },
        "preview_metadata": {"accent_color": blueprint.accent_hex, "icon": "sparkles"},
    }
    (plugin_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    renderer_code = '''"""Auto-generated Zero-Touch renderer for user-learned graphic skill."""

from __future__ import annotations

from pathlib import Path
from PIL import Image

from app.core.learned_preset_engine import render_learned_blueprint_rgba
from app.core.render_primitives import EffectRenderContext

_BLUEPRINT = Path(__file__).resolve().parent / "blueprint.json"


def draw_overlay_rgba(canvas: Image.Image, progress: float, frame_idx: int, event, context: EffectRenderContext):
    render_learned_blueprint_rgba(canvas, progress, frame_idx, event, context, _BLUEPRINT)
'''
    (plugin_dir / "renderer.py").write_text(renderer_code, encoding="utf-8")


def synthesize_learned_graphic_skill(
    *,
    prompt: str,
    reference_paths: list[Path] | None = None,
    project_id: str | None = None,
    registry: EffectRegistry | None = None,
    storage_root: Path | None = None,
    provider: AIProvider | None = None,
) -> dict[str, Any]:
    """Create a real Zero-Touch `effects_registry/learned_<slug>/` plugin from a prompt + optional image/video refs."""
    reg = registry or get_effect_registry()
    store = _learned_store_dir(storage_root)
    ledger_file = store / "usage_ledger.json"
    ledger = _load_json_dict(ledger_file)
    skills_map = ledger.get("skills", {}) if isinstance(ledger.get("skills"), dict) else {}

    valid_refs = [Path(p) for p in (reference_paths or []) if p and Path(p).is_file()]
    bg_h, acc_h, sec_h = ("#0f172a", "#facc15", "#ec4899")
    if valid_refs:
        bg_h, acc_h, sec_h = _extract_colors_from_reference_media(valid_refs[0])

    # Heuristic archetype fallback from prompt keywords (instant in Mock/offline mode!)
    low_p = prompt.lower()
    arch: Any = "neon_callout_card"
    font_r: Any = "sans_bold"
    if any(w in low_p for w in ("glass", "frosted", "blur", "quote")):
        arch = "glass_quote_banner"
        font_r = "serif_italic"
    elif any(w in low_p for w in ("vs", "versus", "compare", "split")):
        arch = "split_versus_card"
    elif any(w in low_p for w in ("sketch", "hand", "draw", "doodle", "note")):
        arch = "handdrawn_sketch_note"
        font_r = "script"
    elif any(w in low_p for w in ("hud", "cyber", "tech", "frame")):
        arch = "cyber_hud_frame"
        font_r = "display_condensed"
    elif any(w in low_p for w in ("pill", "stat", "number", "badge")):
        arch = "floating_stat_pill"

    blueprint = LearnedStyleBlueprint(
        skill_name=" ".join(re.findall(r"[A-Za-z0-9]+", prompt)[:4]).title() or "Custom Style Card",
        ai_summary=f"Learned from user prompt/reference: {prompt[:140]}",
        layout_archetype=arch,
        bg_hex=bg_h,
        accent_hex=acc_h,
        secondary_hex=sec_h,
        font_role=font_r,
    )

    settings = get_settings()
    ai = provider or get_ai_provider()
    if ai.__class__.__name__ != "MockAIProvider" and settings.ai_provider.lower() != "mock":
        handles = []
        try:
            with api_cost_context(project_id or "global_skills", "skill_synthesis"):
                for rp in valid_refs[:2]:
                    ext = rp.suffix.lower()
                    mime = "video/mp4" if ext in (".mp4", ".mov", ".webm") else "image/jpeg"
                    handles.append(ai.upload_media(rp, mime_type=mime))
                blueprint = ai.generate_structured(
                    system_prompt=(
                        "You are a Motion Graphics Design Engineer. Extract a crisp `LearnedStyleBlueprint` "
                        "matching the user's prompt and any attached reference image/video (exact hex colors, "
                        "layout archetype, entrance motion, font role, and short badge label)."
                    ),
                    user_prompt=f"Design a reusable motion graphic skill for: {prompt}",
                    response_model=LearnedStyleBlueprint,
                    model=settings.gemini_model_storyboard,
                    media=handles if handles else None,
                    max_retries=2,
                )
        except Exception:  # noqa: BLE001
            pass
        finally:
            for h_i in handles:
                ai.cleanup_media(h_i)

    slug_raw = re.sub(r"[^a-z0-9]+", "_", blueprint.skill_name.lower()).strip("_")[:20] or "style"
    effect_id = f"learned_{slug_raw}_{uuid.uuid4().hex[:6]}"
    plugin_dir = reg.registry_dir / effect_id
    _write_learned_plugin_files(plugin_dir, effect_id, blueprint)
    reg.reload()

    now_iso = datetime.now(UTC).isoformat()
    skills_map[effect_id] = {
        "effect_id": effect_id,
        "name": blueprint.skill_name,
        "layout_archetype": blueprint.layout_archetype,
        "accent_hex": blueprint.accent_hex,
        "secondary_hex": blueprint.secondary_hex,
        "source_prompt": prompt[:240],
        "reference_files": [str(p) for p in valid_refs],
        "created_at": now_iso,
        "last_used_at": now_iso,
        "use_count": 1,
        "preview_gif_url": f"/api/effects/{effect_id}/preview.gif",
    }
    ledger_file.write_text(json.dumps({"skills": skills_map}, ensure_ascii=False, indent=2), encoding="utf-8")
    # Automatically generate a looping sample preview GIF for every newly added learned skill ($0 local!)
    try:
        from app.services.plugin_previews import ensure_plugin_preview_gif

        ensure_plugin_preview_gif(effect_id, registry=reg, force_refresh=True)
    except Exception:  # noqa: BLE001
        pass
    return skills_map[effect_id]


def record_skill_usage(
    effect_ids: list[str],
    *,
    storage_root: Path | None = None,
) -> None:
    """Update `last_used_at` and `use_count` whenever any `learned_*` skill is used in an edit or render."""
    learned_used = [eid for eid in effect_ids if eid.startswith("learned_")]
    if not learned_used:
        return
    store = _learned_store_dir(storage_root)
    ledger_file = store / "usage_ledger.json"
    ledger = _load_json_dict(ledger_file)
    skills_map = ledger.get("skills", {}) if isinstance(ledger.get("skills"), dict) else {}
    now_iso = datetime.now(UTC).isoformat()
    changed = False
    for eid in set(learned_used):
        if eid in skills_map:
            skills_map[eid]["last_used_at"] = now_iso
            skills_map[eid]["use_count"] = int(skills_map[eid].get("use_count", 0)) + 1
            changed = True
    if changed:
        ledger_file.write_text(json.dumps({"skills": skills_map}, ensure_ascii=False, indent=2), encoding="utf-8")


def list_learned_skills_and_rules(
    *,
    max_idle_days: float = DEFAULT_MAX_IDLE_DAYS,
    storage_root: Path | None = None,
    registry: EffectRegistry | None = None,
) -> dict[str, Any]:
    store = _learned_store_dir(storage_root)
    reg = registry or get_effect_registry()
    ledger = _load_json_dict(store / "usage_ledger.json")
    skills_map = ledger.get("skills", {}) if isinstance(ledger.get("skills"), dict) else {}
    mem_raw = _load_json_dict(store / "learned_memory.json")
    rules = mem_raw.get("rules", []) if isinstance(mem_raw.get("rules"), list) else []

    now = datetime.now(UTC)
    skills_out = []
    for eid, meta in skills_map.items():
        if not (reg.registry_dir / eid).is_dir():
            continue
        idle_days = max(0.0, (now - _parse_iso(meta.get("last_used_at"))).total_seconds() / 86400.0)
        skills_out.append(
            {
                **meta,
                "idle_days": round(idle_days, 1),
                "days_until_auto_remove": round(max(0.0, max_idle_days - idle_days), 1),
            }
        )
    return {
        "auto_cleanup_idle_days": max_idle_days,
        "skills": sorted(skills_out, key=lambda x: x.get("last_used_at", ""), reverse=True),
        "preference_rules": rules,
    }


def prune_unused_skills_and_memories(
    *,
    max_idle_days: float = DEFAULT_MAX_IDLE_DAYS,
    storage_root: Path | None = None,
    registry: EffectRegistry | None = None,
    now_override: datetime | None = None,
) -> dict[str, Any]:
    """Delete any `learned_*` graphic skill, preference rule, or orphan ref unused for >= `max_idle_days` (60 days)."""
    store = _learned_store_dir(storage_root)
    reg = registry or get_effect_registry()
    now = now_override or datetime.now(UTC)
    cutoff = now - timedelta(days=max_idle_days)

    ledger_file = store / "usage_ledger.json"
    ledger = _load_json_dict(ledger_file)
    skills_map: dict[str, Any] = ledger.get("skills", {}) if isinstance(ledger.get("skills"), dict) else {}

    removed_skills: list[str] = []
    kept_skills: dict[str, Any] = {}

    # Check ledger-tracked `learned_*` plugins
    for eid, meta in skills_map.items():
        if not eid.startswith("learned_"):
            continue
        last_dt = _parse_iso(meta.get("last_used_at") or meta.get("created_at"))
        p_dir = reg.registry_dir / eid
        if last_dt <= cutoff:
            if p_dir.is_dir():
                shutil.rmtree(p_dir, ignore_errors=True)
            for ref_str in meta.get("reference_files") or []:
                rp = Path(ref_str)
                if rp.is_file() and "references" in rp.parts:
                    rp.unlink(missing_ok=True)
            removed_skills.append(eid)
        elif p_dir.is_dir():
            kept_skills[eid] = meta

    # Also sweep any untracked `learned_*` directories on disk whose mtime is older than cutoff
    if reg.registry_dir.is_dir():
        for entry in reg.registry_dir.iterdir():
            if entry.is_dir() and entry.name.startswith("learned_") and entry.name not in kept_skills:
                if entry.name in removed_skills:
                    continue
                mtime = datetime.fromtimestamp(entry.stat().st_mtime, tz=UTC)
                if mtime <= cutoff:
                    shutil.rmtree(entry, ignore_errors=True)
                    removed_skills.append(entry.name)

    ledger_file.write_text(json.dumps({"skills": kept_skills}, ensure_ascii=False, indent=2), encoding="utf-8")

    # Prune stale learned preference rules unused for >= `max_idle_days`
    mem_file = store / "learned_memory.json"
    mem_raw = _load_json_dict(mem_file)
    rules = [LearnedPreferenceRule.model_validate(r) for r in mem_raw.get("rules", [])]
    kept_rules = [r for r in rules if _parse_iso(r.last_used_at) > cutoff]
    removed_rules_count = len(rules) - len(kept_rules)
    mem_file.write_text(
        json.dumps({"rules": [r.model_dump(mode="json") for r in kept_rules]}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    if removed_skills:
        reg.reload()

    return {
        "removed_skills": removed_skills,
        "removed_rules_count": removed_rules_count,
        "remaining_skills_count": len(kept_skills),
        "remaining_rules_count": len(kept_rules),
        "max_idle_days": max_idle_days,
    }
