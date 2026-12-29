"""Automated Instagram Trend Scout & Self-Verifying Zero-Touch Effect Skill Forge.

Uses Cloud Director (Gemini) + Local GPU LLM (Ollama) to discover trending Instagram Reels / Shorts
visual styles, synthesize complete Zero-Touch plugins (`effects_registry/trend_<slug>/` with
`manifest.json`, GPU-ready Remotion `Component.tsx`, and headless Python `renderer.py`), and verify
every generated plugin through a 3-stage sandbox gate (Schema -> Live Frame Render -> Registry Sync)
with automatic rollback on failure.
"""

from __future__ import annotations

import importlib.util
import json
import re
import shutil
import subprocess
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import numpy as np
from PIL import Image
from pydantic import BaseModel, Field

from app.ai import AIProvider, get_ai_provider
from app.ai.ollama_provider import get_local_llm_provider
from app.config import REPO_ROOT, get_settings
from app.core.cost_tracker import api_cost_context
from app.core.hardware_profile import get_hardware_profile
from app.core.render_primitives import EffectRenderContext
from app.schemas.composition import CompositionEvent, EventPosition
from app.schemas.effect_manifest import EffectManifest
from app.services.effect_registry import EffectRegistry, get_effect_registry
from app.services.hybrid_creative_copilot import load_aesthetic_dna_history

TrendArchetype = Literal[
    "liquid_glass_morph",
    "stop_motion_collage",
    "kinetic_3d_ribbon",
    "editorial_magazine_tear",
    "cyber_hud_frame",
    "split_versus_card",
    "glass_quote_banner",
    "neon_callout_card",
]


class TrendSkillBlueprint(BaseModel):
    trend_title: str = Field(..., min_length=3, max_length=60)
    niche: str = Field(default="general")
    trend_source_note: str = Field(default="Current Instagram Reels kinetic motion trend")
    ai_summary: str = Field(..., min_length=10, max_length=220)
    layout_archetype: TrendArchetype = "liquid_glass_morph"
    engine: Literal["remotion_2d", "remotion_3d"] = "remotion_2d"
    bg_hex: str = "#0b1120"
    accent_hex: str = "#38bdf8"
    secondary_hex: str = "#a855f7"
    text_hex: str = "#ffffff"
    corner_radius: int = Field(default=28, ge=4, le=44)
    entrance_motion: Literal["spring_pop", "slide_up", "zoom_snap", "sweep_right"] = "spring_pop"
    font_role: Literal["sans_bold", "serif_italic", "script", "display_condensed"] = "sans_bold"
    badge_label: str = "TRENDING"
    sample_headline: str = "SCROLL STOPPER"
    tags: list[str] = Field(default_factory=lambda: ["trending", "instagram", "auto_forged"])


class _TrendBatchProposal(BaseModel):
    skills: list[TrendSkillBlueprint] = Field(default_factory=list)


# Curated high-craft Instagram Reels / Shorts trend seeds across niches (guarantees instant, crisp results even offline!)
CURATED_IG_TREND_SEEDS: list[dict[str, Any]] = [
    {
        "seed_id": "ig_liquid_aurora_pill",
        "trend_title": "Liquid Aurora Glass Pill",
        "niche": "tech",
        "trend_source_note": "iOS 26 / Apple Keynote translucent refractive pill cards trending on tech & AI reels",
        "ai_summary": "Translucent liquid-glass pill with aurora cyan-indigo rim sweep and bouncy spring reveal.",
        "layout_archetype": "liquid_glass_morph",
        "engine": "remotion_2d",
        "bg_hex": "#071121",
        "accent_hex": "#22d3ee",
        "secondary_hex": "#818cf8",
        "text_hex": "#f8fafc",
        "corner_radius": 34,
        "entrance_motion": "spring_pop",
        "font_role": "sans_bold",
        "badge_label": "AI INSIGHT",
        "sample_headline": "10X FASTER FLOW",
        "tags": ["trending", "instagram", "liquid_glass", "tech"],
    },
    {
        "seed_id": "ig_stopmotion_zine_cutout",
        "trend_title": "Stop-Motion Zine Cutout",
        "niche": "storytelling",
        "trend_source_note": "12fps tactile paper magazine cutout & yellow highlighter swipe trending on creator storytelling reels",
        "ai_summary": "Hand-cut cream zine card animated at 12fps stop-motion with vivid coral highlighter sweep.",
        "layout_archetype": "stop_motion_collage",
        "engine": "remotion_2d",
        "bg_hex": "#fdf8ec",
        "accent_hex": "#fb7185",
        "secondary_hex": "#facc15",
        "text_hex": "#18181b",
        "corner_radius": 6,
        "entrance_motion": "zoom_snap",
        "font_role": "serif_italic",
        "badge_label": "PLOT TWIST",
        "sample_headline": "WAIT FOR THIS",
        "tags": ["trending", "instagram", "collage", "stop_motion", "storytelling"],
    },
    {
        "seed_id": "ig_prism_3d_stat_stack",
        "trend_title": "3D Neon Prism Stat Stack",
        "niche": "business",
        "trend_source_note": "Layered 3D perspective prism cards with orbiting neon accents trending on founder & finance reels",
        "ai_summary": "3D depth-extruded emerald-gold prism stack tilting in perspective for bold revenue & growth stats.",
        "layout_archetype": "kinetic_3d_ribbon",
        "engine": "remotion_3d",
        "bg_hex": "#07130f",
        "accent_hex": "#10b981",
        "secondary_hex": "#facc15",
        "text_hex": "#ffffff",
        "corner_radius": 24,
        "entrance_motion": "spring_pop",
        "font_role": "display_condensed",
        "badge_label": "GROWTH STAT",
        "sample_headline": "3.4X REVENUE JUMP",
        "tags": ["trending", "instagram", "3d", "business", "prism"],
    },
    {
        "seed_id": "ig_editorial_magazine_flash",
        "trend_title": "Vogue Editorial Magazine Tear",
        "niche": "luxury",
        "trend_source_note": "High-fashion dark obsidian editorial magazine tear with champagne gold highlight trending on luxury reels",
        "ai_summary": "Minimalist high-fashion dark magazine cutout with champagne gold highlighter swipe and bold serif title.",
        "layout_archetype": "editorial_magazine_tear",
        "engine": "remotion_2d",
        "bg_hex": "#12100e",
        "accent_hex": "#eab308",
        "secondary_hex": "#f4f4f5",
        "text_hex": "#fafaf9",
        "corner_radius": 8,
        "entrance_motion": "slide_up",
        "font_role": "serif_italic",
        "badge_label": "EDITION 01",
        "sample_headline": "PURE CRAFTSMANSHIP",
        "tags": ["trending", "instagram", "luxury", "editorial"],
    },
    {
        "seed_id": "ig_split_reality_vs",
        "trend_title": "Viral Split-Reality Versus",
        "niche": "fitness",
        "trend_source_note": "High-contrast dual-pill comparison card (Myth vs Reality / Before vs After) trending on coaching reels",
        "ai_summary": "Punchy dual-column comparison card contrasting old vs new approaches with electric lime & crimson edges.",
        "layout_archetype": "split_versus_card",
        "engine": "remotion_2d",
        "bg_hex": "#09090b",
        "accent_hex": "#84cc16",
        "secondary_hex": "#f43f5e",
        "text_hex": "#ffffff",
        "corner_radius": 20,
        "entrance_motion": "sweep_right",
        "font_role": "display_condensed",
        "badge_label": "MYTH VS FACT",
        "sample_headline": "OLD WAY | SMART WAY",
        "tags": ["trending", "instagram", "versus", "comparison"],
    },
    {
        "seed_id": "ig_telemetry_hud_pulse",
        "trend_title": "Cyber Telemetry HUD Pulse",
        "niche": "automotive",
        "trend_source_note": "Precision camera viewfinder & telemetry corner-bracket overlay trending on EV, gadget, and camera reels",
        "ai_summary": "Sci-fi telemetry viewfinder brackets with razor-sharp corner ticks for product specs and live demos.",
        "layout_archetype": "cyber_hud_frame",
        "engine": "remotion_2d",
        "bg_hex": "#030712",
        "accent_hex": "#06b6d4",
        "secondary_hex": "#f97316",
        "text_hex": "#f1f5f9",
        "corner_radius": 10,
        "entrance_motion": "zoom_snap",
        "font_role": "display_condensed",
        "badge_label": "LIVE SPEC",
        "sample_headline": "0-100 IN 3.1S",
        "tags": ["trending", "instagram", "hud", "product", "automotive"],
    },
]


def _forge_ledger_path(storage_root: Path | None = None) -> Path:
    root = (storage_root or get_settings().storage_path).resolve()
    d = root / "learned_skills"
    d.mkdir(parents=True, exist_ok=True)
    return d / "trend_forge_ledger.json"


def _load_forge_ledger(storage_root: Path | None = None) -> dict[str, Any]:
    path = _forge_ledger_path(storage_root)
    if not path.is_file():
        return {"skills": {}}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {"skills": {}}
    except Exception:  # noqa: BLE001
        return {"skills": {}}


def _build_remotion_tsx_for_blueprint(bp: TrendSkillBlueprint) -> str:
    """Generate a clean, type-safe GPU-accelerated Remotion `Component.tsx` for a forged trend blueprint."""
    is_stop_motion = bp.layout_archetype in ("stop_motion_collage", "editorial_magazine_tear")
    is_3d_prism = bp.layout_archetype == "kinetic_3d_ribbon"
    is_glass = bp.layout_archetype in ("liquid_glass_morph", "glass_quote_banner", "neon_callout_card")

    return f'''import React from "react";
import {{ interpolate, spring }} from "remotion";
import type {{ EffectComponentProps }} from "@renderer/types";

export const EffectComponent: React.FC<EffectComponentProps> = ({{
  event,
  frame,
  durationInFrames,
  fps,
  width,
  height,
}}) => {{
  const params = event.parameters || {{}};
  const headline = String(params.headline || params.title || {json.dumps(bp.sample_headline)});
  const subtitle = String(params.subtitle || "");
  const badgeText = String(params.badge_text || {json.dumps(bp.badge_label)}).toUpperCase();
  const accent = String(params.accent_color || {json.dumps(bp.accent_hex)});
  const secondary = String(params.secondary_color || {json.dumps(bp.secondary_hex)});
  const bg = String(params.bg_color || {json.dumps(bp.bg_hex)});
  const textColor = String(params.text_color || {json.dumps(bp.text_hex)});

  const enter = spring({{ frame, fps, config: {{ damping: 13, stiffness: 170, mass: 0.65 }} }});
  const exitFrames = Math.max(5, Math.round(fps * 0.2));
  const exitOpacity = interpolate(
    frame,
    [Math.max(0, durationInFrames - exitFrames), durationInFrames],
    [1, 0],
    {{ extrapolateLeft: "clamp", extrapolateRight: "clamp" }}
  );
  const progress = durationInFrames > 1 ? frame / (durationInFrames - 1) : 0;
  const isPortrait = height > width;
  const cardW = Math.round(width * (isPortrait ? 0.82 : 0.45));
  const cx = (event.position?.x_norm ?? 0.5) * width;
  const cy = (event.position?.y_norm ?? (isPortrait ? 0.22 : 0.24)) * height;

  const qStep = Math.floor((frame / Math.max(1, fps)) * 12);
  const rotDeg = {"[-1.6, 1.4, -0.8, 1.8][qStep % 4]" if is_stop_motion else "0"};
  const tiltY = {"Math.sin(progress * Math.PI * 2) * 10" if is_3d_prism else "Math.sin(progress * Math.PI * 2) * 4"};
  const sheenX = interpolate(progress, [0, 1], [-45, 145]);

  return (
    <div
      style={{{{
        position: "absolute",
        left: cx,
        top: cy,
        width: cardW,
        transform: `translate(-50%, -50%) perspective(1100px) rotateY(${{tiltY}}deg) rotate(${{rotDeg}}deg) scale(${{0.72 + 0.28 * enter}})`,
        opacity: Math.min(1, enter) * exitOpacity,
        borderRadius: {int(bp.corner_radius)},
        padding: isPortrait ? "22px 26px" : "20px 28px",
        background: {("`linear-gradient(135deg, ${bg}cc, ${bg}88)`" if is_glass else "bg")},
        backdropFilter: {('"blur(22px) saturate(160%)"' if is_glass else '"none"')},
        border: `3px solid ${{accent}}`,
        boxShadow: {("`10px 10px 0px #0f172a`" if is_stop_motion else "`0 20px 56px rgba(0,0,0,0.48), 0 0 36px ${accent}55`")},
        overflow: "hidden",
        fontFamily: {('"Georgia, serif"' if bp.font_role == "serif_italic" else '"system-ui, -apple-system, sans-serif"')},
      }}}}
    >
      {('<div style={{ position: "absolute", inset: -20, background: `linear-gradient(115deg, transparent 38%, rgba(255,255,255,0.24) 50%, transparent 64%)`, transform: `translateX(${sheenX}%)`, pointerEvents: "none" }} />' if is_glass else "")}
      {{badgeText ? (
        <div
          style={{{{
            display: "inline-block",
            padding: "4px 13px",
            borderRadius: 999,
            background: secondary,
            color: "#09090b",
            fontWeight: 900,
            fontSize: isPortrait ? 16 : 14,
            letterSpacing: "0.08em",
            marginBottom: 10,
          }}}}
        >
          {{badgeText}}
        </div>
      ) : null}}
      <div
        style={{{{
          color: textColor,
          fontWeight: 900,
          fontStyle: {('"italic"' if bp.font_role == "serif_italic" else '"normal"')},
          fontSize: isPortrait ? 44 : 36,
          lineHeight: 1.08,
          textShadow: {('"none"' if is_stop_motion else "`0 4px 24px ${accent}66`")},
        }}}}
      >
        {{headline}}
      </div>
      {{subtitle ? (
        <div style={{{{ marginTop: 8, color: accent, fontWeight: 700, fontSize: isPortrait ? 22 : 18 }}}}>
          {{subtitle}}
        </div>
      ) : null}}
    </div>
  );
}};

export default EffectComponent;
'''


def _write_trend_plugin_files(plugin_dir: Path, effect_id: str, bp: TrendSkillBlueprint) -> None:
    plugin_dir.mkdir(parents=True, exist_ok=True)
    bp_dict = bp.model_dump(mode="json")
    bp_dict["skill_name"] = bp.trend_title
    (plugin_dir / "blueprint.json").write_text(json.dumps(bp_dict, ensure_ascii=False, indent=2), encoding="utf-8")

    manifest = {
        "id": effect_id,
        "version": "1.0.0",
        "name": f"Trend: {bp.trend_title[:48]}",
        "category": "3d_object" if bp.engine == "remotion_3d" else "ui_graphic",
        "engine": bp.engine,
        "default_track": "3d_objects" if bp.engine == "remotion_3d" else "motion_graphics",
        "ai_summary": bp.ai_summary[:220],
        "ai_usage_guidelines": (
            f"Auto-forged Instagram trend skill ({bp.layout_archetype}, niche={bp.niche}). "
            f"Inspiration: {bp.trend_source_note[:160]}"
        ),
        "tags": list(dict.fromkeys(["trending", "instagram", "auto_forged", bp.niche, *bp.tags]))[:8],
        "visual_requirements": {
            "requires_face_track": False,
            "requires_subject_mask": False,
            "prefers_negative_space": True,
            "supports_3d": bp.engine == "remotion_3d" or bp.layout_archetype in ("liquid_glass_morph", "kinetic_3d_ribbon"),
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
                "headline": {"type": "string", "default": bp.sample_headline},
                "subtitle": {"type": "string", "default": ""},
                "badge_text": {"type": "string", "default": bp.badge_label},
                "accent_color": {"type": "string", "default": bp.accent_hex},
                "secondary_color": {"type": "string", "default": bp.secondary_hex},
                "bg_color": {"type": "string", "default": bp.bg_hex},
                "text_color": {"type": "string", "default": bp.text_hex},
            },
        },
        "preview_metadata": {"accent_color": bp.accent_hex, "icon": "flame"},
    }
    (plugin_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    (plugin_dir / "Component.tsx").write_text(_build_remotion_tsx_for_blueprint(bp), encoding="utf-8")

    renderer_code = '''"""Auto-forged Zero-Touch headless Pillow renderer for Instagram trend skill."""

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


def verify_forged_plugin(plugin_dir: Path, effect_id: str, registry: EffectRegistry) -> tuple[bool, list[str]]:
    """3-stage verification gate: (1) strict Manifest + Registry load, (2) live RGBA frame render, (3) non-empty pixels."""
    checks: list[str] = []
    manifest_file = plugin_dir / "manifest.json"
    renderer_file = plugin_dir / "renderer.py"
    tsx_file = plugin_dir / "Component.tsx"
    if not (manifest_file.is_file() and renderer_file.is_file() and tsx_file.is_file()):
        return False, ["Missing required plugin files (manifest.json / renderer.py / Component.tsx)"]

    # Gate 1: Pydantic EffectManifest schema validation
    try:
        raw = json.loads(manifest_file.read_text(encoding="utf-8"))
        manifest = EffectManifest.model_validate(raw)
        if manifest.id != effect_id:
            return False, [f"Manifest id mismatch: {manifest.id} != {effect_id}"]
        checks.append("schema_ok")
    except Exception as exc:  # noqa: BLE001
        return False, [f"Schema validation failed: {exc}"]

    # Gate 2: Live headless test-frame render & non-empty alpha assertion
    try:
        spec = importlib.util.spec_from_file_location(f"verify_{effect_id}", str(renderer_file))
        if spec is None or spec.loader is None:
            return False, ["Could not load renderer.py module spec"]
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        draw_fn = getattr(mod, "draw_overlay_rgba", None)
        if not callable(draw_fn):
            return False, ["renderer.py missing draw_overlay_rgba"]

        canvas = Image.new("RGBA", (540, 960), (0, 0, 0, 0))
        dummy_bg = np.full((960, 540, 3), 24, dtype=np.uint8)
        ev = CompositionEvent(
            event_id=f"test_{effect_id}",
            effect_id=effect_id,
            track=manifest.default_track,
            start_sec=0.0,
            end_sec=2.0,
            position=EventPosition(anchor="top_band", x_norm=0.5, y_norm=0.22, scale=1.0, rotation_deg=0.0),
            parameters={
                "headline": "VERIFY RENDER",
                "subtitle": "GPU TREND TEST",
                "badge_text": "LIVE",
            },
        )
        ctx = EffectRenderContext(width=540, height=960, fps=30.0, duration_sec=2.0, current_frame_bgr=dummy_bg)
        draw_fn(canvas, 0.5, 15, ev, ctx)
        arr = np.asarray(canvas)
        nonzero_alpha = int(np.count_nonzero(arr[:, :, 3] > 20))
        if nonzero_alpha < 500:
            return False, [f"Rendered test frame appears blank (nonzero alpha pixels={nonzero_alpha})"]
        checks.append(f"render_ok({nonzero_alpha}px)")
    except Exception as exc:  # noqa: BLE001
        return False, [f"Live frame render failed: {exc}"]

    # Gate 3: Registry reload check
    try:
        registry.reload()
        if registry.get(effect_id) is None:
            return False, ["EffectRegistry.reload() did not discover the new plugin"]
        checks.append("registry_ok")
    except Exception as exc:  # noqa: BLE001
        return False, [f"Registry reload failed: {exc}"]

    return True, checks


def _sync_remotion_registry_quietly() -> bool:
    """Run `renderer/scripts/sync-registry.mjs` so Remotion immediately discovers newly forged `Component.tsx`."""
    script = REPO_ROOT / "renderer" / "scripts" / "sync-registry.mjs"
    if not script.is_file() or not shutil.which("node"):
        return False
    try:
        proc = subprocess.run(
            ["node", str(script)],
            cwd=str(REPO_ROOT / "renderer"),
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
        return proc.returncode == 0
    except Exception:  # noqa: BLE001
        return False


def _propose_trend_blueprints(
    *,
    niche: str,
    count: int,
    custom_trend_prompt: str = "",
    existing_ids: set[str],
    provider: AIProvider | None = None,
    use_local_llm: bool = True,
) -> tuple[list[TrendSkillBlueprint], str]:
    """Generate fresh trend blueprints using Cloud AI + Local GPU LLM fallback + curated IG trend seeds."""
    settings = get_settings()
    ai_source = "curated_ig_trends"
    proposed: list[TrendSkillBlueprint] = []

    ai: AIProvider | None = provider
    if ai is None:
        if settings.ai_provider.strip().lower() != "mock":
            # Prefer Local GPU Ollama ($0) when requested and running, or Cloud Gemini when configured
            local_ai = get_local_llm_provider(require_running=True) if use_local_llm else None
            if local_ai is not None and not custom_trend_prompt:
                ai = local_ai
                ai_source = f"local_gpu_ollama:{local_ai.default_model}"
            else:
                try:
                    ai = get_ai_provider()
                    ai_source = f"cloud:{settings.ai_provider}"
                except Exception:  # noqa: BLE001
                    ai = local_ai
                    if local_ai:
                        ai_source = f"local_gpu_ollama:{local_ai.default_model}"

    if ai is not None and ai.__class__.__name__ != "MockAIProvider":
        try:
            with api_cost_context("global_skills", "trend_skill_forge"):
                batch = ai.generate_structured(
                    system_prompt=(
                        "You are an Instagram Reels & Motion Design Trend Scout. Propose fresh, dramatically distinct "
                        "2026 short-form editing motion graphic skills (liquid glass, 12fps stop-motion paper collage, "
                        "3D prism depth cards, editorial magazine tears, cyber HUDs, versus pills). "
                        "Avoid duplicating existing effect IDs. Return strictly valid JSON."
                    ),
                    user_prompt=(
                        f"Create {count} distinct trending Instagram Reels motion graphic skill blueprints "
                        f"for niche='{niche}'. "
                        + (f"Specific user trend direction: {custom_trend_prompt}. " if custom_trend_prompt else "")
                        + f"Existing trend/learned IDs to NOT duplicate: {sorted(x for x in existing_ids if x.startswith(('trend_', 'learned_')))[:20]}"
                    ),
                    response_model=_TrendBatchProposal,
                    model=settings.gemini_model_storyboard,
                    max_retries=2,
                )
                proposed = list(batch.skills[:count])
        except Exception:  # noqa: BLE001
            proposed = []

    if not proposed:
        ai_source = "curated_ig_trends"
        low_niche = (niche or "auto").strip().lower()
        ordered = sorted(
            CURATED_IG_TREND_SEEDS,
            key=lambda s: (0 if (low_niche != "auto" and low_niche in str(s["niche"]).lower()) else 1, s["seed_id"]),
        )
        # Skip seeds whose slug already exists in effects_registry
        for seed in ordered:
            slug = re.sub(r"[^a-z0-9]+", "_", str(seed["trend_title"]).lower()).strip("_")[:22]
            if any(eid.startswith(f"trend_{slug}") for eid in existing_ids):
                continue
            bp = TrendSkillBlueprint.model_validate(seed)
            if custom_trend_prompt:
                short_name = " ".join(re.findall(r"[A-Za-z0-9]+", custom_trend_prompt)[:4]).title()
                if short_name:
                    bp = bp.model_copy(
                        update={
                            "trend_title": short_name,
                            "trend_source_note": f"Custom trend request: {custom_trend_prompt[:140]}",
                            "ai_summary": f"Trend-forged motion graphic for: {custom_trend_prompt[:140]}",
                        }
                    )
            proposed.append(bp)
            if len(proposed) >= count:
                break

    return proposed[:count], ai_source


def auto_forge_instagram_trend_skills(
    *,
    niche: str = "auto",
    count: int = 1,
    custom_trend_prompt: str = "",
    use_local_llm: bool = True,
    sync_remotion: bool = True,
    registry: EffectRegistry | None = None,
    storage_root: Path | None = None,
    provider: AIProvider | None = None,
) -> dict[str, Any]:
    """Scout Instagram editing trends, synthesize Zero-Touch plugins, run 3-stage verification, and register them."""
    reg = registry or get_effect_registry()
    existing_ids = {m.id for m in reg.list_effects()}
    capped_count = max(1, min(3, int(count)))

    blueprints, ai_source = _propose_trend_blueprints(
        niche=niche,
        count=capped_count,
        custom_trend_prompt=custom_trend_prompt,
        existing_ids=existing_ids,
        provider=provider,
        use_local_llm=use_local_llm,
    )

    ledger = _load_forge_ledger(storage_root)
    skills_map = ledger.get("skills", {}) if isinstance(ledger.get("skills"), dict) else {}
    forged: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []

    for bp in blueprints:
        slug_raw = re.sub(r"[^a-z0-9]+", "_", bp.trend_title.lower()).strip("_")[:22] or "reel_fx"
        effect_id = f"trend_{slug_raw}_{uuid.uuid4().hex[:5]}"
        plugin_dir = reg.registry_dir / effect_id
        _write_trend_plugin_files(plugin_dir, effect_id, bp)

        ok, checks = verify_forged_plugin(plugin_dir, effect_id, reg)
        if not ok:
            # Strict rollback: never leave an unverified plugin inside effects_registry/
            shutil.rmtree(plugin_dir, ignore_errors=True)
            reg.reload()
            rejected.append({"effect_id": effect_id, "name": bp.trend_title, "errors": checks})
            continue

        # Generate animated preview GIF ($0 local)
        try:
            from app.services.plugin_previews import ensure_plugin_preview_gif

            ensure_plugin_preview_gif(effect_id, registry=reg, force_refresh=True)
        except Exception:  # noqa: BLE001
            pass

        entry = {
            "effect_id": effect_id,
            "name": bp.trend_title,
            "niche": bp.niche,
            "engine": bp.engine,
            "layout_archetype": bp.layout_archetype,
            "accent_hex": bp.accent_hex,
            "secondary_hex": bp.secondary_hex,
            "trend_source_note": bp.trend_source_note,
            "ai_source": ai_source,
            "verification_checks": checks,
            "created_at": datetime.now(UTC).isoformat(),
            "preview_gif_url": f"/api/effects/{effect_id}/preview.gif",
        }
        skills_map[effect_id] = entry
        forged.append(entry)

    remotion_synced = _sync_remotion_registry_quietly() if (forged and sync_remotion) else False
    try:
        _forge_ledger_path(storage_root).write_text(
            json.dumps({"skills": skills_map}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
    except OSError:
        pass

    return {
        "ai_source": ai_source,
        "forged": forged,
        "rejected": rejected,
        "remotion_registry_synced": remotion_synced,
        "total_registered_effects": len(reg.list_effects()),
    }


def get_trend_forge_overview(
    *,
    registry: EffectRegistry | None = None,
    storage_root: Path | None = None,
) -> dict[str, Any]:
    """Return active forged trend skills, curated IG trend seeds, hardware capability summary, and Aesthetic DNA history."""
    reg = registry or get_effect_registry()
    ledger = _load_forge_ledger(storage_root)
    skills_map = ledger.get("skills", {}) if isinstance(ledger.get("skills"), dict) else {}
    live_ids = {m.id for m in reg.list_effects()}
    active_trend_skills = [v for k, v in skills_map.items() if k in live_ids]
    active_trend_skills.sort(key=lambda x: str(x.get("created_at") or ""), reverse=True)

    hw = get_hardware_profile()
    return {
        "total_effects": len(live_ids),
        "trend_skills": active_trend_skills,
        "curated_trend_seeds": [
            {
                "seed_id": s["seed_id"],
                "trend_title": s["trend_title"],
                "niche": s["niche"],
                "layout_archetype": s["layout_archetype"],
                "accent_hex": s["accent_hex"],
                "trend_source_note": s["trend_source_note"],
            }
            for s in CURATED_IG_TREND_SEEDS
        ],
        "aesthetic_dna_history": load_aesthetic_dna_history(storage_root=storage_root, limit=10),
        "creative_engine_mode": hw.creative_engine_mode,
        "active_local_llm": hw.active_local_llm,
        "gpu_tier": hw.gpu_tier,
    }
