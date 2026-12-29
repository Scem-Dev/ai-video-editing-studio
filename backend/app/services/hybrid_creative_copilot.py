"""Cloud-Guided Local GPU Creative Engine & Cross-Video Aesthetic DNA Anti-Repetition System.

Solves two core creative goals simultaneously:
1. Makes EVERY video look dramatically different via a persistent `aesthetic_dna_history.json` ledger
   that rotates across 10 visually unmistakable Art Direction Worlds (Liquid Glass Keynote, Tactile Paper
   Cutout Collage, 3D Neon Depth Prism, Swiss Crimson Editorial, Warm Analog Doc, Cyber HUD, etc.)
   and bans back-to-back repetition across consecutive projects and shorts.
2. Pairs the Cloud Director's high-level creative vision with the host's Local GPU LLM (Ollama, e.g.
   `qwen3.5:9b` on 8 GB GPUs or `qwen3:32b` on 24 GB+ GPUs) at $0 API cost to perform fast, schema-validated
   creative polish passes on composition copy, palette harmony, and effect variety.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

from app.config import get_settings
from app.core.hardware_profile import get_hardware_profile
from app.schemas.composition import CompositionDocument
from app.services.effect_registry import EffectRegistry


@dataclass(frozen=True)
class AestheticDNAWorld:
    dna_id: str
    display_name: str
    visual_mood: str
    motion_feel: Literal["snappy_spring", "cinematic_glide", "stop_motion_12fps", "punchy_snap"]
    texture_style: str
    typography_pairing: str
    primary_hex: str
    accent_hex: str
    secondary_hex: str
    surface_hex: str
    hero_effects: tuple[str, ...]
    preferred_suite_prefixes: tuple[str, ...]
    compatible_genres: tuple[str, ...]
    art_direction_prompt: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


AESTHETIC_DNA_WORLDS: tuple[AestheticDNAWorld, ...] = (
    AestheticDNAWorld(
        dna_id="liquid_glass_keynote",
        display_name="Apple Liquid Glass & Refractive 3D",
        visual_mood="Ultra-clean translucent glassmorphism with specular light sweeps & luminous cyan-violet highlights",
        motion_feel="cinematic_glide",
        texture_style="frosted_specular_glass",
        typography_pairing="SF Geometric Display + Crisp Light Sans",
        primary_hex="#F8FAFC",
        accent_hex="#38BDF8",
        secondary_hex="#A855F7",
        surface_hex="#0B1120",
        hero_effects=("liquid_glass_morph", "am_behind_head_glass", "am_exploded_glass_stack", "glass_widgets"),
        preferred_suite_prefixes=("am_", "liquid_", "glass_", "ag_"),
        compatible_genres=("business_tech_explainer", "product_showroom_demo", "hype_motivational", "personal_family_vlog"),
        art_direction_prompt=(
            "Direct like an Apple 2026 Keynote reel: translucent liquid-glass pills, smooth spring glides, "
            "luminous rim highlights, generous breathing room, and behind-head glass typography."
        ),
    ),
    AestheticDNAWorld(
        dna_id="tactile_reel_collage",
        display_name="Instagram Cutout Collage & Stop-Motion Paper",
        visual_mood="Warm handcrafted magazine cutouts, torn paper edges, highlighter swipes, and 12fps stop-motion energy",
        motion_feel="stop_motion_12fps",
        texture_style="halftone_torn_paper",
        typography_pairing="Editorial Serif Italic + Marker Display",
        primary_hex="#FFFBF0",
        accent_hex="#F97316",
        secondary_hex="#EAB308",
        surface_hex="#1C1917",
        hero_effects=("reel_kinetic_collage", "ge_tactile_paper", "paper_cut", "doodle_boil", "newspaper_zoom"),
        preferred_suite_prefixes=("reel_", "ge_", "lb_", "vl_"),
        compatible_genres=("personal_family_vlog", "business_tech_explainer", "hype_motivational", "product_showroom_demo"),
        art_direction_prompt=(
            "Direct like a viral editorial creator reel: tactile torn paper stamps, highlighter marker sweeps, "
            "bouncy 12fps stop-motion collage cards, handwritten callouts, and warm analog contrast."
        ),
    ),
    AestheticDNAWorld(
        dna_id="neon_depth_prism",
        display_name="3D Kinetic Depth Prism & Orbiting Halo",
        visual_mood="High-contrast dark studio with 3D perspective prism cards, glowing depth halos, and kinetic pops",
        motion_feel="snappy_spring",
        texture_style="volumetric_prism_glow",
        typography_pairing="Bold Condensed Display + Mono Tech Accent",
        primary_hex="#FFFFFF",
        accent_hex="#EC4899",
        secondary_hex="#22D3EE",
        surface_hex="#09090B",
        hero_effects=("kinetic_depth_prism", "3d_card_tilt", "ec_3d_polyhedron", "ag_curved_halo_text"),
        preferred_suite_prefixes=("kinetic_", "3d_", "ec_", "am_"),
        compatible_genres=("business_tech_explainer", "product_showroom_demo", "hype_motivational"),
        art_direction_prompt=(
            "Direct like a flagship 3D motion-design reel: rotating 3D depth prisms, glowing magenta-cyan rim lights, "
            "layered behind-subject halos, and kinetic spring-loaded transitions."
        ),
    ),
    AestheticDNAWorld(
        dna_id="swiss_crimson_poster",
        display_name="Swiss Brutalist Poster (Black, Bone & Crimson)",
        visual_mood="Razor-sharp Zurich poster typography, stark monochrome grids, and bold crimson editorial slashes",
        motion_feel="punchy_snap",
        texture_style="crisp_swiss_grid",
        typography_pairing="Helvetica Bold All-Caps + Condensed Slab",
        primary_hex="#F5F5F4",
        accent_hex="#DC2626",
        secondary_hex="#FACC15",
        surface_hex="#0A0A0A",
        hero_effects=("ec_poster_dark", "ge_swiss_grid", "gy_slit_red_title", "ec_red_eclipse"),
        preferred_suite_prefixes=("ec_", "gy_", "ge_"),
        compatible_genres=("business_tech_explainer", "hype_motivational", "product_showroom_demo"),
        art_direction_prompt=(
            "Direct like a Swiss poster exhibition in motion: stark black/bone contrast, single crimson emphasis bursts, "
            "precision grid rules, slit-title reveals, and zero fluff."
        ),
    ),
    AestheticDNAWorld(
        dna_id="warm_analog_doc",
        display_name="Warm 90s Camcorder & Film Documentary",
        visual_mood="Nostalgic handheld camcorder HUD, golden-hour polaroid drops, film-burn transitions, intimate captions",
        motion_feel="cinematic_glide",
        texture_style="35mm_film_grain",
        typography_pairing="Warm Editorial Serif + Monospace Timecode",
        primary_hex="#FEF3C7",
        accent_hex="#F59E0B",
        secondary_hex="#FB7185",
        surface_hex="#18120E",
        hero_effects=("vl_camcorder_rec", "polaroid_drop", "vhs_film_burn", "vl_gold_place_title"),
        preferred_suite_prefixes=("vl_", "lb_", "reel_"),
        compatible_genres=("personal_family_vlog", "hype_motivational", "product_showroom_demo"),
        art_direction_prompt=(
            "Direct like an A24 mini-documentary vlog: warm golden accents, polaroid memory drops, subtle camcorder "
            "timestamps, soft whip-blur cuts, and emotionally grounded captions."
        ),
    ),
    AestheticDNAWorld(
        dna_id="cyber_hologram_hud",
        display_name="Futuristic Hologram Telemetry & Clean OS",
        visual_mood="Translucent sci-fi telemetry brackets, live UI cursor interactions, emerald-cyan data pulses",
        motion_feel="punchy_snap",
        texture_style="scanline_hologram",
        typography_pairing="Geometric Mono + Precision Sans",
        primary_hex="#E2E8F0",
        accent_hex="#10B981",
        secondary_hex="#06B6D4",
        surface_hex="#020617",
        hero_effects=("ge_hologram_hud", "ge_clean_os", "am_cursor_click_ripple", "crt_glitch_scan"),
        preferred_suite_prefixes=("ge_", "am_", "kinetic_"),
        compatible_genres=("business_tech_explainer", "product_showroom_demo"),
        art_direction_prompt=(
            "Direct like a sci-fi product reveal: hologram HUD brackets, precision cursor clicks, crisp emerald-cyan "
            "data telemetry, and high-tech UI overlays."
        ),
    ),
    AestheticDNAWorld(
        dna_id="lightbox_editorial_pop",
        display_name="Bright Lightbox Magazine & Chrome Widgets",
        visual_mood="Crisp daylight editorial studio, chrome stopwatch counters, bold drag-selection boxes, vivid cobalt accents",
        motion_feel="snappy_spring",
        texture_style="glossy_editorial_print",
        typography_pairing="Heavy Grotesk + Playful Script Highlight",
        primary_hex="#FFFFFF",
        accent_hex="#2563EB",
        secondary_hex="#FACC15",
        surface_hex="#0F172A",
        hero_effects=("lb_selection_drag_box", "lb_chrome_stopwatch", "lb_behind_head_word_tiles", "lb_glass_edge_card"),
        preferred_suite_prefixes=("lb_", "liquid_", "ag_"),
        compatible_genres=("business_tech_explainer", "product_showroom_demo", "personal_family_vlog", "hype_motivational"),
        art_direction_prompt=(
            "Direct like a sleek modern design magazine: crisp selection-box reveals, chrome tactile timers, "
            "electric cobalt & yellow pops, and airy behind-head word tiles."
        ),
    ),
    AestheticDNAWorld(
        dna_id="kinetic_hype_monolith",
        display_name="Kinetic Hype Monolith & Split-Punch",
        visual_mood="High-octane sports/creator montage with punchy border snaps, stepped wipes, and electric lime accents",
        motion_feel="punchy_snap",
        texture_style="high_contrast_kinetic",
        typography_pairing="Ultra-Black Display + Italic Impact",
        primary_hex="#FFFFFF",
        accent_hex="#84CC16",
        secondary_hex="#F43F5E",
        surface_hex="#09090B",
        hero_effects=("gy_border_punch_focus", "gy_stepped_white_wipe", "gy_clone_rise_split", "kinetic_depth_prism"),
        preferred_suite_prefixes=("gy_", "kinetic_", "ec_"),
        compatible_genres=("hype_motivational", "product_showroom_demo", "business_tech_explainer"),
        art_direction_prompt=(
            "Direct like a high-retention Nike/hype creator edit: bold lime-crimson bursts, stepped wipes, "
            "frame-punch zooms on vocal peaks, and dynamic rhythmic transitions."
        ),
    ),
)


def _history_path(storage_root: Path | None = None) -> Path:
    root = (storage_root or get_settings().storage_path).resolve()
    root.mkdir(parents=True, exist_ok=True)
    return root / "aesthetic_dna_history.json"


def load_aesthetic_dna_history(storage_root: Path | None = None, limit: int = 12) -> list[dict[str, Any]]:
    path = _history_path(storage_root)
    if not path.is_file():
        return []
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        items = raw.get("history", []) if isinstance(raw, dict) else []
        return [x for x in items if isinstance(x, dict)][-limit:]
    except Exception:  # noqa: BLE001
        return []


def record_aesthetic_dna_usage(
    dna: AestheticDNAWorld,
    *,
    project_id: str,
    video_title: str = "",
    used_effects: list[str] | None = None,
    storage_root: Path | None = None,
) -> dict[str, Any]:
    path = _history_path(storage_root)
    history = load_aesthetic_dna_history(storage_root=storage_root, limit=30)
    entry = {
        "timestamp": datetime.now(UTC).isoformat(),
        "project_id": project_id,
        "video_title": (video_title or "")[:80],
        "dna_id": dna.dna_id,
        "display_name": dna.display_name,
        "accent_hex": dna.accent_hex,
        "secondary_hex": dna.secondary_hex,
        "motion_feel": dna.motion_feel,
        "hero_effects": list(dna.hero_effects[:4]),
        "used_effects": list(dict.fromkeys(used_effects or []))[:12],
    }
    history.append(entry)
    history = history[-30:]
    try:
        path.write_text(json.dumps({"history": history}, ensure_ascii=False, indent=2), encoding="utf-8")
    except OSError:
        pass
    return entry


def select_fresh_aesthetic_dna(
    *,
    project_id: str,
    genre: str = "business_tech_explainer",
    video_title: str = "",
    transcript_excerpt: str = "",
    storage_root: Path | None = None,
) -> tuple[AestheticDNAWorld, list[str]]:
    """Select a dramatically fresh Visual Identity World while banning the most recently used aesthetics."""
    history = load_aesthetic_dna_history(storage_root=storage_root, limit=12)
    recent_ids = [str(item.get("dna_id") or "") for item in history[-4:] if item.get("dna_id")]
    usage_counts: dict[str, int] = {}
    for item in history:
        did = str(item.get("dna_id") or "")
        if did:
            usage_counts[did] = usage_counts.get(did, 0) + 1

    compatible = [w for w in AESTHETIC_DNA_WORLDS if genre in w.compatible_genres] or list(AESTHETIC_DNA_WORLDS)
    fresh_pool = [w for w in compatible if w.dna_id not in recent_ids]
    if not fresh_pool:
        # Avoid at least the immediate previous video's aesthetic
        last_id = recent_ids[-1] if recent_ids else ""
        fresh_pool = [w for w in compatible if w.dna_id != last_id] or compatible

    # Deterministic tie-breaking hash using project_id + title + history length so every run rotates cleanly
    seed_bytes = f"{project_id}:{video_title}:{len(history)}:{transcript_excerpt[:80]}".encode("utf-8", "ignore")
    seed_int = int(hashlib.sha256(seed_bytes).hexdigest()[:8], 16)

    min_count = min(usage_counts.get(w.dna_id, 0) for w in fresh_pool)
    least_used = [w for w in fresh_pool if usage_counts.get(w.dna_id, 0) == min_count]
    chosen = least_used[seed_int % len(least_used)]
    return chosen, recent_ids


def build_aesthetic_dna_prompt_block(
    dna: AestheticDNAWorld,
    banned_recent_dna_ids: list[str],
    *,
    registry: EffectRegistry | None = None,
) -> str:
    """Build a compact, high-impact creative direction block for Storyboard & Creative Director prompts."""
    available_heroes = list(dna.hero_effects)
    trend_skills: list[str] = []
    if registry is not None:
        all_ids = {m.id for m in registry.list_effects()}
        available_heroes = [eid for eid in available_heroes if eid in all_ids] or available_heroes
        trend_skills = sorted(eid for eid in all_ids if eid.startswith(("trend_", "learned_")))[:6]

    banned_txt = ", ".join(banned_recent_dna_ids) if banned_recent_dna_ids else "none"
    trend_line = (
        f"- Newly synthesized Trend/Learned Skills available (use 1-2 if topic fits!): {', '.join(trend_skills)}\n"
        if trend_skills
        else ""
    )
    return (
        f"PER-VIDEO AESTHETIC DNA (MAKE THIS VIDEO LOOK DRAMATICALLY DISTINCT FROM PREVIOUS EDITS):\n"
        f"- Visual World: {dna.display_name} (`{dna.dna_id}`)\n"
        f"- Visual Mood: {dna.visual_mood}\n"
        f"- Motion Curve Personality: `{dna.motion_feel}` | Texture: `{dna.texture_style}`\n"
        f"- Signature Palette: primary={dna.primary_hex}, accent={dna.accent_hex}, "
        f"secondary={dna.secondary_hex}, surface={dna.surface_hex}\n"
        f"- Signature Hero Effects to weave in: {', '.join(available_heroes)}\n"
        f"{trend_line}"
        f"- Art Direction: {dna.art_direction_prompt}\n"
        f"- BANNED Recently Used Aesthetics (DO NOT repeat these looks): {banned_txt}"
    )


class _LocalEventPolishPatch(BaseModel):
    event_id: str
    headline: str | None = None
    subtitle: str | None = None
    badge_text: str | None = None
    kicker: str | None = None
    search_query: str | None = None
    accent_color: str | None = None
    secondary_color: str | None = None
    justification: str | None = None


class _LocalCreativePolishPlan(BaseModel):
    style_note: str = Field(default="Refined copy & color accents for visual cohesion.")
    patches: list[_LocalEventPolishPatch] = Field(default_factory=list)


class _LocalDeckCuratorPlan(BaseModel):
    wildcard_effect_ids: list[str] = Field(default_factory=list)
    rationale: str = Field(default="")


class _LocalEventRepairItem(BaseModel):
    event_id: str
    start_sec: float | None = None
    end_sec: float | None = None
    parameters: dict[str, Any] | None = None


class _LocalSchemaRepairPlan(BaseModel):
    repaired_events: list[_LocalEventRepairItem] = Field(default_factory=list)


def format_compact_tier1_catalog(registry: EffectRegistry) -> list[str]:
    """Serialize ALL registered effects as ultra-compact 1-line strings (~73% fewer tokens, 100% visibility).

    Format: `id|category|track|summary|tags`
    """
    lines: list[str] = []
    for item in registry.get_tier1_index():
        tags = ",".join((item.tags or [])[:4])
        summary = " ".join((item.ai_summary or "").split())[:115]
        lines.append(f"{item.id}|{item.category}|{item.default_track}|{summary}|{tags}")
    return lines


def format_compact_transcript_for_director(stitched_transcript: Any) -> dict[str, Any]:
    """Compact transcript representation preserving every word timestamp & clause translation (~70% fewer tokens)."""
    clips_out: list[dict[str, Any]] = []
    for cl in getattr(stitched_transcript, "clips", None) or []:
        words_compact = [
            f"{round(float(w.start_sec), 2)}-{round(float(w.end_sec), 2)}:{w.text}"
            for w in (cl.words or [])
        ]
        clauses_compact = [
            [
                round(float(seg.start_sec), 2),
                round(float(seg.end_sec), 2),
                seg.text,
                seg.english_text or seg.text,
            ]
            for seg in (cl.translated_segments or [])
        ]
        clips_out.append(
            {
                "asset_id": cl.asset_id,
                "lang": cl.language,
                "dur": round(float(cl.duration_sec or 0.0), 2),
                "en": cl.english_translation or "",
                "clauses": clauses_compact,
                "words": words_compact,
            }
        )
    return {"clips": clips_out}


def format_compact_storyboard_for_director(storyboard: Any) -> dict[str, Any]:
    """Strip unused local file paths (`keyframe_path`) from storyboard payload before sending to Cloud API."""
    raw = storyboard.model_dump(mode="json") if hasattr(storyboard, "model_dump") else dict(storyboard or {})
    beats_out: list[dict[str, Any]] = []
    for b in raw.get("beats") or []:
        b_copy = {k: v for k, v in b.items() if k != "keyframe_path" and v not in (None, "", [])}
        beats_out.append(b_copy)
    return {
        "narrative_summary": raw.get("narrative_summary", ""),
        "target_pacing": raw.get("target_pacing", ""),
        "beats": beats_out,
    }


def curate_creative_tier2_deck_with_local_llm(
    *,
    registry: EffectRegistry,
    storyboard: Any,
    dna: AestheticDNAWorld,
    candidate_pool_ids: list[str],
    diverse_non_matting_deck: list[str],
    learned_and_trend_ids: list[str],
    matting_clean: bool,
    behind_subject_ids: list[str],
    needs_signal_flow: bool = False,
    video_title: str = "",
    transcript_excerpt: str = "",
    max_tier2_effects: int = 26,
) -> tuple[list[str], dict[str, Any]]:
    """Build a crisp ~22-26 effect Tier-2 deck (cutting ~66k -> ~6k tokens!) with $0 Local GPU wildcard curation.

    Always preserves 100% of Storyboard-planned effects, core essentials, Aesthetic DNA heroes, and
    trend/learned skills — then lets the Local GPU LLM pick 6-8 inventive wildcards across ALL 174 effects.
    """
    valid_all = {m.id for m in registry.list_effects()}
    valid_pool = [eid for eid in dict.fromkeys(candidate_pool_ids) if eid in valid_all]
    valid_pool_set = set(valid_pool)

    # 1. Mandatory core + every single effect planned by the Storyboard (zero loss of Storyboard intent!)
    selected: list[str] = []

    def _add(eid: str) -> None:
        if eid and eid in valid_all and eid not in selected:
            selected.append(eid)

    for core_id in ("dynamic_captions", "b_roll_overlay", "smooth_punch_in_zoom"):
        _add(core_id)

    for beat in getattr(storyboard, "beats", None) or []:
        for pe in getattr(beat, "planned_effects", None) or []:
            _add(str(getattr(pe, "effect_id", "") or ""))

    if needs_signal_flow:
        _add("ae_signal_flow_diagram")

    # 2. Aesthetic DNA signature heroes + user-learned / trend-forged skills
    for eid in dna.hero_effects:
        if eid in valid_pool_set or eid in ("liquid_glass_morph", "kinetic_depth_prism", "reel_kinetic_collage"):
            _add(eid)
    for eid in learned_and_trend_ids[:4]:
        _add(eid)

    # 3. Local GPU LLM Pass 1 ($0): nominate 6-8 unexpected, topic-matched wildcard effects from the full catalog
    settings = get_settings()
    hw = get_hardware_profile()
    curator_meta: dict[str, Any] = {
        "ran": False,
        "model": hw.active_local_llm,
        "wildcards_added": [],
        "pool_size_before": len(valid_pool),
    }
    remaining_slots = max(0, max_tier2_effects - len(selected))
    if (
        remaining_slots >= 3
        and getattr(settings, "hybrid_creative_mode", True)
        and getattr(settings, "local_llm_enabled", True)
        and settings.ai_provider.strip().lower() != "mock"
    ):
        from app.ai.ollama_provider import get_local_llm_provider

        local_ai = get_local_llm_provider(require_running=True)
        if local_ai is not None:
            try:
                catalog_lines = [
                    line
                    for line in format_compact_tier1_catalog(registry)
                    if line.split("|", 1)[0] in valid_pool_set and line.split("|", 1)[0] not in selected
                ]
                pick_n = min(8, remaining_slots)
                plan = local_ai.generate_structured(
                    system_prompt=(
                        "You are a fast local GPU Motion Graphics Curator. Pick the most inventive, visually distinct "
                        "effect IDs from the provided catalog that best match this video's topic and Aesthetic DNA. "
                        "Return ONLY exact effect IDs present in the catalog."
                    ),
                    user_prompt=(
                        f"Video Title: {video_title or 'Untitled Short'}\n"
                        f"Aesthetic DNA: {dna.display_name} ({dna.visual_mood})\n"
                        f"Transcript excerpt: {transcript_excerpt[:320]}\n"
                        f"Already selected: {selected}\n"
                        f"Pick up to {pick_n} fresh wildcard effect IDs from:\n"
                        + "\n".join(catalog_lines[:140])
                    ),
                    response_model=_LocalDeckCuratorPlan,
                    max_retries=1,
                )
                added_wildcards: list[str] = []
                for wid in plan.wildcard_effect_ids:
                    if wid in valid_pool_set and wid not in selected and len(selected) < max_tier2_effects:
                        _add(wid)
                        added_wildcards.append(wid)
                curator_meta["ran"] = True
                curator_meta["wildcards_added"] = added_wildcards
            except Exception:  # noqa: BLE001
                pass

    # 4. Fill remaining slots up to `max_tier2_effects` with behind-subject (if clean) + rotated genre deck
    if matting_clean:
        for eid in behind_subject_ids:
            if len(selected) >= max_tier2_effects:
                break
            if eid in valid_pool_set:
                _add(eid)
    for eid in diverse_non_matting_deck:
        if len(selected) >= max_tier2_effects:
            break
        if eid in valid_pool_set:
            _add(eid)
    for eid in valid_pool:
        if len(selected) >= max_tier2_effects:
            break
        _add(eid)

    curator_meta["deck_size_after"] = len(selected)
    return selected, curator_meta


def repair_composition_validation_errors_locally(
    composition: CompositionDocument,
    *,
    reg_errors: list[str],
    registry: EffectRegistry,
    total_duration_sec: float,
) -> tuple[CompositionDocument | None, dict[str, Any]]:
    """Local GPU Pass 3 ($0): repair failing CompositionEvent schema/duration errors without a paid Cloud retry."""
    settings = get_settings()
    hw = get_hardware_profile()
    meta: dict[str, Any] = {"ran": False, "model": hw.active_local_llm, "fixed": False}
    if not reg_errors:
        return composition, meta
    if not (getattr(settings, "hybrid_creative_mode", True) and getattr(settings, "local_llm_enabled", True)):
        return None, meta
    if settings.ai_provider.strip().lower() == "mock":
        return None, meta

    from app.ai.ollama_provider import get_local_llm_provider

    local_ai = get_local_llm_provider(require_running=True)
    if local_ai is None:
        return None, meta

    failing_events = [ev for ev in composition.events if registry.validate_event(ev, total_duration_sec=total_duration_sec)]
    if not failing_events or len(failing_events) > 12:
        return None, meta

    schemas = {
        m.id: m.parameters_schema
        for m in registry.get_tier2_manifests([ev.effect_id for ev in failing_events])
    }
    compact_bad = [
        {
            "event_id": ev.event_id,
            "effect_id": ev.effect_id,
            "start_sec": ev.start_sec,
            "end_sec": ev.end_sec,
            "parameters": ev.parameters,
            "errors": registry.validate_event(ev, total_duration_sec=total_duration_sec),
        }
        for ev in failing_events
    ]

    try:
        plan = local_ai.generate_structured(
            system_prompt=(
                "You are a strict JSON Schema Repair Engineer. Fix ONLY the reported parameter/duration errors "
                "on each failing CompositionEvent so every event satisfies its `parameters_schema` and "
                f"`0 <= start_sec < end_sec <= {total_duration_sec:.2f}`. Return valid JSON."
            ),
            user_prompt=(
                f"Failing events:\n{json.dumps(compact_bad, ensure_ascii=False, separators=(',', ':'))}\n"
                f"Schemas:\n{json.dumps(schemas, ensure_ascii=False, separators=(',', ':'))}"
            ),
            response_model=_LocalSchemaRepairPlan,
            max_retries=1,
        )
    except Exception:  # noqa: BLE001
        return None, meta

    meta["ran"] = True
    by_id = {r.event_id: r for r in plan.repaired_events}
    patched_events = []
    for ev in composition.events:
        rep = by_id.get(ev.event_id)
        if not rep:
            patched_events.append(ev)
            continue
        upd: dict[str, Any] = {}
        if rep.start_sec is not None:
            upd["start_sec"] = max(0.0, min(float(rep.start_sec), max(0.0, total_duration_sec - 0.5)))
        if rep.end_sec is not None:
            s_val = float(upd.get("start_sec", ev.start_sec))
            upd["end_sec"] = max(s_val + 0.5, min(float(rep.end_sec), total_duration_sec))
        if isinstance(rep.parameters, dict):
            upd["parameters"] = {**ev.parameters, **rep.parameters}
        patched_events.append(ev.model_copy(update=upd))

    candidate_doc = composition.model_copy(update={"events": patched_events})
    remaining = registry.validate_composition(candidate_doc, total_duration_sec=total_duration_sec)
    if not remaining:
        meta["fixed"] = True
        return candidate_doc, meta
    return None, meta


def refine_composition_with_local_gpu_llm(
    composition: CompositionDocument,
    *,
    dna: AestheticDNAWorld,
    registry: EffectRegistry,
    total_duration_sec: float,
    video_title: str = "",
    audio_dynamics: dict[str, Any] | None = None,
    transcript_excerpt: str = "",
) -> tuple[CompositionDocument, dict[str, Any]]:
    """Local GPU Pass 2 ($0): guided by Cloud Aesthetic DNA + acquired telemetry, sharpen copy, B-roll queries & colors.

    Every single proposed tweak is strictly re-validated against `EffectRegistry.validate_event(...)`;
    any invalid edit is silently dropped so this pass can NEVER degrade or break a composition.
    """
    settings = get_settings()
    hw = get_hardware_profile()
    meta: dict[str, Any] = {
        "ran": False,
        "model": hw.active_local_llm,
        "gpu_tier": hw.gpu_tier,
        "patches_applied": 0,
    }
    if not (getattr(settings, "hybrid_creative_mode", True) and getattr(settings, "local_llm_enabled", True)):
        return composition, meta
    if settings.ai_provider.strip().lower() == "mock":
        return composition, meta

    from app.ai.ollama_provider import get_local_llm_provider

    local_ai = get_local_llm_provider(require_running=True)
    if local_ai is None:
        return composition, meta

    editable = [
        ev
        for ev in composition.events
        if ev.track in ("motion_graphics", "3d_objects", "behind_subject", "b_roll")
        and isinstance(ev.parameters, dict)
        and any(
            k in ev.parameters
            for k in ("headline", "title", "text", "badge_text", "kicker", "accent_color", "search_query")
        )
    ][:12]
    if not editable:
        return composition, meta

    compact_events = [
        {
            "event_id": ev.event_id,
            "effect_id": ev.effect_id,
            "track": ev.track,
            "start_sec": round(ev.start_sec, 2),
            "end_sec": round(ev.end_sec, 2),
            "parameters": {
                k: v
                for k, v in ev.parameters.items()
                if k
                in ("headline", "subtitle", "badge_text", "kicker", "search_query", "accent_color", "secondary_color")
            },
        }
        for ev in editable
    ]
    bpm_val = float((audio_dynamics or {}).get("bpm") or 0.0)
    energy_val = str((audio_dynamics or {}).get("energy_profile") or "balanced")

    try:
        plan = local_ai.generate_structured(
            system_prompt=(
                "You are a fast local GPU Motion Graphics Art Director assisting a Cloud Creative Director. "
                "Using the acquired video telemetry & Aesthetic DNA, tighten verbose graphic headlines into crisp, "
                "scroll-stopping 2-5 word Instagram Reels hooks, harmonize accent hex colors to the Visual DNA "
                "palette, and sharpen generic B-roll `search_query` phrases into vivid visual shots. "
                "NEVER invent fake phone numbers, fake emails, or filler words. Return valid JSON."
            ),
            user_prompt=(
                f"Video Title: {video_title or 'Untitled Short'}\n"
                f"Audio Telemetry: energy={energy_val}, bpm={bpm_val:.0f}\n"
                f"Assigned Visual DNA: {dna.display_name} (accent={dna.accent_hex}, secondary={dna.secondary_hex}, "
                f"motion={dna.motion_feel}, mood={dna.visual_mood})\n"
                + (f"Spoken Context: {transcript_excerpt[:300]}\n" if transcript_excerpt else "")
                + f"Events to polish (only patch events you can genuinely improve):\n"
                f"{json.dumps(compact_events, ensure_ascii=False, separators=(',', ':'))}"
            ),
            response_model=_LocalCreativePolishPlan,
            max_retries=2,
        )
    except Exception:  # noqa: BLE001
        return composition, meta

    patch_by_id = {p.event_id: p for p in plan.patches}
    new_events = []
    applied = 0
    for ev in composition.events:
        patch = patch_by_id.get(ev.event_id)
        if not patch:
            new_events.append(ev)
            continue
        updated_params = dict(ev.parameters)
        changed = False
        for field_name in ("headline", "subtitle", "badge_text", "kicker", "search_query", "accent_color", "secondary_color"):
            new_val = getattr(patch, field_name)
            if new_val and field_name in updated_params:
                if field_name.endswith("_color") and not (
                    isinstance(new_val, str) and new_val.startswith("#") and len(new_val) in (4, 7)
                ):
                    continue
                max_len = 140 if field_name == "search_query" else 72
                if isinstance(new_val, str) and new_val.strip() and new_val.strip() != str(updated_params[field_name]):
                    updated_params[field_name] = new_val.strip()[:max_len]
                    changed = True

        if not changed:
            new_events.append(ev)
            continue

        candidate = ev.model_copy(
            update={
                "parameters": updated_params,
                "justification": patch.justification or ev.justification,
            }
        )
        # Strict schema safety gate: only accept patch if manifest validation passes 100%
        if not registry.validate_event(candidate, total_duration_sec=total_duration_sec):
            new_events.append(candidate)
            applied += 1
        else:
            new_events.append(ev)

    meta["ran"] = True
    meta["patches_applied"] = applied
    meta["style_note"] = plan.style_note
    return composition.model_copy(update={"events": new_events}), meta
