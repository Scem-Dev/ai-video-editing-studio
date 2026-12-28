"""Tests for zero-touch runtime effect discovery, Two-Tier catalog, and dynamic JSON Schema validation."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

from app.schemas.composition import CompositionDocument, CompositionEvent
from app.services.effect_registry import EffectRegistry


def test_discovers_all_16_core_wave_effects_and_two_tier_catalog():
    registry = EffectRegistry()
    effects = registry.list_effects()
    ids = {e.id for e in effects}

    expected_core = {
        "locked_on",
        "backdrop_word",
        "vertigo",
        "green_screen",
        "digital_zoom",
        "smooth_punch_in_zoom",
        "zoom_through_cut",
        "b_roll_overlay",
        "dynamic_captions",
        "giant_caption",
        "kinetic_keyword_callout",
        "lower_third",
        "glass_widgets",
        "orbit",
        "custom_3d_object",
        "phone_mockup",
    }
    assert expected_core.issubset(ids)

    tier1 = registry.get_tier1_index()
    assert len(tier1) == len(effects)
    tier2 = registry.get_tier2_manifests(["backdrop_word", "custom_3d_object"])
    assert [m.id for m in tier2] == ["backdrop_word", "custom_3d_object"]


def test_zero_touch_new_plugin_discovery_without_core_edits(tmp_path: Path):
    """Dropping a brand-new effect folder into the registry auto-discovers and validates it immediately."""
    reg_copy = tmp_path / "effects_registry"
    shutil.copytree(EffectRegistry().registry_dir, reg_copy)

    # Drop a brand-new 17th plugin dynamically
    custom_dir = reg_copy / "laser_highlight"
    custom_dir.mkdir(parents=True)
    (custom_dir / "manifest.json").write_text(
        json.dumps(
            {
                "id": "laser_highlight",
                "version": "1.0.0",
                "name": "Laser Highlight",
                "category": "stylistic",
                "engine": "remotion_2d",
                "default_track": "motion_graphics",
                "ai_summary": "Sweeping neon laser underline.",
                "ai_usage_guidelines": "Use on key words.",
                "parameters_schema": {
                    "type": "object",
                    "required": ["intensity"],
                    "properties": {"intensity": {"type": "number", "minimum": 0.1, "maximum": 1.0}},
                },
            }
        ),
        encoding="utf-8",
    )

    registry = EffectRegistry(registry_dir=reg_copy)
    assert registry.get("laser_highlight") is not None
    assert any(item.id == "laser_highlight" for item in registry.get_tier1_index())

    # Valid event passes
    good = CompositionDocument(
        project_id="p1",
        composition_version=1,
        master_cut_version=1,
        events=[
            CompositionEvent(
                event_id="e1",
                effect_id="laser_highlight",
                track="motion_graphics",
                start_sec=0.5,
                end_sec=2.0,
                parameters={"intensity": 0.8},
            )
        ],
    )
    assert registry.validate_composition(good, total_duration_sec=5.0) == []

    # Invalid parameter value fails schema validation
    bad = CompositionDocument(
        project_id="p1",
        composition_version=1,
        master_cut_version=1,
        events=[
            CompositionEvent(
                event_id="e2",
                effect_id="laser_highlight",
                track="motion_graphics",
                start_sec=0.5,
                end_sec=2.0,
                parameters={"intensity": 9.9},
            )
        ],
    )
    errs = registry.validate_composition(bad, total_duration_sec=5.0)
    assert len(errs) == 1
    assert "intensity" in errs[0]
