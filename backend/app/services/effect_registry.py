"""Zero-touch runtime discovery and Two-Tier JSON Schema validation for /effects_registry/."""

from __future__ import annotations

import importlib.util
import json
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType
from typing import Any

from jsonschema import Draft202012Validator

from app.config import get_settings
from app.schemas.composition import CompositionDocument, CompositionEvent
from app.schemas.effect_manifest import EffectCatalogIndexItem, EffectManifest


@dataclass(frozen=True)
class RegisteredEffect:
    manifest: EffectManifest
    directory: Path
    python_renderer_path: Path | None
    remotion_component_path: Path | None


class EffectValidationError(ValueError):
    """Raised when a composition event violates its effect's manifest or constraints."""


class EffectRegistry:
    """Dynamically discovers all effect plugins under `/effects_registry/` with zero core edits."""

    def __init__(self, registry_dir: Path | None = None) -> None:
        self.registry_dir = (registry_dir or get_settings().effects_registry_path).resolve()
        self._effects: dict[str, RegisteredEffect] = {}
        self.reload()

    def reload(self) -> dict[str, RegisteredEffect]:
        discovered: dict[str, RegisteredEffect] = {}
        if not self.registry_dir.is_dir():
            self._effects = discovered
            return discovered

        for entry in sorted(self.registry_dir.iterdir()):
            if not entry.is_dir() or entry.name.startswith((".", "_")):
                continue
            manifest_file = entry / "manifest.json"
            if not manifest_file.is_file():
                continue
            raw = json.loads(manifest_file.read_text(encoding="utf-8"))
            manifest = EffectManifest.model_validate(raw)
            if manifest.id != entry.name:
                raise ValueError(f"Effect folder name '{entry.name}' does not match manifest.id '{manifest.id}'")

            py_renderer = entry / "renderer.py"
            tsx_component = entry / "Component.tsx"
            discovered[manifest.id] = RegisteredEffect(
                manifest=manifest,
                directory=entry,
                python_renderer_path=py_renderer if py_renderer.is_file() else None,
                remotion_component_path=tsx_component if tsx_component.is_file() else None,
            )

        self._effects = discovered
        return discovered

    def list_effects(self) -> list[EffectManifest]:
        return [item.manifest for item in self._effects.values()]

    def get(self, effect_id: str) -> RegisteredEffect | None:
        return self._effects.get(effect_id)

    def get_tier1_index(self) -> list[EffectCatalogIndexItem]:
        """Compact Tier-1 catalog injected into Storyboarding AI (scales cleanly to 65+ effects)."""
        return [
            EffectCatalogIndexItem(
                id=item.manifest.id,
                name=item.manifest.name,
                category=item.manifest.category,
                engine=item.manifest.engine,
                default_track=item.manifest.default_track,
                ai_summary=item.manifest.ai_summary,
                tags=item.manifest.tags,
                visual_requirements=item.manifest.visual_requirements,
                recommended_sfx=item.manifest.recommended_sfx,
            )
            for item in self._effects.values()
        ]

    def get_tier2_manifests(self, effect_ids: list[str]) -> list[EffectManifest]:
        """Full Tier-2 manifest + JSON Schema definitions for Creative Director parameter generation."""
        result: list[EffectManifest] = []
        seen: set[str] = set()
        for eid in effect_ids:
            if eid in seen:
                continue
            seen.add(eid)
            reg = self._effects.get(eid)
            if reg:
                result.append(reg.manifest)
        return result

    def validate_event(self, event: CompositionEvent, total_duration_sec: float | None = None) -> list[str]:
        """Validate a single CompositionEvent against its discovered manifest JSON Schema & constraints."""
        errors: list[str] = []
        reg = self._effects.get(event.effect_id)
        if not reg:
            return [f"Event '{event.event_id}' references unknown effect_id '{event.effect_id}'."]

        manifest = reg.manifest
        dur = event.end_sec - event.start_sec
        if dur < manifest.constraints.min_duration_sec - 1e-3:
            errors.append(
                f"Event '{event.event_id}' ({event.effect_id}) duration {dur:.2f}s < "
                f"min {manifest.constraints.min_duration_sec:.2f}s."
            )
        if dur > manifest.constraints.max_duration_sec + 1e-3:
            errors.append(
                f"Event '{event.event_id}' ({event.effect_id}) duration {dur:.2f}s > "
                f"max {manifest.constraints.max_duration_sec:.2f}s."
            )
        if total_duration_sec is not None and event.end_sec > total_duration_sec + 0.05:
            errors.append(
                f"Event '{event.event_id}' end_sec ({event.end_sec:.2f}s) exceeds video duration "
                f"({total_duration_sec:.2f}s)."
            )

        validator = Draft202012Validator(manifest.parameters_schema)
        params_for_schema = {
            k: v
            for k, v in event.parameters.items()
            if k not in ("place_behind_speaker", "split_50_50", "_morph") and not k.startswith("_qa_")
        }
        for err in sorted(validator.iter_errors(params_for_schema), key=lambda e: list(e.path)):
            path_str = ".".join(str(p) for p in err.path) or "(root)"
            errors.append(f"Event '{event.event_id}' ({event.effect_id}) param '{path_str}': {err.message}")

        return errors

    def validate_composition(
        self,
        composition: CompositionDocument,
        total_duration_sec: float | None = None,
    ) -> list[str]:
        errors: list[str] = []
        for ev in composition.events:
            errors.extend(self.validate_event(ev, total_duration_sec=total_duration_sec))
        return errors

    def load_python_renderer(self, effect_id: str) -> ModuleType | None:
        reg = self._effects.get(effect_id)
        if not reg or not reg.python_renderer_path:
            return None
        mod_name = f"effects_registry_plugin_{effect_id}"
        spec = importlib.util.spec_from_file_location(mod_name, str(reg.python_renderer_path))
        if not spec or not spec.loader:
            return None
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    def apply_parameter_defaults(self, effect_id: str, params: dict[str, Any]) -> dict[str, Any]:
        reg = self._effects.get(effect_id)
        if not reg:
            return dict(params)
        merged = dict(params)
        props = reg.manifest.parameters_schema.get("properties", {})
        for key, schema_def in props.items():
            if key not in merged and isinstance(schema_def, dict) and "default" in schema_def:
                merged[key] = schema_def["default"]
        return merged

    def sanitize_event_parameters(self, effect_id: str, params: dict[str, Any]) -> dict[str, Any]:
        """Coerce minor LLM type/enum/range slips to manifest defaults so valid videos never abort."""
        reg = self._effects.get(effect_id)
        if not reg:
            return dict(params)
        props = reg.manifest.parameters_schema.get("properties", {})
        if not isinstance(props, dict):
            return dict(params)

        clean = dict(params)
        for key, val in list(clean.items()):
            schema_def = props.get(key)
            if not isinstance(schema_def, dict):
                continue
            has_default = "default" in schema_def
            default_val = schema_def.get("default")
            expected_type = schema_def.get("type")
            enum_vals = schema_def.get("enum")

            if expected_type == "integer":
                if isinstance(val, bool) or not isinstance(val, int):
                    try:
                        val = int(round(float(val)))
                    except (TypeError, ValueError):
                        if has_default:
                            clean[key] = default_val
                        else:
                            clean.pop(key, None)
                        continue
                if "minimum" in schema_def:
                    val = max(int(schema_def["minimum"]), val)
                if "maximum" in schema_def:
                    val = min(int(schema_def["maximum"]), val)
                clean[key] = val
            elif expected_type == "number":
                if isinstance(val, bool) or not isinstance(val, (int, float)):
                    try:
                        val = float(val)
                    except (TypeError, ValueError):
                        if has_default:
                            clean[key] = default_val
                        else:
                            clean.pop(key, None)
                        continue
                if "minimum" in schema_def:
                    val = max(float(schema_def["minimum"]), float(val))
                if "maximum" in schema_def:
                    val = min(float(schema_def["maximum"]), float(val))
                clean[key] = val
            elif expected_type == "boolean":
                if not isinstance(val, bool):
                    clean[key] = bool(default_val) if has_default else bool(val)
            elif expected_type == "string":
                if not isinstance(val, str):
                    if has_default:
                        clean[key] = default_val
                    else:
                        clean[key] = str(val) if val is not None else ""
            elif expected_type == "array":
                if not isinstance(val, list):
                    clean[key] = list(default_val) if (has_default and isinstance(default_val, list)) else []

            if isinstance(enum_vals, list) and enum_vals and key in clean and clean[key] not in enum_vals:
                clean[key] = default_val if (has_default and default_val in enum_vals) else enum_vals[0]

        return self.apply_parameter_defaults(effect_id, clean)


def get_effect_registry(registry_dir: Path | None = None) -> EffectRegistry:
    return EffectRegistry(registry_dir=registry_dir)
