"""Register all 8 Commercial Agency Pro (`ag_*`) skills into `effects_registry/ag_*/` and build preview GIFs."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BACKEND = ROOT / "backend"
if str(BACKEND) not in sys.path:
    sys.path.insert(0, str(BACKEND))

from app.schemas.effect_manifest import EffectManifest  # noqa: E402
from app.services.effect_registry import EffectRegistry  # noqa: E402
from app.services.plugin_previews import ensure_plugin_preview_gif  # noqa: E402

SKILLS: list[dict] = [
    {
        "id": "ag_hero_kinetic_text",
        "name": "Agency: Glowing Red Hero Text",
        "category": "typography",
        "track": "motion_graphics",
        "mode": "overlay",
        "accent": "#e51a1a",
        "icon": "type",
        "summary": (
            "Sculptural chest-band agency typography: crisp white serif context words hugging a giant "
            "ALL-CAPS glowing red hero word."
        ),
        "guidelines": "Use for punchy Tamil/Tanglish/English key phrases instead of flat bottom subtitles.",
        "tags": ["agency_pro", "kinetic_text", "glowing_red", "hero_word", "commercial", "tanglish"],
        "sfx": ["agency_ui_pop"],
        "requires_mask": False,
        "props": {
            "top_line": {"type": "string", "default": "HELLO"},
            "hero_word": {"type": "string", "default": "BUSINESS"},
            "bottom_line": {"type": "string", "default": "OWNERS"},
            "accent_hex": {"type": "string", "default": "#E51A1A"},
        },
    },
    {
        "id": "ag_behind_head_google",
        "name": "Agency: Behind-Head Google Search",
        "category": "matting_depth",
        "track": "behind_subject",
        "mode": "frame",
        "accent": "#e51a1a",
        "icon": "search",
        "summary": (
            "Dark rounded Google Search card behind the speaker's head with a live letter-by-letter "
            "typing search pill and AI Mode chip."
        ),
        "guidelines": "Use when asking 'are you searching for X?' or introducing a problem/service query.",
        "tags": ["agency_pro", "behind_subject", "google_search", "typing", "commercial", "ui_card"],
        "sfx": ["agency_keyboard_type"],
        "requires_mask": True,
        "props": {
            "title": {"type": "string", "default": "Google"},
            "query": {"type": "string", "default": "SOCIAL MEDIA TEAM"},
        },
    },
    {
        "id": "ag_behind_head_badges",
        "name": "Agency: Behind-Head Diamond Badges",
        "category": "matting_depth",
        "track": "behind_subject",
        "mode": "frame",
        "accent": "#e51a1a",
        "icon": "award",
        "summary": (
            "Subtle studio wall dim with two rotated glowing crimson diamond badges spring-popping "
            "behind the speaker's shoulders."
        ),
        "guidelines": "Use for brand/company callouts, dual features, or authority introductions.",
        "tags": ["agency_pro", "behind_subject", "diamond_badge", "brand", "commercial"],
        "sfx": ["agency_ui_pop"],
        "requires_mask": True,
        "props": {
            "left_label": {"type": "string", "default": "BRAND"},
            "right_label": {"type": "string", "default": "GROWTH"},
            "accent_hex": {"type": "string", "default": "#E51A1A"},
        },
    },
    {
        "id": "ag_bg_swap_price_counters",
        "name": "Agency: Amber Wall + Rolling ₹",
        "category": "matting_depth",
        "track": "behind_subject",
        "mode": "frame",
        "accent": "#f59e0b",
        "icon": "indian-rupee",
        "summary": (
            "Instantly swaps the wall behind the speaker to vibrant amber-gold while tilted dark pills "
            "with glowing red rolling ₹ price counters spin up."
        ),
        "guidelines": "Use for pricing reveals, budget comparisons, savings claims, or ROI numbers.",
        "tags": ["agency_pro", "behind_subject", "bg_swap", "amber", "price_counter", "rupee"],
        "sfx": ["agency_counter_ticks", "agency_whoosh_zoom"],
        "requires_mask": True,
        "props": {
            "left_amount": {"type": "integer", "default": 70000, "minimum": 1, "maximum": 99999999},
            "right_amount": {"type": "integer", "default": 100000, "minimum": 1, "maximum": 99999999},
            "currency": {"type": "string", "default": "₹"},
            "wall_hex": {"type": "string", "default": "#F59E0B"},
            "accent_hex": {"type": "string", "default": "#E51A1A"},
        },
    },
    {
        "id": "ag_radial_wheel_explainer",
        "name": "Agency: 5-Slice Radial Wheel",
        "category": "ui_graphic",
        "track": "motion_graphics",
        "mode": "frame",
        "accent": "#f59e0b",
        "icon": "pie-chart",
        "summary": (
            "Full-screen dark studio grid with a 5-slice golden radial wheel, glossy 3D center emblem, "
            "and sweeping white progress arc lighting each spoken service."
        ),
        "guidelines": "Use when listing 3 to 5 services, workflow pillars, or package features in sequence.",
        "tags": ["agency_pro", "radial_wheel", "explainer", "list", "amber", "commercial"],
        "sfx": ["agency_ui_pop"],
        "requires_mask": False,
        "props": {
            "items": {"type": "string", "default": "Content|Script|Production|Editing|Social Media"},
            "wheel_hex": {"type": "string", "default": "#F2A516"},
            "accent_hex": {"type": "string", "default": "#E51A1A"},
        },
    },
    {
        "id": "ag_curved_halo_text",
        "name": "Agency: Curved Halo Head Text",
        "category": "matting_depth",
        "track": "behind_subject",
        "mode": "frame",
        "accent": "#e51a1a",
        "icon": "sparkles",
        "summary": (
            "Glowing crimson ALL-CAPS text curved along a circular arc framing the top of the speaker's "
            "head, paired with a bold chest callout."
        ),
        "guidelines": "Use for big payoff lines like 'COMPLETE SETUP', 'ALL-IN-ONE', or bold promises.",
        "tags": ["agency_pro", "behind_subject", "curved_text", "halo", "kinetic_type"],
        "sfx": ["agency_whoosh_zoom", "agency_ui_pop"],
        "requires_mask": True,
        "props": {
            "arc_text": {"type": "string", "default": "COMPLETE"},
            "chest_word": {"type": "string", "default": "SETUP"},
            "accent_hex": {"type": "string", "default": "#E51A1A"},
        },
    },
    {
        "id": "ag_phone_pov_zoom",
        "name": "Agency: Smartphone POV Zoom",
        "category": "stylistic",
        "track": "motion_graphics",
        "mode": "frame",
        "accent": "#e51a1a",
        "icon": "smartphone",
        "summary": (
            "Smooth zoom-out placing the live talking speaker inside a dark-bezel smartphone frame "
            "over a warm blurred studio backdrop with glowing hero text."
        ),
        "guidelines": "Use for video/social/mobile content hooks or mid-video pattern interrupts.",
        "tags": ["agency_pro", "phone_frame", "pov", "zoom_out", "commercial"],
        "sfx": ["agency_whoosh_zoom"],
        "requires_mask": False,
        "props": {
            "hero_word": {"type": "string", "default": "VIDEO"},
            "sub_word": {"type": "string", "default": "production"},
            "accent_hex": {"type": "string", "default": "#E51A1A"},
        },
    },
    {
        "id": "ag_branded_outro_card",
        "name": "Agency: Branded White Outro Card",
        "category": "ui_graphic",
        "track": "motion_graphics",
        "mode": "frame",
        "accent": "#e51a1a",
        "icon": "badge-check",
        "summary": (
            "Clean white commercial closing card with glossy 3D red emblem, two-tone brand name, "
            "3 service columns, stacked phone/email/website rows & script tagline."
        ),
        "guidelines": "Use once at the end of a commercial reel (final 2.5-4s) as the branded contact CTA.",
        "tags": ["agency_pro", "outro", "end_card", "brand_cta", "contact", "commercial"],
        "sfx": ["agency_cash_snap"],
        "requires_mask": False,
        "props": {
            "brand_name": {"type": "string", "default": "STUDIO FX"},
            "services": {"type": "string", "default": "VIDEO PRODUCTION|SOCIAL MEDIA|PODCASTING"},
            "phone": {"type": "string", "default": "+91 98765 43210"},
            "email": {"type": "string", "default": "hello@yourbrand.com"},
            "website": {"type": "string", "default": "www.yourbrand.com"},
            "tagline": {"type": "string", "default": "Let's Create Something Amazing"},
            "accent_hex": {"type": "string", "default": "#E51A1A"},
        },
    },
]


def main() -> None:
    reg_dir = ROOT / "effects_registry"
    reg_dir.mkdir(parents=True, exist_ok=True)

    for spec in SKILLS:
        eid = spec["id"]
        folder = reg_dir / eid
        folder.mkdir(parents=True, exist_ok=True)

        manifest_dict = {
            "id": eid,
            "version": "1.0.0",
            "name": spec["name"],
            "category": spec["category"],
            "engine": "ffmpeg_cv",
            "default_track": spec["track"],
            "ai_summary": spec["summary"],
            "ai_usage_guidelines": spec["guidelines"],
            "tags": spec["tags"],
            "visual_requirements": {
                "requires_face_track": True,
                "requires_subject_mask": spec["requires_mask"],
                "prefers_negative_space": False,
                "supports_3d": False,
            },
            "recommended_sfx": spec["sfx"],
            "constraints": {
                "min_duration_sec": 0.9,
                "max_duration_sec": 8.0,
                "mutually_exclusive_categories": [],
            },
            "parameters_schema": {
                "type": "object",
                "properties": spec["props"],
            },
            "preview_metadata": {
                "accent_color": spec["accent"],
                "icon": spec["icon"],
            },
        }
        EffectManifest.model_validate(manifest_dict)
        (folder / "manifest.json").write_text(json.dumps(manifest_dict, indent=2) + "\n", encoding="utf-8")

        if spec["mode"] == "frame":
            renderer_code = (
                f'"""{spec["name"]} ({eid}) — Commercial Agency Pro skill."""\n\n'
                "from __future__ import annotations\n\n"
                "import numpy as np\n\n"
                "from app.core.agency_styles import dispatch_agency_frame\n"
                "from app.core.render_primitives import EffectRenderContext\n\n\n"
                "def apply_frame(\n"
                "    frame_bgr: np.ndarray, progress: float, frame_idx: int, event, context: EffectRenderContext\n"
                ") -> np.ndarray:\n"
                f'    return dispatch_agency_frame("{eid}", frame_bgr, progress, frame_idx, event, context)\n'
            )
        else:
            renderer_code = (
                f'"""{spec["name"]} ({eid}) — Commercial Agency Pro skill."""\n\n'
                "from __future__ import annotations\n\n"
                "from PIL import Image\n\n"
                "from app.core.agency_styles import dispatch_agency_overlay\n"
                "from app.core.render_primitives import EffectRenderContext\n\n\n"
                "def draw_overlay_rgba(\n"
                "    canvas: Image.Image, progress: float, frame_idx: int, event, context: EffectRenderContext\n"
                "):\n"
                f'    dispatch_agency_overlay("{eid}", canvas, progress, frame_idx, event, context)\n'
            )

        (folder / "renderer.py").write_text(renderer_code, encoding="utf-8")

    reg = EffectRegistry(reg_dir)
    generated = 0
    for spec in SKILLS:
        gif = ensure_plugin_preview_gif(spec["id"], registry=reg, force_refresh=True)
        if gif and gif.is_file():
            generated += 1
    print(f"Installed {len(SKILLS)} Agency Pro skills & generated {generated}/{len(SKILLS)} looping preview.gif files.")


if __name__ == "__main__":
    main()
