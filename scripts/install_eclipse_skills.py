"""Register all 8 MIT-licensed Eclipse Moving Posters skills into `effects_registry/ec_*/` and build preview GIFs."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BACKEND = ROOT / "backend"
if str(BACKEND) not in sys.path:
    sys.path.insert(0, str(BACKEND))

from app.core.eclipse_styles import ECLIPSE_ART_CHOICES  # noqa: E402
from app.schemas.effect_manifest import EffectManifest  # noqa: E402
from app.services.effect_registry import EffectRegistry  # noqa: E402
from app.services.plugin_previews import ensure_plugin_preview_gif  # noqa: E402

ECLIPSE_CREDITS = (
    "Ported from Eclipse — Free Skill (MIT License).\n"
    "Bundled monochrome cutouts in backend/app/assets/eclipse/art/ are CC0 / Public Domain (see art/CREDITS.txt).\n"
    "Typography uses Inter Tight (SIL Open Font License, fonts/OFL.txt).\n"
    "Face detector uses YuNet ONNX (MIT License).\n"
)

SKILLS: list[dict] = [
    {
        "id": "ec_poster_light",
        "name": "Eclipse: Light Moving Poster",
        "category": "stylistic",
        "track": "motion_graphics",
        "mode": "frame",
        "accent": "#d30d0f",
        "icon": "circle-dot",
        "summary": (
            "Swiss/Japanese warm-grey editorial poster with giant crimson disc, rotating dotted ring, "
            "CC0 monochrome cutout & overlapping lowercase type."
        ),
        "guidelines": "Use for punchy key claims, hooks, or alternating light beats in Eclipse Poster mode.",
        "tags": ["eclipse", "moving_poster", "swiss_poster", "red_disc", "light", "editorial", "minimal"],
        "sfx": ["eclipse_whoosh", "eclipse_thump"],
        "requires_mask": False,
        "supports_3d": False,
        "props": {
            "small_line": {"type": "string", "default": "one simple"},
            "big_line": {"type": "string", "default": "shift"},
            "margin_label": {"type": "string", "default": "ECLIPSE · 01"},
            "index_num": {"type": "string", "default": "1"},
            "art": {"type": "string", "enum": ["auto", *ECLIPSE_ART_CHOICES], "default": "reel"},
            "throw_dir": {"type": "string", "enum": ["right", "left", "up", "down"], "default": "right"},
            "accent_hex": {"type": "string", "default": "#d30d0f"},
        },
    },
    {
        "id": "ec_poster_dark",
        "name": "Eclipse: Dark Moving Poster",
        "category": "stylistic",
        "track": "motion_graphics",
        "mode": "frame",
        "accent": "#d30d0f",
        "icon": "moon",
        "summary": (
            "Pure black editorial poster with hairline corner brackets, scrolling giant grey background "
            "marquee, surreal cutout & crimson dot accent."
        ),
        "guidelines": (
            "Alternate with Light Moving Poster for high-contrast dramatic claims, secrets, or deep-dive lines."
        ),
        "tags": ["eclipse", "moving_poster", "dark", "marquee", "editorial", "minimal", "high_contrast"],
        "sfx": ["eclipse_whoosh", "eclipse_thump"],
        "requires_mask": False,
        "supports_3d": False,
        "props": {
            "small_line": {"type": "string", "default": "go"},
            "big_line": {"type": "string", "default": "deeper"},
            "bg_word": {"type": "string", "default": "deeper"},
            "margin_label": {"type": "string", "default": "02 · ARCHIVE"},
            "art": {"type": "string", "enum": ["auto", *ECLIPSE_ART_CHOICES], "default": "helmet"},
            "throw_dir": {"type": "string", "enum": ["right", "left", "up", "down"], "default": "left"},
            "accent_hex": {"type": "string", "default": "#d30d0f"},
        },
    },
    {
        "id": "ec_behind_head_disc",
        "name": "Eclipse: Behind-Head Red Disc",
        "category": "matting_depth",
        "track": "behind_subject",
        "mode": "frame",
        "accent": "#d30d0f",
        "icon": "disc",
        "summary": (
            "Keeps the speaker in real natural colour while placing a giant crimson disc and rotating "
            "dotted orbit ring BEHIND their head."
        ),
        "guidelines": (
            "Use on talking-head authority statements so bold Eclipse geometry frames the speaker without "
            "covering their face."
        ),
        "tags": ["eclipse", "behind_subject", "behind_head", "red_disc", "facecam", "talking_head"],
        "sfx": ["eclipse_whoosh"],
        "requires_mask": True,
        "supports_3d": False,
        "props": {
            "small_line": {"type": "string", "default": "things go"},
            "big_line": {"type": "string", "default": "behind"},
            "margin_label": {"type": "string", "default": "THE ROOM · REAL COLOUR"},
            "accent_hex": {"type": "string", "default": "#d30d0f"},
        },
    },
    {
        "id": "ec_idea_bulb",
        "name": "Eclipse: Idea Bulb (Behind Head)",
        "category": "matting_depth",
        "track": "behind_subject",
        "mode": "frame",
        "accent": "#d30d0f",
        "icon": "lightbulb",
        "summary": (
            "Dark dramatic cutout with real-color speaker and a vintage tungsten light bulb flickering "
            "ON above/behind their head."
        ),
        "guidelines": "Use on breakthrough moments, smart tips, 'idea', 'insight', or 'here is the trick' lines.",
        "tags": ["eclipse", "behind_subject", "idea", "lightbulb", "breakthrough", "insight"],
        "sfx": ["eclipse_bulb"],
        "requires_mask": True,
        "supports_3d": False,
        "props": {
            "small_line": {"type": "string", "default": "an"},
            "big_line": {"type": "string", "default": "idea"},
            "margin_label": {"type": "string", "default": "IDEA NO. 041"},
        },
    },
    {
        "id": "ec_red_eclipse",
        "name": "Eclipse: Red Eclipse Finale",
        "category": "matting_depth",
        "track": "behind_subject",
        "mode": "frame",
        "accent": "#d30d0f",
        "icon": "eclipse",
        "summary": (
            "Signature closing finale: light ground fades to black as a dark moon closes over the crimson "
            "disc behind the speaker, igniting a fiery solar corona."
        ),
        "guidelines": (
            "Use once at the end of a video (final 2-4s) for an unforgettable signature Eclipse closing beat."
        ),
        "tags": ["eclipse", "finale", "corona", "behind_subject", "closing", "signature"],
        "sfx": ["eclipse_riser", "eclipse_boom"],
        "requires_mask": True,
        "supports_3d": False,
        "props": {
            "small_line": {"type": "string", "default": "the"},
            "big_line": {"type": "string", "default": "eclipse"},
            "accent_hex": {"type": "string", "default": "#d30d0f"},
        },
    },
    {
        "id": "ec_pie_timer",
        "name": "Eclipse: Draining Red Pie Timer",
        "category": "ui_graphic",
        "track": "motion_graphics",
        "mode": "frame",
        "accent": "#d30d0f",
        "icon": "timer",
        "summary": (
            "Light editorial poster with a live draining crimson conic pie timer, rotating dotted orbit "
            "ring, and watch/hourglass/bulb cutout."
        ),
        "guidelines": "Use whenever the speaker mentions time, urgency, minutes, hours, speed, or deadlines.",
        "tags": ["eclipse", "timer", "countdown", "urgency", "pie_chart", "time"],
        "sfx": ["eclipse_ticks"],
        "requires_mask": False,
        "supports_3d": False,
        "props": {
            "small_line": {"type": "string", "default": "takes"},
            "big_line": {"type": "string", "default": "two minutes"},
            "timer_label": {"type": "string", "default": "02:00"},
            "art": {"type": "string", "enum": ["auto", *ECLIPSE_ART_CHOICES], "default": "bulb"},
            "accent_hex": {"type": "string", "default": "#d30d0f"},
        },
    },
    {
        "id": "ec_marquee_scroll",
        "name": "Eclipse: Giant Kinetic Marquee",
        "category": "typography",
        "track": "motion_graphics",
        "mode": "overlay",
        "accent": "#d30d0f",
        "icon": "move-horizontal",
        "summary": (
            "Signature blurred giant foreground editorial word scrolling across the bottom edge with a "
            "crisp crimson pill tag."
        ),
        "guidelines": "Layer over talking-head A-roll for instant kinetic depth without interrupting the speaker.",
        "tags": ["eclipse", "marquee", "kinetic_type", "scroll", "overlay", "typography"],
        "sfx": ["eclipse_whoosh"],
        "requires_mask": False,
        "supports_3d": False,
        "props": {
            "word": {"type": "string", "default": "ECLIPSE"},
            "tag": {"type": "string", "default": "FOCUS · MOMENT"},
            "accent_hex": {"type": "string", "default": "#d30d0f"},
        },
    },
    {
        "id": "ec_3d_polyhedron",
        "name": "Eclipse: 3D Flat-Shaded Solid",
        "category": "3d_object",
        "track": "motion_graphics",
        "mode": "frame",
        "accent": "#d30d0f",
        "icon": "box",
        "summary": (
            "Pure black editorial poster with real-time 3D flat-shaded rotating icosahedron, cube, and "
            "octahedron + crimson accent dot."
        ),
        "guidelines": "Use for systems, architecture, 3D/tech concepts, or fast list beats.",
        "tags": ["eclipse", "3d", "polyhedron", "geometry", "dark", "minimal"],
        "sfx": ["eclipse_whoosh", "eclipse_thump"],
        "requires_mask": False,
        "supports_3d": True,
        "props": {
            "small_line": {"type": "string", "default": "the 3D"},
            "big_line": {"type": "string", "default": "objects"},
            "margin_label": {"type": "string", "default": "03 OF 04"},
            "accent_hex": {"type": "string", "default": "#d30d0f"},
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
                "supports_3d": spec["supports_3d"],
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
                f'"""{spec["name"]} ({eid}) — Ported from Eclipse Skill (MIT)."""\n\n'
                "from __future__ import annotations\n\n"
                "import numpy as np\n\n"
                "from app.core.eclipse_styles import dispatch_eclipse_frame\n"
                "from app.core.render_primitives import EffectRenderContext\n\n\n"
                "def apply_frame(\n"
                "    frame_bgr: np.ndarray, progress: float, frame_idx: int, event, context: EffectRenderContext\n"
                ") -> np.ndarray:\n"
                f'    return dispatch_eclipse_frame("{eid}", frame_bgr, progress, frame_idx, event, context)\n'
            )
        else:
            renderer_code = (
                f'"""{spec["name"]} ({eid}) — Ported from Eclipse Skill (MIT)."""\n\n'
                "from __future__ import annotations\n\n"
                "from PIL import Image\n\n"
                "from app.core.eclipse_styles import dispatch_eclipse_overlay\n"
                "from app.core.render_primitives import EffectRenderContext\n\n\n"
                "def draw_overlay_rgba(\n"
                "    canvas: Image.Image, progress: float, frame_idx: int, event, context: EffectRenderContext\n"
                "):\n"
                f'    dispatch_eclipse_overlay("{eid}", canvas, progress, frame_idx, event, context)\n'
            )

        (folder / "renderer.py").write_text(renderer_code, encoding="utf-8")
        (folder / "CREDITS.txt").write_text(ECLIPSE_CREDITS, encoding="utf-8")

    reg = EffectRegistry(reg_dir)
    generated = 0
    for spec in SKILLS:
        gif = ensure_plugin_preview_gif(spec["id"], registry=reg, force_refresh=True)
        if gif and gif.is_file():
            generated += 1
    print(f"Installed {len(SKILLS)} Eclipse skills & generated {generated}/{len(SKILLS)} looping preview.gif files.")


if __name__ == "__main__":
    main()
