"""Install all 15 Amethyst Glass (`am_*`, 8) + Gym / Hype Edits (`gy_*`, 7) skills & generate preview GIFs."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
REGISTRY_DIR = ROOT / "effects_registry"
sys.path.insert(0, str(ROOT / "backend"))

from app.core.render_primitives import EffectRenderContext  # noqa: E402
from app.schemas.composition import CompositionEvent, EventPosition  # noqa: E402
from app.schemas.visual_analysis import FrameVisualTelemetry, VisualAnalysisDocument  # noqa: E402
from app.services.effect_registry import EffectRegistry  # noqa: E402

AMETHYST_SKILLS: list[dict[str, Any]] = [
    {
        "id": "am_glass_turntable_poster",
        "name": "Amethyst: 3D Glass Turntable Poster",
        "category": "stylistic",
        "default_track": "motion_graphics",
        "description": (
            "Luxury pastel lavender dashed-grid poster with blur-wiping Bodoni Moda Italic violet display word, "
            "rising/spinning 3D Cycles violet-glass object (gem/zero 48-frame turntable or 11 glass renders), "
            "4-point star glints, rotating blurred petals, and white-bloom cut edges."
        ),
        "tags": ["amethyst", "lavender", "3d_glass", "turntable", "poster", "editorial"],
        "sfx": "am_shimmer",
        "params": {
            "kicker": {"type": "string", "default": "makes every edit look", "maxLength": 42},
            "display_word": {"type": "string", "default": "PREMIUM", "maxLength": 16},
            "glass_object": {
                "type": "string",
                "enum": [
                    "gem",
                    "crystal",
                    "card",
                    "crown",
                    "cursor",
                    "link",
                    "play",
                    "queen",
                    "rook_black",
                    "timeline",
                    "zero",
                ],
                "default": "gem",
            },
            "red_emphasis": {"type": "boolean", "default": False},
        },
    },
    {
        "id": "am_violet_stage",
        "name": "Amethyst: Royal Violet 3D Stage",
        "category": "stylistic",
        "default_track": "motion_graphics",
        "description": (
            "Deep royal-violet vertical ribbon sliding down from the top and unfolding into a 3D perspective "
            "stage platform with stacked uppercase white lines and giant shadowed white Bodoni display type."
        ),
        "tags": ["amethyst", "stage", "3d_perspective", "violet", "reveal"],
        "sfx": "am_boom",
        "params": {
            "ribbon_lines": {"type": "string", "default": "IT WAS|ALL DONE|INSIDE", "maxLength": 64},
            "stage_word": {"type": "string", "default": "STUDIO", "maxLength": 14},
        },
    },
    {
        "id": "am_exploded_glass_stack",
        "name": "Amethyst: Exploded 3D Glass Stack",
        "category": "ui_graphic",
        "default_track": "motion_graphics",
        "description": (
            "Isometric 3D exploded-layer breakdown where 3 frosted lavender glass panes (Grid + Light, 3D Glass, "
            "Display Word) pull apart vertically with dotted callout leader lines and crisp uppercase labels."
        ),
        "tags": ["amethyst", "exploded_view", "3d_layers", "explainer", "glass"],
        "sfx": "am_shimmer",
        "params": {
            "display_word": {"type": "string", "default": "EXACTLY", "maxLength": 14},
            "subtitle": {"type": "string", "default": "how it comes together", "maxLength": 40},
            "pane_word": {"type": "string", "default": "PREMIUM", "maxLength": 12},
            "label_top": {"type": "string", "default": "THE WORD", "maxLength": 20},
            "label_mid": {"type": "string", "default": "GLASS 3D", "maxLength": 20},
            "label_bottom": {"type": "string", "default": "GRID + LIGHT", "maxLength": 20},
        },
    },
    {
        "id": "am_hero_silhouette_row",
        "name": "Amethyst: Violet Hero Silhouette Row",
        "category": "stylistic",
        "default_track": "motion_graphics",
        "description": (
            "Five CC0 human portrait silhouettes rising from the bottom with the center hero illuminated in "
            "luminous Amethyst violet gradient beneath a giant condensed Bodoni display headline."
        ),
        "tags": ["amethyst", "silhouettes", "stand_out", "hero", "poster"],
        "sfx": "am_air_bloom",
        "params": {
            "kicker": {"type": "string", "default": "you can make any style", "maxLength": 42},
            "display_word": {"type": "string", "default": "YOURS", "maxLength": 14},
        },
    },
    {
        "id": "am_walking_crowd_path",
        "name": "Amethyst: Walking Crowd Perspective",
        "category": "stylistic",
        "default_track": "motion_graphics",
        "description": (
            "Winding S-curve stream of walking CC0 human silhouettes receding smoothly into a soft lavender "
            "horizon on a dashed architectural grid poster."
        ),
        "tags": ["amethyst", "crowd", "journey", "perspective", "poster"],
        "sfx": "am_air_bloom",
        "params": {
            "kicker": {"type": "string", "default": "all the way to", "maxLength": 42},
            "display_word": {"type": "string", "default": "THE END", "maxLength": 14},
        },
    },
    {
        "id": "am_behind_head_glass",
        "name": "Amethyst: Behind-Head Lavender & Glass",
        "category": "matting_depth",
        "default_track": "behind_subject",
        "description": (
            "Real-color speaker foreground cut-out standing over the lavender dashed-grid page with a floating "
            "3D violet-glass crystal/gem behind the head, bold Bodoni title above, and blurred petal in front."
        ),
        "tags": ["amethyst", "behind_subject", "matting", "3d_glass", "speaker"],
        "sfx": "am_air_bloom",
        "params": {
            "kicker": {"type": "string", "default": "built right", "maxLength": 36},
            "display_word": {"type": "string", "default": "BEHIND", "maxLength": 14},
            "glass_object": {
                "type": "string",
                "enum": ["crystal", "gem", "crown", "play", "link", "zero"],
                "default": "crystal",
            },
        },
    },
    {
        "id": "am_antigravity_float_strike",
        "name": "Amethyst: Anti-Gravity Float / Strike",
        "category": "stylistic",
        "default_track": "motion_graphics",
        "description": (
            "Zero-gravity upward drift of 6 translucent 3D violet-glass objects at layered depth-of-field blurs, "
            "or a bold crimson diagonal slash striking through a single glass card/link for negation hooks."
        ),
        "tags": ["amethyst", "antigravity", "3d_glass", "negation", "strike"],
        "sfx": "am_shimmer",
        "params": {
            "mode": {"type": "string", "enum": ["float", "strike"], "default": "float"},
            "kicker": {"type": "string", "default": "effortless", "maxLength": 36},
            "display_word": {"type": "string", "default": "ANTIGRAVITY", "maxLength": 16},
            "glass_object": {"type": "string", "enum": ["card", "link", "zero", "crown"], "default": "card"},
        },
    },
    {
        "id": "am_cursor_click_ripple",
        "name": "Amethyst: Glass Cursor Click & Ripple",
        "category": "ui_graphic",
        "default_track": "motion_graphics",
        "description": (
            "Thin dashed architectural orbit arcs paired with a 3D violet-glass cursor gliding into frame and "
            "clicking with expanding concentric violet ripple rings and star glint."
        ),
        "tags": ["amethyst", "cursor", "ripple", "click", "cta"],
        "sfx": "am_pop",
        "params": {
            "kicker": {"type": "string", "default": "ready to", "maxLength": 36},
            "display_word": {"type": "string", "default": "SHOW YOU", "maxLength": 16},
        },
    },
]

GYM_SKILLS: list[dict[str, Any]] = [
    {
        "id": "gy_slit_red_title",
        "name": "Gym: Slit Reveal + Red Anton Title",
        "category": "matting_depth",
        "default_track": "behind_subject",
        "description": (
            "Signature Discipline gym hook: horizontal slit opens behind the full-color cut-out subject revealing "
            "flickering high-contrast B&W plates and a massive stretched crimson Anton headline."
        ),
        "tags": ["gym", "hype", "behind_subject", "anton", "red_title", "bw_flicker"],
        "sfx": "gy_static",
        "params": {
            "word": {"type": "string", "default": "DISCIPLINE", "maxLength": 18},
            "word_color": {"type": "string", "default": "#DE171A", "maxLength": 9},
        },
    },
    {
        "id": "gy_bw_plate_flicker",
        "name": "Gym: Behind-Subject B&W Plate Strobe",
        "category": "matting_depth",
        "default_track": "behind_subject",
        "description": (
            "Full-background alternating bright & low-key crushed B&W plates flickering every 2-4 frames behind "
            "the full-color cut-out speaker, with optional giant crimson Anton punch word."
        ),
        "tags": ["gym", "hype", "behind_subject", "bw_flicker", "strobe"],
        "sfx": "gy_static",
        "params": {
            "show_word": {"type": "boolean", "default": True},
            "word": {"type": "string", "default": "FOCUS", "maxLength": 16},
            "word_color": {"type": "string", "default": "#DE171A", "maxLength": 9},
        },
    },
    {
        "id": "gy_sweep_bw_bands",
        "name": "Gym: Sweeping / Pivoting B&W Bands",
        "category": "matting_depth",
        "default_track": "behind_subject",
        "description": (
            "Traveling vertical window, sweeping diagonal band, or rotating pivoting diagonal band of flickering "
            "B&W plates cutting cleanly behind the full-color cut-out subject."
        ),
        "tags": ["gym", "hype", "behind_subject", "bands", "diagonal", "pivot"],
        "sfx": "vl_shutter_1",
        "params": {
            "mode": {"type": "string", "enum": ["diagonal", "vertical", "pivot"], "default": "diagonal"},
            "direction": {"type": "string", "enum": ["right", "left"], "default": "right"},
        },
    },
    {
        "id": "gy_side_panels_outro",
        "name": "Gym: Side Panels / Isolation Outro",
        "category": "matting_depth",
        "default_track": "behind_subject",
        "description": (
            "Symmetrical high-contrast B&W side panels squeezing in from left & right edges behind the speaker, "
            "or a dramatic black cinema shutter closing top-and-bottom for a solo isolation outro."
        ),
        "tags": ["gym", "hype", "behind_subject", "panels", "outro"],
        "sfx": "vl_shutter_2",
        "params": {
            "mode": {"type": "string", "enum": ["panels", "outro"], "default": "panels"},
        },
    },
    {
        "id": "gy_clone_rise_split",
        "name": "Gym: Rise & Clone Subject Split",
        "category": "matting_depth",
        "default_track": "behind_subject",
        "description": (
            "Iconic Premiere-style Rise/Clone split: two cropped echoes of the cut-out subject rise upward and "
            "slide symmetrically outward left & right from behind the full-color center speaker."
        ),
        "tags": ["gym", "hype", "clone", "rise", "echo", "behind_subject"],
        "sfx": "vl_glitch",
        "params": {},
    },
    {
        "id": "gy_stepped_white_wipe",
        "name": "Gym: 4-Step White Flash Wipe",
        "category": "transition",
        "default_track": "motion_graphics",
        "description": (
            "Hard rhythmic 4-step horizontal staircase shutter wipe edged with bright solid-white flash bars "
            "snapping cleanly onto beat subdivisions."
        ),
        "tags": ["gym", "hype", "transition", "wipe", "shutter", "beat"],
        "sfx": "vl_shutter_3",
        "params": {},
    },
    {
        "id": "gy_border_punch_focus",
        "name": "Gym: White Border Punch / Rack Focus",
        "category": "camera",
        "default_track": "video_fx",
        "description": (
            "High-impact beat punch-in zoom with contracting thick white frame border, or crisp lens rack-focus "
            "blur-to-sharp entrance graded with the Gym teal-green / warm-skin LUT."
        ),
        "tags": ["gym", "hype", "border", "zoom", "rack_focus", "teal_lut"],
        "sfx": "vl_flash",
        "params": {
            "mode": {"type": "string", "enum": ["border", "focus"], "default": "border"},
            "edge_side": {"type": "string", "enum": ["none", "left", "right"], "default": "none"},
        },
    },
]


def _write_skill(spec: dict[str, Any], suite: str) -> None:
    sid = spec["id"]
    folder = REGISTRY_DIR / sid
    folder.mkdir(parents=True, exist_ok=True)
    manifest = {
        "id": sid,
        "name": spec["name"],
        "category": spec["category"],
        "engine": "ffmpeg_cv",
        "version": "1.0.0",
        "description": spec["description"],
        "ai_summary": spec["description"],
        "ai_usage_guidelines": (
            "Use during key punchline, hook, or transition beats matching the Amethyst Glass lavender aesthetic."
            if suite == "amethyst"
            else "Use on energetic beat drops, emphasis hooks, or kinetic transitions in Gym / Hype Edits mode."
        ),
        "default_track": spec["default_track"],
        "supported_orientations": ["portrait", "landscape", "square"],
        "tags": spec["tags"],
        "constraints": {
            "min_duration_sec": 0.4,
            "max_duration_sec": 8.0,
            "avoid_face_overlap": False,
            "requires_subject_mask": spec["default_track"] == "behind_subject",
        },
        "parameters_schema": {
            "type": "object",
            "properties": spec["params"],
            "additionalProperties": False,
        },
        "default_sfx": spec["sfx"],
    }
    (folder / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    mod_name = "amethyst_styles" if suite == "amethyst" else "gym_styles"
    dispatch_fn = "dispatch_amethyst_frame" if suite == "amethyst" else "dispatch_gym_frame"
    shim = f'''"""Auto-generated renderer shim for `{sid}`."""

from __future__ import annotations

from typing import Any

import numpy as np

from app.core.{mod_name} import {dispatch_fn}
from app.core.render_primitives import EffectRenderContext


def apply_frame(
    frame_bgr: np.ndarray,
    progress: float,
    frame_idx: int,
    event: Any,
    ctx: EffectRenderContext,
) -> np.ndarray:
    return {dispatch_fn}("{sid}", frame_bgr, progress, frame_idx, event, ctx)
'''
    (folder / "renderer.py").write_text(shim, encoding="utf-8")


def _make_preview_bg(w: int = 360, h: int = 202) -> np.ndarray:
    y = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None]
    x = np.linspace(0.0, 1.0, w, dtype=np.float32)[None, :]
    img = np.zeros((h, w, 3), dtype=np.uint8)
    spot = np.clip(1.0 - np.sqrt((x - 0.5) ** 2 + (y - 0.42) ** 2) * 1.4, 0.0, 1.0)
    img[:, :, 0] = np.clip(40 + 42 * spot, 0, 255).astype(np.uint8)
    img[:, :, 1] = np.clip(36 + 44 * spot, 0, 255).astype(np.uint8)
    img[:, :, 2] = np.clip(32 + 50 * spot, 0, 255).astype(np.uint8)
    cv2.ellipse(img, (w // 2, int(h * 0.86)), (int(w * 0.20), int(h * 0.24)), 0, 180, 360, (44, 34, 28), -1)
    cv2.rectangle(img, (int(w * 0.30), int(h * 0.86)), (int(w * 0.70), h), (44, 34, 28), -1)
    cv2.ellipse(img, (w // 2, int(h * 0.48)), (int(w * 0.09), int(h * 0.16)), 0, 0, 360, (140, 174, 222), -1)
    cv2.ellipse(img, (w // 2, int(h * 0.37)), (int(w * 0.095), int(h * 0.085)), 0, 180, 360, (24, 24, 28), -1)
    return img


def _generate_preview_gif(registry: EffectRegistry, skill_id: str) -> None:
    reg = registry.get(skill_id)
    assert reg is not None
    mod = registry.load_python_renderer(skill_id)
    assert mod is not None

    w, h = 360, 202
    base = _make_preview_bg(w, h)
    va = VisualAnalysisDocument(
        project_id="preview",
        a_roll_version=1,
        sample_fps=2.0,
        duration_sec=3.0,
        width=w,
        height=h,
        frames=[
            FrameVisualTelemetry(timestamp_sec=t * 0.5, face_box_norm=[0.41, 0.30, 0.18, 0.34], eye_line_y_norm=0.45)
            for t in range(7)
        ],
    )
    ctx = EffectRenderContext(width=w, height=h, fps=12.0, duration_sec=3.0, visual_analysis=va)
    params = registry.apply_parameter_defaults(skill_id, {})
    ev = CompositionEvent(
        event_id=f"prev_{skill_id}",
        effect_id=skill_id,
        track=reg.manifest.default_track,
        start_sec=0.0,
        end_sec=2.5,
        position=EventPosition(anchor="center", x_norm=0.5, y_norm=0.5),
        parameters=params,
    )

    frames: list[Image.Image] = []
    n_frames = 18
    for idx in range(n_frames):
        prog = idx / float(max(1, n_frames - 1))
        ctx.current_frame_bgr = base.copy()
        out = mod.apply_frame(base.copy(), prog, idx * 2, ev, ctx)
        rgb = cv2.cvtColor(out, cv2.COLOR_BGR2RGB)
        frames.append(Image.fromarray(rgb).convert("P", palette=Image.Palette.ADAPTIVE, colors=160))

    gif_path = REGISTRY_DIR / skill_id / "preview.gif"
    frames[0].save(
        gif_path,
        save_all=True,
        append_images=frames[1:],
        duration=110,
        loop=0,
        optimize=True,
    )


def main() -> None:
    all_specs = [(s, "amethyst") for s in AMETHYST_SKILLS] + [(s, "gym") for s in GYM_SKILLS]
    for spec, suite in all_specs:
        _write_skill(spec, suite)

    registry = EffectRegistry(REGISTRY_DIR)
    for spec, _ in all_specs:
        _generate_preview_gif(registry, spec["id"])
    print(f"Installed {len(all_specs)} skills & generated {len(all_specs)}/{len(all_specs)} looping preview.gif files.")


if __name__ == "__main__":
    main()
