"""Register all 18 new skills (7 Lightbox `lb_*`, 6 Vlog Edits `vl_*`, 5 remaining Eclipse `ec_*`) & build GIFs."""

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

SKILLS: list[dict] = [
    # ------------------------------------------------------------------ 7 Lightbox Editorial (`lb_*`)
    {
        "id": "lb_receipt_printer",
        "suite": "lightbox",
        "name": "Lightbox: Thermal Receipt Printer",
        "category": "ui_graphic",
        "track": "motion_graphics",
        "mode": "frame",
        "accent": "#f0352b",
        "icon": "receipt",
        "summary": (
            "Window-shadow spotlight studio ground with a glossy black thermal printer feeding a jagged-edge "
            "itemized receipt upward + sweeping crimson accent label."
        ),
        "guidelines": "Use to break down costs, effort, myths, or old-way checklists in editorial talking-head reels.",
        "tags": ["lightbox", "receipt", "spotlight", "editorial", "cost", "list"],
        "sfx": ["lb_paper", "lb_label"],
        "requires_mask": False,
        "props": {
            "setup_line": {"type": "string", "default": "you needed"},
            "receipt_title": {"type": "string", "default": "ONE EDIT"},
            "receipt_sub": {"type": "string", "default": "before AI"},
            "items": {"type": "string", "default": "After Effects:1x|Hours:a lot|Skills:a lot"},
            "label_text": {"type": "string", "default": "a lot of skills"},
            "accent_hex": {"type": "string", "default": "#f0352b"},
        },
    },
    {
        "id": "lb_chrome_stopwatch",
        "suite": "lightbox",
        "name": "Lightbox: Chrome Stopwatch",
        "category": "ui_graphic",
        "track": "motion_graphics",
        "mode": "frame",
        "accent": "#f0352b",
        "icon": "timer",
        "summary": (
            "Brushed metallic chrome stopwatch on a sunlit window-shadow spotlight ground with sweeping crimson "
            "sector, Instrument Serif Italic setup, red label & pen strikethrough."
        ),
        "guidelines": "Use for speed comparisons ('two minutes instead of two hours'), efficiency, or time savings.",
        "tags": ["lightbox", "stopwatch", "time", "comparison", "spotlight", "editorial"],
        "sfx": ["eclipse_ticks", "lb_label", "lb_pen"],
        "requires_mask": False,
        "props": {
            "setup_line": {"type": "string", "default": "when an idea takes"},
            "highlight_label": {"type": "string", "default": "two minutes"},
            "strike_prefix": {"type": "string", "default": "instead of"},
            "strike_word": {"type": "string", "default": "two hours"},
            "accent_hex": {"type": "string", "default": "#f0352b"},
        },
    },
    {
        "id": "lb_glass_edge_card",
        "suite": "lightbox",
        "name": "Lightbox: Glass Running-Edge Card",
        "category": "ui_graphic",
        "track": "motion_graphics",
        "mode": "overlay",
        "accent": "#f0352b",
        "icon": "layers",
        "summary": (
            "Dark obsidian glass card with an animated glowing specular light running around its edge and "
            "sequential red italic numbered rows."
        ),
        "guidelines": "Overlay over the lower chest band for 2-4 crisp numbered steps while keeping speaker visible.",
        "tags": ["lightbox", "glass_card", "steps", "obsidian", "editorial"],
        "sfx": ["lb_card"],
        "requires_mask": False,
        "props": {
            "title": {"type": "string", "default": "How it works"},
            "rows": {"type": "string", "default": "Film it once|AI edits every beat|Export ready in minutes"},
            "accent_hex": {"type": "string", "default": "#f0352b"},
        },
    },
    {
        "id": "lb_behind_head_word_tiles",
        "suite": "lightbox",
        "name": "Lightbox: Behind-Head Word & Tiles",
        "category": "matting_depth",
        "track": "behind_subject",
        "mode": "frame",
        "accent": "#f0352b",
        "icon": "layout-grid",
        "summary": (
            "Keeps real-color speaker in foreground while a giant bold white word rises behind their hair "
            "and a scrolling row of rounded video tiles glides behind their head."
        ),
        "guidelines": "Use for punchy single-word emphasis or showcasing portfolio/clip depth behind the presenter.",
        "tags": ["lightbox", "behind_subject", "big_word", "tiles", "facecam"],
        "sfx": ["whoosh_soft"],
        "requires_mask": True,
        "props": {
            "word": {"type": "string", "default": "SHOW"},
            "mode": {"type": "string", "enum": ["word_and_tiles", "word", "tiles"], "default": "word_and_tiles"},
        },
    },
    {
        "id": "lb_selection_drag_box",
        "suite": "lightbox",
        "name": "Lightbox: Selection Drag Box",
        "category": "typography",
        "track": "motion_graphics",
        "mode": "frame",
        "accent": "#f0352b",
        "icon": "highlighter",
        "summary": (
            "Sunlit spotlight editorial scene where ghost grey text turns jet-black as an I-beam selection "
            "box drags across the phrase, finished with a hand-drawn red pen circle."
        ),
        "guidelines": "Use to spotlight one critical concept, rule, or takeaway phrase.",
        "tags": ["lightbox", "selection_box", "pen_circle", "spotlight", "typography"],
        "sfx": ["agency_keyboard_type", "lb_pen"],
        "requires_mask": False,
        "props": {
            "kicker": {"type": "string", "default": "focus on the"},
            "phrase": {"type": "string", "default": "key moment"},
            "accent_hex": {"type": "string", "default": "#f0352b"},
        },
    },
    {
        "id": "lb_cutout_video_word",
        "suite": "lightbox",
        "name": "Lightbox: Video-Filled Cutout Word",
        "category": "typography",
        "track": "motion_graphics",
        "mode": "frame",
        "accent": "#f0352b",
        "icon": "type",
        "summary": (
            "Giant bold editorial display word on a sunlit spotlight ground whose letterforms fill "
            "bottom-to-top with live moving video imagery."
        ),
        "guidelines": "Use for high-impact chapter transitions or bold single-word reveals.",
        "tags": ["lightbox", "cutout_word", "video_mask", "spotlight", "typography"],
        "sfx": ["whoosh_soft", "lb_label"],
        "requires_mask": False,
        "props": {
            "kicker": {"type": "string", "default": "built from your own"},
            "word": {"type": "string", "default": "CLIPS"},
        },
    },
    {
        "id": "lb_circle_wipe_split",
        "suite": "lightbox",
        "name": "Lightbox: Circle Wipe Split Panel",
        "category": "stylistic",
        "track": "motion_graphics",
        "mode": "frame",
        "accent": "#f0352b",
        "icon": "panel-top",
        "summary": (
            "Signature expanding white circle wipe opening into a top-half editorial spotlight panel "
            "(italic serif + bold headline + crimson label) with the speaker framed live below."
        ),
        "guidelines": "Use for major story turns ('now', 'here is the shift') keeping the speaker on screen.",
        "tags": ["lightbox", "circle_wipe", "split_screen", "spotlight", "editorial"],
        "sfx": ["whoosh_soft", "lb_label"],
        "requires_mask": False,
        "props": {
            "italic_line": {"type": "string", "default": "one simple"},
            "bold_line": {"type": "string", "default": "spotlight"},
            "badge": {"type": "string", "default": "THE TURN"},
            "accent_hex": {"type": "string", "default": "#f0352b"},
        },
    },
    # ------------------------------------------------------------------ 6 Vlog Edits Cinematic (`vl_*`)
    {
        "id": "vl_gold_place_title",
        "suite": "vlog_edits",
        "name": "Vlog: Tall Gold Place Name",
        "category": "matting_depth",
        "track": "behind_subject",
        "mode": "frame",
        "accent": "#f6b808",
        "icon": "map-pin",
        "summary": (
            "Ultra-tall squeezed gold Bodoni Moda serif place/topic title blinking on behind the subject "
            "with warm film grade & smooth left-to-right car-pass wipe exit."
        ),
        "guidelines": "Use on the beat drop for travel locations, cities, events, or dramatic chapter titles.",
        "tags": ["vlog_edits", "gold_title", "bodoni", "behind_subject", "travel", "cinematic"],
        "sfx": ["vl_sub", "vl_shutter_1"],
        "requires_mask": True,
        "props": {
            "place_name": {"type": "string", "default": "SINGAPORE"},
            "gold_hex": {"type": "string", "default": "#f6b808"},
            "behind_subject": {"type": "boolean", "default": True},
            "exit_mode": {"type": "string", "enum": ["wipe", "fade", "cut"], "default": "wipe"},
        },
    },
    {
        "id": "vl_silhouette_flash",
        "suite": "vlog_edits",
        "name": "Vlog: White Silhouette Flash",
        "category": "matting_depth",
        "track": "behind_subject",
        "mode": "frame",
        "accent": "#f6b808",
        "icon": "zap",
        "summary": (
            "Signature 4-frame glowing white person silhouette flash bridging cuts over warm film-graded "
            "footage (never a harsh full-white flash)."
        ),
        "guidelines": "Use on rhythmic beat cuts or energetic montage transitions when a person is in frame.",
        "tags": ["vlog_edits", "silhouette_flash", "transition", "glow", "cinematic"],
        "sfx": ["vl_flash", "vl_shutter_2"],
        "requires_mask": True,
        "props": {
            "stutter": {"type": "boolean", "default": False},
        },
    },
    {
        "id": "vl_camcorder_rec",
        "suite": "vlog_edits",
        "name": "Vlog: Camcorder REC Viewfinder",
        "category": "stylistic",
        "track": "motion_graphics",
        "mode": "overlay",
        "accent": "#e12028",
        "icon": "video",
        "summary": (
            "Authentic cinema camcorder viewfinder overlay: faint rule-of-thirds grid, + side reticles, "
            "corner brackets, flickering REC, pulsing red dot & live Space Mono timecode."
        ),
        "guidelines": "Layer over travel, day-in-my-life, event recap, or behind-the-scenes vlog clips.",
        "tags": ["vlog_edits", "camcorder", "rec", "viewfinder", "timecode", "cinematic"],
        "sfx": ["vl_beep"],
        "requires_mask": False,
        "props": {
            "sub_label": {"type": "string", "default": "JUST HIT"},
            "show_timecode": {"type": "boolean", "default": True},
        },
    },
    {
        "id": "vl_typed_opener",
        "suite": "vlog_edits",
        "name": "Vlog: Top-Left Typed Opener",
        "category": "typography",
        "track": "motion_graphics",
        "mode": "overlay",
        "accent": "#f6b808",
        "icon": "terminal",
        "summary": (
            "Top-left two-line unboxed all-caps Inter Tight vlog hook title typing on letter-by-letter "
            "with a blinking block cursor."
        ),
        "guidelines": "Use during the opening 0-3s build before the music drop or at the start of a new section.",
        "tags": ["vlog_edits", "typewriter", "opener", "hook", "typography"],
        "sfx": ["vl_tick"],
        "requires_mask": False,
        "props": {
            "top_line": {"type": "string", "default": "ONE DAY"},
            "bottom_line": {"type": "string", "default": "TWO WHEELS"},
        },
    },
    {
        "id": "vl_tile_cascade_pip",
        "suite": "vlog_edits",
        "name": "Vlog: Tile Cascade / Slide PiP",
        "category": "stylistic",
        "track": "motion_graphics",
        "mode": "frame",
        "accent": "#f6b808",
        "icon": "grid",
        "summary": (
            "Incoming shot building piece-by-piece in 3x3 jumping mosaic tiles OR a borderless "
            "motion-blurred corner PiP window sliding in smoothly."
        ),
        "guidelines": "Use during rhythmic montage builds and kinetic travel/event sequences.",
        "tags": ["vlog_edits", "tile_cascade", "pip", "mosaic", "montage"],
        "sfx": ["vl_tick", "vl_shutter_3"],
        "requires_mask": False,
        "props": {
            "kind": {"type": "string", "enum": ["slide", "tiles"], "default": "tiles"},
            "corner": {"type": "string", "enum": ["tr", "tl", "br", "bl"], "default": "tr"},
            "size": {"type": "number", "default": 0.34, "minimum": 0.18, "maximum": 0.45},
        },
    },
    {
        "id": "vl_whip_blur_cut",
        "suite": "vlog_edits",
        "name": "Vlog: Motion-Blur Whip + Film LUT",
        "category": "transition",
        "track": "motion_graphics",
        "mode": "frame",
        "accent": "#f6b808",
        "icon": "wind",
        "summary": (
            "Fast directional pan or zoom-in motion-blur whip transition paired with Vlog Edits warm "
            "violet-shadow & amber-highlight film LUT."
        ),
        "guidelines": "Use for energetic beat-synced cut bridges in travel, automotive, or lifestyle reels.",
        "tags": ["vlog_edits", "whip_pan", "motion_blur", "film_lut", "transition"],
        "sfx": ["vl_whip", "vl_shutter_4"],
        "requires_mask": False,
        "props": {
            "direction": {"type": "string", "enum": ["right", "left", "up", "down", "in"], "default": "right"},
        },
    },
    # ------------------------------------------------------------------ 5 Remaining Eclipse Extras (`ec_*`)
    {
        "id": "ec_tv_eye_screen",
        "suite": "eclipse",
        "name": "Eclipse: Vintage TV Scanned Eye",
        "category": "stylistic",
        "track": "motion_graphics",
        "mode": "frame",
        "accent": "#d30d0f",
        "icon": "tv",
        "summary": (
            "Light Eclipse poster with vintage CRT television, moving/blinking scanned eye, glowing red "
            "iris, CRT scanlines & jumping white corner square."
        ),
        "guidelines": "Use for attention, watching, media, audience, or 'something new on screen' lines.",
        "tags": ["eclipse", "tv", "eye", "crt", "moving_poster", "editorial"],
        "sfx": ["eclipse_whoosh", "eclipse_thump"],
        "requires_mask": False,
        "props": {
            "small_line": {"type": "string", "default": "there's something"},
            "big_line": {"type": "string", "default": "new"},
            "margin_label": {"type": "string", "default": "CHANNEL · 04"},
            "accent_hex": {"type": "string", "default": "#d30d0f"},
        },
    },
    {
        "id": "ec_watch_hands",
        "suite": "eclipse",
        "name": "Eclipse: Spinning Pocket Watch",
        "category": "ui_graphic",
        "track": "motion_graphics",
        "mode": "frame",
        "accent": "#d30d0f",
        "icon": "clock",
        "summary": (
            "Light Eclipse poster featuring a vintage pocket watch over a crimson disc with live spinning "
            "hour, minute, and crimson second hands."
        ),
        "guidelines": "Use when talking about hours wasted, speed, patience, or long timelines.",
        "tags": ["eclipse", "watch", "clock", "time", "moving_poster"],
        "sfx": ["eclipse_ticks"],
        "requires_mask": False,
        "props": {
            "small_line": {"type": "string", "default": "a lot of"},
            "big_line": {"type": "string", "default": "hours"},
            "margin_label": {"type": "string", "default": "STILL RENDERING"},
            "accent_hex": {"type": "string", "default": "#d30d0f"},
        },
    },
    {
        "id": "ec_slabs_reveal",
        "suite": "eclipse",
        "name": "Eclipse: Sliced Slabs Reveal",
        "category": "stylistic",
        "track": "motion_graphics",
        "mode": "frame",
        "accent": "#d30d0f",
        "icon": "align-justify",
        "summary": (
            "Dark Eclipse poster where a monochrome cutout is sliced into 8 horizontal slabs that slam "
            "together alternating left & right over a crimson disc."
        ),
        "guidelines": "Use for building systems, assembly, transformation, or step-by-step construction beats.",
        "tags": ["eclipse", "slabs", "slice", "reveal", "dark", "moving_poster"],
        "sfx": ["eclipse_whoosh", "eclipse_thump"],
        "requires_mask": False,
        "props": {
            "small_line": {"type": "string", "default": "built from"},
            "big_line": {"type": "string", "default": "pieces"},
            "art": {"type": "string", "enum": ["auto", *ECLIPSE_ART_CHOICES], "default": "bust"},
            "accent_hex": {"type": "string", "default": "#d30d0f"},
        },
    },
    {
        "id": "ec_wheel_fan",
        "suite": "eclipse",
        "name": "Eclipse: Spinning Cutout Wheel",
        "category": "stylistic",
        "track": "motion_graphics",
        "mode": "frame",
        "accent": "#d30d0f",
        "icon": "loader",
        "summary": (
            "Light Eclipse poster where 8 copies of a monochrome cutout fan radially out around a rotating "
            "crimson hub for surreal multiplication emphasis."
        ),
        "guidelines": "Use for scaling, multiplying output, many hands/people, or viral reach lines.",
        "tags": ["eclipse", "wheel", "multiply", "surreal", "moving_poster"],
        "sfx": ["eclipse_whoosh"],
        "requires_mask": False,
        "props": {
            "small_line": {"type": "string", "default": "every"},
            "big_line": {"type": "string", "default": "angle"},
            "art": {"type": "string", "enum": ["auto", *ECLIPSE_ART_CHOICES], "default": "hand"},
            "accent_hex": {"type": "string", "default": "#d30d0f"},
        },
    },
    {
        "id": "ec_lamp_reveal",
        "suite": "eclipse",
        "name": "Eclipse: Studio Lamp & Barcode",
        "category": "stylistic",
        "track": "motion_graphics",
        "mode": "frame",
        "accent": "#d30d0f",
        "icon": "sun",
        "summary": (
            "Light Eclipse poster starting in dramatic darkness as a directional studio lamp illuminates "
            "the cutout & crimson disc, anchored by a Swiss editorial barcode."
        ),
        "guidelines": "Use for dramatic reveals, clarity moments, or opening hooks (at most twice per video).",
        "tags": ["eclipse", "lamp", "barcode", "reveal", "moving_poster"],
        "sfx": ["eclipse_bulb", "eclipse_thump"],
        "requires_mask": False,
        "props": {
            "small_line": {"type": "string", "default": "switch"},
            "big_line": {"type": "string", "default": "the light"},
            "art": {"type": "string", "enum": ["auto", *ECLIPSE_ART_CHOICES], "default": "gramo"},
            "code_label": {"type": "string", "default": "NO HANDS · 001"},
            "accent_hex": {"type": "string", "default": "#d30d0f"},
        },
    },
]

DISPATCH_MAP = {
    "lightbox": (
        "app.core.lightbox_styles",
        "dispatch_lightbox_frame",
        "dispatch_lightbox_overlay",
        "Lightbox Skill (MIT)",
    ),
    "vlog_edits": ("app.core.vlog_styles", "dispatch_vlog_frame", "dispatch_vlog_overlay", "Vlog Edits Skill (MIT)"),
    "eclipse": ("app.core.eclipse_styles", "dispatch_eclipse_frame", "dispatch_eclipse_overlay", "Eclipse Skill (MIT)"),
}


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
                "min_duration_sec": 0.4,
                "max_duration_sec": 12.0,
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

        mod_path, frame_fn, ov_fn, credit = DISPATCH_MAP[spec["suite"]]
        if spec["mode"] == "frame":
            renderer_code = (
                f'"""{spec["name"]} ({eid}) — Ported from {credit}."""\n\n'
                "from __future__ import annotations\n\n"
                "import numpy as np\n\n"
                f"from {mod_path} import {frame_fn}\n"
                "from app.core.render_primitives import EffectRenderContext\n\n\n"
                "def apply_frame(\n"
                "    frame_bgr: np.ndarray, progress: float, frame_idx: int, event, context: EffectRenderContext\n"
                ") -> np.ndarray:\n"
                f'    return {frame_fn}("{eid}", frame_bgr, progress, frame_idx, event, context)\n'
            )
        else:
            renderer_code = (
                f'"""{spec["name"]} ({eid}) — Ported from {credit}."""\n\n'
                "from __future__ import annotations\n\n"
                "from PIL import Image\n\n"
                f"from {mod_path} import {ov_fn}\n"
                "from app.core.render_primitives import EffectRenderContext\n\n\n"
                "def draw_overlay_rgba(\n"
                "    canvas: Image.Image, progress: float, frame_idx: int, event, context: EffectRenderContext\n"
                "):\n"
                f'    {ov_fn}("{eid}", canvas, progress, frame_idx, event, context)\n'
            )

        (folder / "renderer.py").write_text(renderer_code, encoding="utf-8")

    reg = EffectRegistry(reg_dir)
    generated = 0
    for spec in SKILLS:
        gif = ensure_plugin_preview_gif(spec["id"], registry=reg, force_refresh=True)
        if gif and gif.is_file():
            generated += 1
    print(f"Installed {len(SKILLS)} skills & generated {generated}/{len(SKILLS)} looping preview.gif files.")


if __name__ == "__main__":
    main()
