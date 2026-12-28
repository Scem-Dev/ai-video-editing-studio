"""Register all 19 MIT-licensed Ghost-Editor styles into `effects_registry/ge_*/` and build looping preview GIFs."""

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

MIT_CREDITS = (
    "Ported from kurbaitaev/ghost-editor (MIT License, https://github.com/kurbaitaev/ghost-editor).\n"
    "Styles caption-news, news-package, telestrator, halftone-dossier, swiss-grid, data-story, "
    "and hologram-hud originate from LemoLab's lemo-opuscar (MIT License, https://github.com/lemomo-ai/lemo-opuscar).\n"
)

SKILLS: list[dict] = [
    {
        "id": "ge_clean_os",
        "name": "Ghost: Clean OS",
        "category": "ui_graphic",
        "accent": "#ef4444",
        "icon": "smartphone",
        "summary": "Apple-clean lowercase glass notification card with red Figma selection box and cursor.",
        "guidelines": "Use for sleek tech, productivity, or reflective talking-head takeaways.",
        "tags": ["ghost_editor", "clean_os", "apple", "figma", "minimal", "ui_card"],
        "sfx": ["click_soft"],
        "props": {
            "headline": {"type": "string", "default": "one simple shift"},
            "subtitle": {"type": "string", "default": "clean os · notification"},
            "badge": {"type": "string", "default": "now"},
        },
    },
    {
        "id": "ge_seoul_list",
        "name": "Ghost: Seoul List",
        "category": "typography",
        "accent": "#dc2626",
        "icon": "list",
        "summary": "White editorial collage list card with numbered red tag, brief glitch pop, and blue highlight subline.",
        "guidelines": "Use for fast-paced numbered observations, travel lists, or ranked insights.",
        "tags": ["ghost_editor", "seoul_list", "collage", "editorial", "list"],
        "sfx": ["whoosh_soft"],
        "props": {
            "number": {"type": "string", "default": "01"},
            "keyword": {"type": "string", "default": "Detail"},
            "subline": {"type": "string", "default": "Every frame tells the list"},
        },
    },
    {
        "id": "ge_result_card",
        "name": "Ghost: RESULT Podcast",
        "category": "ui_graphic",
        "accent": "#f59e0b",
        "icon": "sparkles",
        "summary": "Warm navy dust podcast card with two-tier emphasis headline and mini polaroid corner.",
        "guidelines": "Use for podcast takeaways, founder stories, and warm authority quotes.",
        "tags": ["ghost_editor", "result", "podcast", "navy", "polaroid"],
        "sfx": ["pop_soft"],
        "props": {
            "kicker": {"type": "string", "default": "RESULT"},
            "headline": {"type": "string", "default": "Focus beats hustle"},
            "emphasis": {"type": "string", "default": "every single time"},
        },
    },
    {
        "id": "ge_face_result",
        "name": "Ghost: Face RESULT",
        "category": "ui_graphic",
        "accent": "#fbbf24",
        "icon": "sticky-note",
        "summary": "Face-safe RESULT layout: sticky paper prop beside/above face and navy quote band below chin.",
        "guidelines": "Use when keeping the speaker's face 100% unobstructed while surfacing a side note and quote.",
        "tags": ["ghost_editor", "face_result", "face_safe", "paper_prop", "quote"],
        "sfx": ["paper_flip"],
        "props": {
            "quote": {"type": "string", "default": "Keep the face clean"},
            "note": {"type": "string", "default": "paper prop note"},
        },
    },
    {
        "id": "ge_stan_style",
        "name": "Ghost: Stan Style",
        "category": "ui_graphic",
        "accent": "#6366f1",
        "icon": "monitor",
        "summary": "Tool tutorial floating macOS window card with chin-band STEP badge and CTA strip.",
        "guidelines": "Use for SaaS demos, software tips, and step-by-step tool tutorials.",
        "tags": ["ghost_editor", "stan_style", "tutorial", "macos", "step"],
        "sfx": ["click_soft"],
        "props": {
            "step_label": {"type": "string", "default": "STEP 01"},
            "title": {"type": "string", "default": "AI Workflow Setup"},
            "cta": {"type": "string", "default": "Try this next"},
        },
    },
    {
        "id": "ge_vector_explainer",
        "name": "Ghost: Vector Explainer",
        "category": "ui_graphic",
        "accent": "#15803d",
        "icon": "pen-tool",
        "summary": "Self-drawing vector illustration card on warm parchment with serif headline and growing branches.",
        "guidelines": "Use for conceptual explanations, metaphors, growth analogies, and storytelling beats.",
        "tags": ["ghost_editor", "vector_explainer", "illustration", "explainer", "story"],
        "sfx": ["whoosh_soft"],
        "props": {
            "headline": {"type": "string", "default": "Two Directions"},
            "subtitle": {"type": "string", "default": "Roots grow down before branches rise"},
        },
    },
    {
        "id": "ge_pov_montage",
        "name": "Ghost: POV Montage",
        "category": "stylistic",
        "accent": "#facc15",
        "icon": "camera",
        "summary": "First-person camera viewfinder brackets, REC speed-ramp badge, and yellow reaction banner.",
        "guidelines": "Use for action clips, behind-the-scenes POV moments, or freeze-frame reactions.",
        "tags": ["ghost_editor", "pov_montage", "viewfinder", "freeze", "action"],
        "sfx": ["camera_shutter"],
        "props": {
            "tag": {"type": "string", "default": "POV · FREEZE"},
            "speed_label": {"type": "string", "default": "1.0x -> FREEZE"},
            "caption": {"type": "string", "default": "Wait for this moment"},
        },
    },
    {
        "id": "ge_kinetic_doc",
        "name": "Ghost: Kinetic Doc",
        "category": "typography",
        "accent": "#d63a2f",
        "icon": "film",
        "summary": "High-contrast black-and-white archive documentary card with single crimson red accent bar.",
        "guidelines": "Use for serious documentary facts, historical dates, or dramatic investigative hooks.",
        "tags": ["ghost_editor", "kinetic_doc", "documentary", "archive", "red_accent"],
        "sfx": ["deep_boom"],
        "props": {
            "year_stamp": {"type": "string", "default": "2026"},
            "big_word": {"type": "string", "default": "ARCHIVE"},
            "subtitle": {"type": "string", "default": "documented in black & white"},
        },
    },
    {
        "id": "ge_whiteboard",
        "name": "Ghost: Whiteboard",
        "category": "ui_graphic",
        "accent": "#2563eb",
        "icon": "edit-3",
        "summary": "Split-top dry-erase marker board with progressive ink bullets, moving marker tip, and yellow-swept pill.",
        "guidelines": "Use for teaching frameworks, step breakdowns, and educational explanations.",
        "tags": ["ghost_editor", "whiteboard", "explainer", "teaching", "marker"],
        "sfx": ["marker_scribble"],
        "props": {
            "heading": {"type": "string", "default": "How It Works"},
            "items": {"type": "string", "default": "1. Hook|2. Proof|3. Payoff"},
            "seam_caption": {"type": "string", "default": "Drawn live on the board"},
        },
    },
    {
        "id": "ge_step_deck",
        "name": "Ghost: Step Deck",
        "category": "typography",
        "accent": "#eae4c0",
        "icon": "layers",
        "summary": "Numbered tips deck card with giant shrinking numeral on cream tab and deep navy body.",
        "guidelines": "Use for numbered tips, rules, lists, and structured educational reels.",
        "tags": ["ghost_editor", "step_deck", "tips", "numbered", "navy"],
        "sfx": ["pop_soft"],
        "props": {
            "step_number": {"type": "string", "default": "01"},
            "title": {"type": "string", "default": "Cut the dead air"},
            "subtitle": {"type": "string", "default": "Step Deck · Tip"},
        },
    },
    {
        "id": "ge_product_page",
        "name": "Ghost: Product Page",
        "category": "ui_graphic",
        "accent": "#181519",
        "icon": "box",
        "summary": "Crisp white SaaS/product review page card with iOS grey pill, hairline schematic, and spec line.",
        "guidelines": "Use for product reviews, car/gadget specs, tool showcases, and feature highlights.",
        "tags": ["ghost_editor", "product_page", "review", "specs", "minimal"],
        "sfx": ["click_soft"],
        "props": {
            "pill_word": {"type": "string", "default": "REVIEW"},
            "product_name": {"type": "string", "default": "Studio Pro"},
            "spec_line": {"type": "string", "default": "50% Lower Cost · Local Render"},
        },
    },
    {
        "id": "ge_tactile_paper",
        "name": "Ghost: Tactile Paper",
        "category": "stylistic",
        "accent": "#990028",
        "icon": "file-text",
        "summary": "Stepped 8fps stop-motion folded paper sheet on maroon ground with crimson marker sweep & black pill.",
        "guidelines": "Use for editorial commentary, printed proof reveals, and tactile magazine aesthetics.",
        "tags": ["ghost_editor", "tactile_paper", "stop_motion", "paper_fold", "editorial"],
        "sfx": ["paper_flip"],
        "props": {
            "headline": {"type": "string", "default": "PRINTED PROOF"},
            "pill_caption": {"type": "string", "default": "STOP MOTION"},
        },
    },
    {
        "id": "ge_caption_news",
        "name": "Ghost: Caption News",
        "category": "typography",
        "accent": "#ffc21a",
        "icon": "newspaper",
        "summary": "Bold ink-slab news caption with left-to-right honey highlight wipe, top-left channel bug, and source tag.",
        "guidelines": "Use for breaking updates, news commentary, and sound-off scroll-stopping hooks.",
        "tags": ["ghost_editor", "caption_news", "news", "honey", "source_tag"],
        "sfx": ["impact_hit"],
        "props": {
            "channel_bug": {"type": "string", "default": "BRIEFING"},
            "source_tag": {"type": "string", "default": "SOURCE: VERIFIED DATA"},
            "lead_text": {"type": "string", "default": "This changes"},
            "keyword": {"type": "string", "default": "EVERYTHING"},
        },
    },
    {
        "id": "ge_news_package",
        "name": "Ghost: News Package",
        "category": "ui_graphic",
        "accent": "#f2cf1d",
        "icon": "tv",
        "summary": "TV anchor broadcast lower-third strap with lemon category tab and live ticker bar.",
        "guidelines": "Use for structured news segments, event recaps, BNI/showroom announcements, and authority updates.",
        "tags": ["ghost_editor", "news_package", "broadcast", "lower_third", "tv"],
        "sfx": ["whoosh_soft"],
        "props": {
            "category": {"type": "string", "default": "BREAKING REPORT"},
            "headline": {"type": "string", "default": "Key Takeaway From Today"},
            "ticker": {"type": "string", "default": "LIVE SEGMENT · VERIFIED FACTS"},
        },
    },
    {
        "id": "ge_telestrator",
        "name": "Ghost: Telestrator",
        "category": "ui_graphic",
        "accent": "#ffd400",
        "icon": "crosshair",
        "summary": "Sports-replay freeze telestrator with glowing yellow spotlight ring, cyan arrow, and tactical callout.",
        "guidelines": "Use for visual breakdowns, pointing out product details, gestures, or replay analysis.",
        "tags": ["ghost_editor", "telestrator", "sports", "breakdown", "callout"],
        "sfx": ["marker_scribble"],
        "props": {
            "label": {"type": "string", "default": "KEY PLAY"},
            "detail": {"type": "string", "default": "Watch this movement"},
            "target_x_norm": {"type": "number", "minimum": 0.15, "maximum": 0.65, "default": 0.34},
            "target_y_norm": {"type": "number", "minimum": 0.45, "maximum": 0.85, "default": 0.66},
        },
    },
    {
        "id": "ge_halftone_dossier",
        "name": "Ghost: Halftone Dossier",
        "category": "stylistic",
        "accent": "#ff5a87",
        "icon": "folder",
        "summary": "Retro 4-ink print case file on cream paper with halftone dots, pink misregistration shadow, and red stamp.",
        "guidelines": "Use for case studies, myth-busting reveals, investigations, and dossier exhibits.",
        "tags": ["ghost_editor", "halftone_dossier", "retro", "dossier", "stamp"],
        "sfx": ["impact_hit"],
        "props": {
            "exhibit": {"type": "string", "default": "EXHIBIT 04"},
            "headline": {"type": "string", "default": "CASE FILE"},
            "stamp": {"type": "string", "default": "VERIFIED"},
        },
    },
    {
        "id": "ge_swiss_grid",
        "name": "Ghost: Swiss Grid",
        "category": "typography",
        "accent": "#e30613",
        "icon": "grid",
        "summary": "Strict 6-column International Typographic Style poster with hairline guides and single Swiss signal red block.",
        "guidelines": "Use for bold design statements, chapter cards, and ultra-clean minimalist authority edits.",
        "tags": ["ghost_editor", "swiss_grid", "poster", "typography", "minimal"],
        "sfx": ["click_soft"],
        "props": {
            "chapter": {"type": "string", "default": "01"},
            "signal_note": {"type": "string", "default": "ON GRID"},
            "headline": {"type": "string", "default": "Order creates clarity"},
        },
    },
    {
        "id": "ge_data_story",
        "name": "Ghost: Data Story",
        "category": "ui_graphic",
        "accent": "#a8283a",
        "icon": "bar-chart-2",
        "summary": "Cream dot-grid paper with animated red & blue pencil comparison bars and real source attribution.",
        "guidelines": "Use whenever the speaker states real sourced numbers, benchmarks, ROI, or cost comparisons.",
        "tags": ["ghost_editor", "data_story", "chart", "dataviz", "pencil"],
        "sfx": ["marker_scribble"],
        "props": {
            "title": {"type": "string", "default": "Real Cost Drop"},
            "labels": {"type": "string", "default": "Std|Flex|Cache"},
            "values": {"type": "string", "default": "100|50|5"},
            "source": {"type": "string", "default": "SOURCE: VERIFIED LEDGER"},
        },
    },
    {
        "id": "ge_hologram_hud",
        "name": "Ghost: Hologram HUD",
        "category": "ui_graphic",
        "accent": "#00e5ff",
        "icon": "cpu",
        "summary": "Dark cyan wireframe scan HUD with corner brackets, locking target reticle, and amber telemetry readout.",
        "guidelines": "Use for futuristic AI/tech analysis, vehicle/gadget specs, and precision scan moments.",
        "tags": ["ghost_editor", "hologram_hud", "hud", "sci_fi", "telemetry"],
        "sfx": ["tech_confirm"],
        "props": {
            "subject_mode": {"type": "string", "default": "SUBJECT // SCAN"},
            "label": {"type": "string", "default": "LOCKED TARGET"},
            "value": {"type": "string", "default": "98.4%"},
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
            "default_track": "motion_graphics",
            "ai_summary": spec["summary"],
            "ai_usage_guidelines": spec["guidelines"],
            "tags": spec["tags"],
            "visual_requirements": {
                "requires_face_track": True,
                "requires_subject_mask": False,
                "prefers_negative_space": False,
                "supports_3d": False,
            },
            "recommended_sfx": spec["sfx"],
            "constraints": {
                "min_duration_sec": 1.0,
                "max_duration_sec": 10.0,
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
        # Validate strictly via EffectManifest
        EffectManifest.model_validate(manifest_dict)
        (folder / "manifest.json").write_text(json.dumps(manifest_dict, indent=2) + "\n", encoding="utf-8")

        renderer_code = (
            f'"""{spec["name"]} ({eid}) — Ported from kurbaitaev/ghost-editor (MIT)."""\n\n'
            "from __future__ import annotations\n\n"
            "from PIL import Image\n\n"
            "from app.core.ghost_editor_styles import render_ghost_editor_style\n"
            "from app.core.render_primitives import EffectRenderContext\n\n\n"
            "def draw_overlay_rgba(canvas: Image.Image, progress: float, frame_idx: int, event, context: EffectRenderContext):\n"
            f'    render_ghost_editor_style("{eid}", canvas, progress, frame_idx, event, context)\n'
        )
        (folder / "renderer.py").write_text(renderer_code, encoding="utf-8")
        (folder / "CREDITS.txt").write_text(MIT_CREDITS, encoding="utf-8")

    # Reload registry and auto-generate looping preview.gif for all 19 skills
    reg = EffectRegistry(reg_dir)
    generated = 0
    for spec in SKILLS:
        gif = ensure_plugin_preview_gif(spec["id"], registry=reg, force_refresh=True)
        if gif and gif.is_file():
            generated += 1
    print(f"Installed {len(SKILLS)} Ghost-Editor skills & generated {generated}/19 looping preview.gif files.")


if __name__ == "__main__":
    main()
