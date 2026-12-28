#!/usr/bin/env python3
"""Populate the remaining 49 Phase 4 self-contained effect plugins in /effects_registry/ (total: 65)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
REGISTRY_DIR = ROOT / "effects_registry"


def _spec(
    effect_id: str,
    name: str,
    category: str,
    engine: str,
    default_track: str,
    ai_summary: str,
    ai_usage_guidelines: str,
    tags: list[str],
    sfx: list[str],
    params: dict[str, Any],
    *,
    required: list[str] | None = None,
    face_track: bool = False,
    subject_mask: bool = False,
    neg_space: bool = False,
    supports_3d: bool = False,
    min_dur: float = 0.6,
    max_dur: float = 10.0,
    excl: list[str] | None = None,
    accent: str = "#6366f1",
    icon: str = "sparkles",
    cv_fn: str | None = None,
) -> dict[str, Any]:
    return {
        "manifest": {
            "id": effect_id,
            "version": "1.0.0",
            "name": name,
            "category": category,
            "engine": engine,
            "default_track": default_track,
            "ai_summary": ai_summary,
            "ai_usage_guidelines": ai_usage_guidelines,
            "tags": tags,
            "visual_requirements": {
                "requires_face_track": face_track,
                "requires_subject_mask": subject_mask,
                "prefers_negative_space": neg_space,
                "supports_3d": supports_3d,
            },
            "recommended_sfx": sfx,
            "constraints": {
                "min_duration_sec": min_dur,
                "max_duration_sec": max_dur,
                "mutually_exclusive_categories": excl or [],
            },
            "parameters_schema": {
                "type": "object",
                "required": required or [],
                "properties": params,
            },
            "preview_metadata": {"accent_color": accent, "icon": icon},
        },
        "cv_fn": cv_fn,
    }


CATALOG_49: list[dict[str, Any]] = [
    # --- 25 REMAINING USER-NAMED EFFECTS ---
    _spec(
        "couch_wall", "Couch Wall", "3d_object", "remotion_3d", "3d_objects",
        "3D multi-screen gallery/video wall showcasing multiple related clips or thumbnails in perspective.",
        "Use when referencing a body of work, creator catalog, or multi-video montage behind or beside the speaker.",
        ["3d", "wall", "gallery", "montage", "screens"], ["whoosh_soft"],
        {"headline": {"type": "string", "default": "GALLERY WALL"}, "color": {"type": "string", "default": "#6366f1"}},
        supports_3d=True, accent="#6366f1", icon="grid",
    ),
    _spec(
        "ui_world", "UI World", "3d_object", "remotion_3d", "3d_objects",
        "Layered 3D floating software and app UI panels with depth parallax and smooth camera drift.",
        "Use when explaining software architectures, SaaS workflows, or digital ecosystems.",
        ["3d", "ui", "software", "panels", "parallax"], ["whoosh_soft"],
        {"title": {"type": "string", "default": "UI WORLD"}, "color": {"type": "string", "default": "#38bdf8"}},
        supports_3d=True, accent="#38bdf8", icon="layers",
    ),
    _spec(
        "frame_break", "Frame Break", "matting_depth", "ffmpeg_cv", "behind_subject",
        "Draws a stylized inset card frame behind the speaker while the matted speaker breaks out above the border.",
        "Use for dramatic emphasis or thumbnail-style visual depth when foreground subject separation is clean.",
        ["matting", "depth", "pop_out", "frame", "3d_illusion"], ["pop_ui"],
        {"accent_color": {"type": "string", "default": "#6366f1"}},
        subject_mask=True, excl=["b_roll"], accent="#6366f1", icon="frame", cv_fn="render_frame_break",
    ),
    _spec(
        "check_list", "Check List", "ui_graphic", "remotion_2d", "motion_graphics",
        "Animated checklist ticking off items sequentially in sync with enumerated spoken points.",
        "Trigger 100ms before the speaker enumerates steps ('first, second, third') in negative space.",
        ["checklist", "steps", "list", "explainer"], ["pop_ui"],
        {
            "title": {"type": "string", "default": "CHECKLIST"},
            "items": {"type": "array", "items": {"type": "string"}, "default": ["Upload raw clip", "Approve script", "Auto-render"]},
            "accent_color": {"type": "string", "default": "#10b981"},
        },
        neg_space=True, accent="#10b981", icon="check-square",
    ),
    _spec(
        "headline_wall", "Headline Wall", "3d_object", "remotion_3d", "3d_objects",
        "Cascading 3D wall of news headlines with a spotlighted focal headline card.",
        "Use when discussing breaking news, industry trends, or media consensus.",
        ["news", "headlines", "3d", "documentary", "press"], ["paper_rip"],
        {"headline": {"type": "string", "default": "BREAKING TREND"}, "color": {"type": "string", "default": "#f43f5e"}},
        supports_3d=True, accent="#f43f5e", icon="newspaper",
    ),
    _spec(
        "chart_grow", "Chart Grow", "ui_graphic", "remotion_2d", "motion_graphics",
        "Animated data chart growing bars dynamically as numbers or growth metrics are spoken.",
        "Anchor in negative space whenever citing revenue, speedups, percentages, or comparisons.",
        ["chart", "data", "growth", "metrics", "analytics"], ["riser_tension"],
        {
            "title": {"type": "string", "default": "GROWTH"},
            "values": {"type": "array", "items": {"type": "number"}, "default": [20, 45, 75, 100]},
            "accent_color": {"type": "string", "default": "#22c55e"},
        },
        neg_space=True, accent="#22c55e", icon="bar-chart-2",
    ),
    _spec(
        "pull_back_reveal", "Pull Back Reveal", "camera", "ffmpeg_cv", "video_fx",
        "Starts tightly zoomed on a focal detail and pulls back smoothly to reveal the full studio frame.",
        "Use at chapter openings or visual punchline reveals.",
        ["camera", "reveal", "zoom_out", "cinematic"], ["whoosh_soft"],
        {"start_zoom": {"type": "number", "minimum": 1.2, "maximum": 2.4, "default": 1.75}, "focal_x": {"type": "number", "default": 0.5}, "focal_y": {"type": "number", "default": 0.45}},
        face_track=True, excl=["b_roll"], accent="#0ea5e9", icon="minimize-2", cv_fn="render_pull_back_reveal",
    ),
    _spec(
        "paper_cut", "Paper Cut", "matting_depth", "ffmpeg_cv", "video_fx",
        "Torn paper cutout white outline around the matted speaker with tactile stop-motion shadow.",
        "Use for handmade, documentary, or playful collage-style commentary beats.",
        ["collage", "paper", "matting", "stop_motion", "tactile"], ["paper_rip"],
        {"border_px": {"type": "integer", "minimum": 6, "maximum": 32, "default": 14}},
        subject_mask=True, excl=["b_roll"], accent="#f8fafc", icon="scissors", cv_fn="render_paper_cut",
    ),
    _spec(
        "doodle_boil", "Doodle Boil", "stylistic", "remotion_2d", "motion_graphics",
        "Hand-drawn SVG doodle strokes with energetic frame-by-frame boiling-line animation.",
        "Use sparingly for playful emphasis, crowns, underlines, or hand-drawn charm.",
        ["doodle", "boil", "hand_drawn", "svg", "playful"], ["pop_ui"],
        {"label": {"type": "string", "default": ""}, "accent_color": {"type": "string", "default": "#facc15"}},
        neg_space=True, accent="#facc15", icon="pen-tool",
    ),
    _spec(
        "cover_post", "Cover Post", "ui_graphic", "remotion_2d", "motion_graphics",
        "Bold magazine or viral social cover post card sliding into frame with editorial hierarchy.",
        "Use when introducing a featured story, case study, or viral post.",
        ["cover", "magazine", "editorial", "social", "card"], ["whoosh_soft"],
        {"headline": {"type": "string", "default": "THE NEW ERA"}, "subtitle": {"type": "string", "default": "Feature Story"}, "accent_color": {"type": "string", "default": "#ec4899"}},
        neg_space=True, accent="#ec4899", icon="book-open",
    ),
    _spec(
        "glitter_spotlight", "Glitter Spotlight", "stylistic", "ffmpeg_cv", "video_fx",
        "Radial spotlight dimming surrounding frame with subtle shimmering glitter and bokeh sparkles.",
        "Use for glamorous reveals, prize moments, or dramatic spotlight emphasis.",
        ["spotlight", "glitter", "sparkle", "lighting", "focus"], ["cash_chime"],
        {"focal_x": {"type": "number", "default": 0.5}, "focal_y": {"type": "number", "default": 0.42}, "dim_strength": {"type": "number", "minimum": 0.2, "maximum": 0.85, "default": 0.6}},
        face_track=True, excl=["b_roll"], accent="#fde047", icon="sparkles", cv_fn="render_glitter_spotlight",
    ),
    _spec(
        "rabbit_hole", "Rabbit Hole", "3d_object", "remotion_3d", "3d_objects",
        "Recursive infinite 3D zoom tunnel pulling the viewer deeper into a mystery or complex topic.",
        "Use when saying 'deep dive', 'rabbit hole', or transitioning into an investigative segment.",
        ["3d", "tunnel", "infinite", "deep_dive", "mystery"], ["riser_tension"],
        {"title": {"type": "string", "default": "DEEP DIVE"}, "color": {"type": "string", "default": "#a855f7"}},
        supports_3d=True, accent="#a855f7", icon="disc",
    ),
    _spec(
        "claude_ui", "Claude UI", "ui_graphic", "remotion_2d", "motion_graphics",
        "Clean AI prompt box and streaming response card styled for AI & coding explainers.",
        "Use whenever demonstrating AI prompts, LLM outputs, or agent workflows.",
        ["ai", "chat", "prompt", "ui", "streaming"], ["pop_ui"],
        {"prompt": {"type": "string", "default": "Edit this video automatically"}, "response": {"type": "string", "default": "Building beat-synced storyboard & effects..."}, "accent_color": {"type": "string", "default": "#d97757"}},
        neg_space=True, accent="#d97757", icon="message-square",
    ),
    _spec(
        "shadow_puppet", "Shadow Puppet", "matting_depth", "ffmpeg_cv", "video_fx",
        "Dramatic theatrical cast-shadow silhouette offset behind the matted speaker over bold color.",
        "Use for storytelling intrigue, dramatic pivots, or stylized villain/hero framing.",
        ["shadow", "silhouette", "matting", "dramatic", "theatrical"], ["whoosh_soft"],
        {"backdrop_color": {"type": "string", "default": "#f59e0b"}},
        subject_mask=True, excl=["b_roll"], accent="#f59e0b", icon="moon", cv_fn="render_shadow_puppet",
    ),
    _spec(
        "the_bill", "The Bill", "ui_graphic", "remotion_2d", "motion_graphics",
        "Animated thermal receipt rolling out itemized costs line-by-line.",
        "Use when breaking down pricing, hidden costs, or total expenses.",
        ["receipt", "bill", "cost", "finance", "money"], ["cash_chime"],
        {"vendor": {"type": "string", "default": "TOTAL COST"}, "line_items": {"type": "array", "items": {"type": "string"}, "default": ["Editor ....... $400", "Graphics ..... $250", "TOTAL ........ $650"]}},
        neg_space=True, accent="#f8fafc", icon="receipt",
    ),
    _spec(
        "reject_stamp", "Reject Stamp", "typography", "remotion_2d", "motion_graphics",
        "High-impact tilted rubber stamp ('REJECTED' / 'MYTH' / 'APPROVED') slamming onto frame.",
        "Use on myth-busting moments, disqualifications, or verdicts. Pair with stamp_slam SFX.",
        ["stamp", "rejected", "myth", "verdict", "impact"], ["stamp_slam"],
        {"text": {"type": "string", "default": "REJECTED"}, "accent_color": {"type": "string", "default": "#ef4444"}},
        neg_space=True, min_dur=0.4, max_dur=4.0, accent="#ef4444", icon="stamp",
    ),
    _spec(
        "dot_reveal", "Dot Reveal", "transition", "remotion_2d", "transition",
        "Expanding geometric halftone dot-matrix pattern transition sweeping across the frame.",
        "Use as a clean pop-art style transition between sections (0.5s-1.2s).",
        ["halftone", "dots", "transition", "reveal", "graphic"], ["whoosh_fast"],
        {"accent_color": {"type": "string", "default": "#6366f1"}},
        min_dur=0.4, max_dur=2.5, accent="#6366f1", icon="circle-dot",
    ),
    _spec(
        "tier_list", "Tier List", "ui_graphic", "remotion_2d", "motion_graphics",
        "Animated S/A/B/C tier ranking board revealing ranked items progressively.",
        "Use when comparing or ranking tools, strategies, or products.",
        ["tier_list", "ranking", "comparison", "s_tier"], ["pop_ui"],
        {"items": {"type": "array", "items": {"type": "string"}, "default": ["AI Studio", "3D Effects", "Auto Sync", "Manual Cuts"]}},
        neg_space=True, accent="#ef4444", icon="list-ordered",
    ),
    _spec(
        "profile_wall", "Profile Wall", "ui_graphic", "remotion_2d", "motion_graphics",
        "Animated grid of creator, company, or team profile cards spotlighting the active subject.",
        "Use when listing founders, creators, or industry leaders.",
        ["profiles", "avatars", "team", "creators", "grid"], ["pop_ui"],
        {"title": {"type": "string", "default": "TOP CREATORS"}, "subtitle": {"type": "string", "default": "Featured Profiles"}, "accent_color": {"type": "string", "default": "#38bdf8"}},
        neg_space=True, accent="#38bdf8", icon="users",
    ),
    _spec(
        "red_collage", "Red Collage", "stylistic", "remotion_2d", "motion_graphics",
        "Documentary conspiracy pinboard collage connecting evidence cards with red string lines.",
        "Use when connecting hidden dots, investigative timelines, or cause-and-effect chains.",
        ["collage", "pinboard", "documentary", "investigation", "red_string"], ["paper_rip"],
        {"headline": {"type": "string", "default": "CONNECT THE DOTS"}, "subtitle": {"type": "string", "default": "Evidence Board"}, "accent_color": {"type": "string", "default": "#dc2626"}},
        neg_space=True, accent="#dc2626", icon="git-branch",
    ),
    _spec(
        "phone_fan", "Phone Fan", "3d_object", "remotion_3d", "3d_objects",
        "3D fanned-out arc of multiple smartphones rotating to showcase apps or social feeds.",
        "Use when comparing multiple apps, social platforms, or multi-screen mobile journeys.",
        ["3d", "phones", "fan", "mobile", "carousel"], ["whoosh_soft"],
        {"title": {"type": "string", "default": "MULTI-PLATFORM"}, "color": {"type": "string", "default": "#38bdf8"}},
        supports_3d=True, neg_space=True, accent="#38bdf8", icon="smartphone",
    ),
    _spec(
        "scribble", "Scribble", "stylistic", "remotion_2d", "motion_graphics",
        "Fast animated hand-drawn marker underline or scribble highlight pointing to key elements.",
        "Use to quickly draw attention to a spoken phrase or on-screen detail.",
        ["scribble", "underline", "marker", "hand_drawn", "arrow"], ["pop_ui"],
        {"label": {"type": "string", "default": ""}, "accent_color": {"type": "string", "default": "#f43f5e"}},
        neg_space=True, min_dur=0.4, max_dur=5.0, accent="#f43f5e", icon="edit-3",
    ),
    _spec(
        "moody", "Moody", "stylistic", "ffmpeg_cv", "video_fx",
        "Cinematic low-key moody color grade with teal/amber split tone, vignette, and 35mm film grain.",
        "Use during serious reflections, cautionary tales, or cinematic storytelling passages.",
        ["color_grade", "moody", "cinematic", "film_grain", "vignette"], [],
        {"intensity": {"type": "number", "minimum": 0.2, "maximum": 1.0, "default": 0.75}},
        excl=["b_roll"], accent="#64748b", icon="film", cv_fn="render_moody",
    ),
    _spec(
        "countdown", "Countdown", "typography", "remotion_2d", "motion_graphics",
        "High-energy rhythmic 3-2-1 numeric countdown ring synced to anticipation ticks.",
        "Use immediately before a big reveal, launch, or top-3 list item.",
        ["countdown", "timer", "anticipation", "reveal"], ["tick_countdown"],
        {"start_from": {"type": "integer", "minimum": 2, "maximum": 10, "default": 3}, "accent_color": {"type": "string", "default": "#f97316"}},
        min_dur=0.9, max_dur=10.0, accent="#f97316", icon="timer",
    ),
    _spec(
        "glass_type", "Glass Type", "typography", "remotion_2d", "motion_graphics",
        "Frosted translucent glassmorphism typography card with specular sheen.",
        "Use for sleek modern chapter headings, product names, and futuristic tech callouts.",
        ["glass", "typography", "modern", "sleek", "translucent"], ["whoosh_soft"],
        {"text": {"type": "string", "default": "GLASS TYPE"}, "subtitle": {"type": "string", "default": ""}, "accent_color": {"type": "string", "default": "#e2e8f0"}},
        neg_space=True, accent="#e2e8f0", icon="type",
    ),
    # --- 24 ADDITIONAL POPULAR CREATOR EFFECTS (TOTAL = 65) ---
    _spec(
        "typewriter_terminal", "Typewriter Terminal", "typography", "remotion_2d", "motion_graphics",
        "Monospace CLI/code terminal card typing commands character-by-character.",
        "Use when citing code snippets, terminal commands, or technical specs.",
        ["code", "terminal", "cli", "typewriter", "dev"], ["shutter_click"],
        {"headline": {"type": "string", "default": "$ ai-studio render --auto"}, "subtitle": {"type": "string", "default": "Compiling 65 modular plugins..."}, "accent_color": {"type": "string", "default": "#22c55e"}},
        neg_space=True, accent="#22c55e", icon="terminal",
    ),
    _spec(
        "highlighter_sweep", "Highlighter Sweep", "typography", "remotion_2d", "motion_graphics",
        "Animated bright marker sweep illuminating a key quote or line of evidence.",
        "Use when reading a verbatim quote from an article, study, or document.",
        ["highlight", "quote", "document", "marker", "evidence"], ["paper_rip"],
        {"headline": {"type": "string", "default": "10x Faster Workflow"}, "subtitle": {"type": "string", "default": "Key Finding"}, "accent_color": {"type": "string", "default": "#facc15"}},
        neg_space=True, accent="#facc15", icon="highlighter",
    ),
    _spec(
        "split_flap_counter", "Split Flap Counter", "typography", "remotion_2d", "motion_graphics",
        "Mechanical airport-style split-flap numeric or word counter flipping to a target stat.",
        "Use when unveiling large metrics, years, dollar totals, or subscriber counts.",
        ["counter", "numbers", "stats", "ticker", "metrics"], ["tick_countdown"],
        {"headline": {"type": "string", "default": "1,000,000+"}, "subtitle": {"type": "string", "default": "Frames Processed"}, "accent_color": {"type": "string", "default": "#f59e0b"}},
        neg_space=True, accent="#f59e0b", icon="hash",
    ),
    _spec(
        "quote_card_cinematic", "Cinematic Quote Card", "typography", "remotion_2d", "motion_graphics",
        "Editorial serif pull-quote card with attribution and subtle accent rule.",
        "Use when quoting an expert, book, or memorable thesis statement.",
        ["quote", "editorial", "attribution", "storytelling"], ["whoosh_soft"],
        {"quote": {"type": "string", "default": "Great editing feels invisible."}, "author": {"type": "string", "default": "— Studio Director"}, "accent_color": {"type": "string", "default": "#a855f7"}},
        neg_space=True, accent="#a855f7", icon="quote",
    ),
    _spec(
        "auto_reframe_track", "Auto Reframe Track", "camera", "ffmpeg_cv", "video_fx",
        "Dynamic subject-following camera pan/crop keeping the speaker smoothly framed.",
        "Use when the speaker moves horizontally across the frame or for dynamic vertical reframing.",
        ["tracking", "reframe", "pan", "camera", "subject"], [],
        {"zoom_level": {"type": "number", "minimum": 1.08, "maximum": 1.5, "default": 1.22}},
        face_track=True, excl=["b_roll"], accent="#06b6d4", icon="crop", cv_fn="render_auto_reframe_track",
    ),
    _spec(
        "camera_shake_impact", "Camera Shake Impact", "camera", "ffmpeg_cv", "video_fx",
        "Short damped procedural camera shake amplifying slams, stamps, or shocking words.",
        "Keep ultra-brief (0.3s-0.8s) synchronized to a heavy word or stamp slam.",
        ["shake", "impact", "punch", "camera", "hit"], ["stamp_slam"],
        {"amplitude_px": {"type": "number", "minimum": 4, "maximum": 40, "default": 18}},
        min_dur=0.3, max_dur=1.5, excl=["b_roll"], accent="#ef4444", icon="activity", cv_fn="render_camera_shake_impact",
    ),
    _spec(
        "split_screen_compare", "Split Screen Compare", "camera", "ffmpeg_cv", "video_fx",
        "Animated sliding before/after comparison divider sweeping across the frame.",
        "Use when contrasting raw vs edited, before vs after, or old vs new.",
        ["split_screen", "before_after", "comparison", "wipe"], ["whoosh_soft"],
        {"accent_color": {"type": "string", "default": "#ffffff"}},
        excl=["b_roll"], accent="#f8fafc", icon="columns", cv_fn="render_split_screen_compare",
    ),
    _spec(
        "picture_in_picture_cam", "Picture-in-Picture Cam", "camera", "ffmpeg_cv", "video_fx",
        "Rounded glowing floating speaker PiP bubble positioned neatly in a corner.",
        "Use when showing dense background visuals while maintaining human eye contact.",
        ["pip", "bubble", "camera", "overlay", "explainer"], ["pop_ui"],
        {"x_norm": {"type": "number", "default": 0.84}, "y_norm": {"type": "number", "default": 0.78}, "accent_color": {"type": "string", "default": "#6366f1"}},
        excl=["b_roll"], accent="#6366f1", icon="picture-in-picture", cv_fn="render_picture_in_picture_cam",
    ),
    _spec(
        "whip_pan_blur", "Whip Pan Blur", "transition", "ffmpeg_cv", "transition",
        "High-speed directional horizontal motion-blur whip-pan transition.",
        "Use between fast-paced cuts or topic changes (0.3s-0.7s) with whoosh_fast SFX.",
        ["transition", "whip_pan", "motion_blur", "fast"], ["whoosh_fast"],
        {"blur_px": {"type": "integer", "minimum": 15, "maximum": 85, "default": 45}},
        min_dur=0.3, max_dur=1.2, accent="#f97316", icon="wind", cv_fn="render_whip_pan_blur",
    ),
    _spec(
        "tweet_social_card", "Social Post Card", "ui_graphic", "remotion_2d", "motion_graphics",
        "Animated social media post or viral comment card popping into negative space.",
        "Use when quoting audience comments, tweets, or viral social reactions.",
        ["social", "tweet", "comment", "card", "viral"], ["pop_ui"],
        {"headline": {"type": "string", "default": "This editing pipeline is insane!"}, "handle": {"type": "string", "default": "@creator_studio"}, "accent_color": {"type": "string", "default": "#38bdf8"}},
        neg_space=True, accent="#38bdf8", icon="message-circle",
    ),
    _spec(
        "browser_window_scroll", "Browser Window Scroll", "ui_graphic", "remotion_2d", "motion_graphics",
        "Simulated browser viewport card scrolling to a highlighted article or app section.",
        "Use when referencing websites, documentation, or online articles.",
        ["browser", "web", "scroll", "ui", "demo"], ["whoosh_soft"],
        {"headline": {"type": "string", "default": "docs.studio.ai/pipeline"}, "subtitle": {"type": "string", "default": "Zero-Touch Plugin Discovery"}, "accent_color": {"type": "string", "default": "#6366f1"}},
        neg_space=True, accent="#6366f1", icon="globe",
    ),
    _spec(
        "timeline_roadmap", "Timeline Roadmap", "ui_graphic", "remotion_2d", "motion_graphics",
        "Horizontal animated milestone roadmap stepping through dates or project phases.",
        "Use when walking through history, product roadmaps, or multi-stage processes.",
        ["timeline", "roadmap", "history", "milestones", "stages"], ["pop_ui"],
        {"headline": {"type": "string", "default": "STAGE 1 → STAGE 5"}, "subtitle": {"type": "string", "default": "Ingest · Script · 3D · QA"}, "accent_color": {"type": "string", "default": "#10b981"}},
        neg_space=True, accent="#10b981", icon="git-commit",
    ),
    _spec(
        "progress_meter_gauge", "Progress Meter Gauge", "ui_graphic", "remotion_2d", "motion_graphics",
        "Animated KPI percentage gauge or linear completion meter filling dynamically.",
        "Use when stating percentages, accuracy scores, or completion progress.",
        ["progress", "gauge", "kpi", "percentage", "meter"], ["riser_tension"],
        {"headline": {"type": "string", "default": "94% ACCURACY"}, "subtitle": {"type": "string", "default": "Audio-Visual Sync Score"}, "accent_color": {"type": "string", "default": "#22c55e"}},
        neg_space=True, accent="#22c55e", icon="gauge",
    ),
    _spec(
        "notification_stack", "Notification Stack", "ui_graphic", "remotion_2d", "motion_graphics",
        "Cascading mobile/desktop push notification alerts popping in rapidly.",
        "Use to illustrate incoming sales, alerts, messages, or momentum.",
        ["notifications", "alerts", "mobile", "pops", "sales"], ["pop_ui"],
        {"headline": {"type": "string", "default": "Render Complete · Final v2"}, "subtitle": {"type": "string", "default": "QA Score: 9.4 / 10"}, "accent_color": {"type": "string", "default": "#38bdf8"}},
        neg_space=True, accent="#38bdf8", icon="bell",
    ),
    _spec(
        "3d_book_flip", "3D Book Flip", "3d_object", "remotion_3d", "3d_objects",
        "3D hardcover book or whitepaper opening and flipping pages in studio lighting.",
        "Use when referencing books, research papers, playbooks, or guides.",
        ["3d", "book", "guide", "research", "pages"], ["paper_rip"],
        {"title": {"type": "string", "default": "PLAYBOOK"}, "color": {"type": "string", "default": "#6366f1"}},
        supports_3d=True, neg_space=True, accent="#6366f1", icon="book",
    ),
    _spec(
        "3d_globe_pin", "3D Globe Pin", "3d_object", "remotion_3d", "3d_objects",
        "Rotating wireframe/shaded 3D Earth globe with glowing location pin.",
        "Use when mentioning global reach, international markets, or geography.",
        ["3d", "globe", "earth", "map", "global"], ["whoosh_soft"],
        {"title": {"type": "string", "default": "GLOBAL REACH"}, "color": {"type": "string", "default": "#38bdf8"}},
        supports_3d=True, neg_space=True, accent="#38bdf8", icon="globe",
    ),
    _spec(
        "3d_card_tilt", "3D Card Tilt", "3d_object", "remotion_3d", "3d_objects",
        "Holographic 3D floating card tilting smoothly with clearcoat specular sweep.",
        "Use for premium feature highlights, memberships, or product showcases.",
        ["3d", "card", "holographic", "tilt", "premium"], ["whoosh_soft"],
        {"title": {"type": "string", "default": "PRO FEATURE"}, "color": {"type": "string", "default": "#a855f7"}},
        supports_3d=True, neg_space=True, accent="#a855f7", icon="credit-card",
    ),
    _spec(
        "3d_perspective_grid", "3D Perspective Grid", "3d_object", "remotion_3d", "3d_objects",
        "Editorial/synthwave 3D perspective studio canvas with floating geometric elements.",
        "Use for futuristic tech transitions, AI concepts, or high-energy intros.",
        ["3d", "grid", "synthwave", "futuristic", "tech"], ["riser_tension"],
        {"title": {"type": "string", "default": "FUTURE PIPELINE"}, "color": {"type": "string", "default": "#ec4899"}},
        supports_3d=True, accent="#ec4899", icon="grid",
    ),
    _spec(
        "3d_magnifying_glass", "3D Magnifying Glass", "3d_object", "remotion_3d", "3d_objects",
        "Floating metallic 3D magnifying lens scanning over evidence or fine print.",
        "Use during deep analysis, audits, QA reviews, or exposing hidden details.",
        ["3d", "magnifying_glass", "inspect", "audit", "analysis"], ["whoosh_soft"],
        {"title": {"type": "string", "default": "CLOSER LOOK"}, "color": {"type": "string", "default": "#f59e0b"}},
        supports_3d=True, neg_space=True, accent="#f59e0b", icon="search",
    ),
    _spec(
        "crt_glitch_scan", "CRT Glitch Scan", "stylistic", "ffmpeg_cv", "video_fx",
        "Retro CRT horizontal scanlines paired with RGB chromatic aberration glitch shift.",
        "Use briefly (0.4s-1.2s) on tech errors, warnings, or edgy cyber transitions.",
        ["glitch", "crt", "rgb", "retro", "error"], ["glitch_zap"],
        {"rgb_shift_px": {"type": "integer", "minimum": 2, "maximum": 24, "default": 8}},
        min_dur=0.3, max_dur=2.5, excl=["b_roll"], accent="#22d3ee", icon="tv", cv_fn="render_crt_glitch_scan",
    ),
    _spec(
        "vhs_film_burn", "VHS Film Burn", "transition", "ffmpeg_cv", "transition",
        "Warm analog orange/amber film burn light leak sweeping across a cut.",
        "Use between storytelling chapters or nostalgic moments (0.4s-1.2s).",
        ["film_burn", "light_leak", "vhs", "analog", "transition"], ["whoosh_soft"],
        {"intensity": {"type": "number", "minimum": 0.2, "maximum": 1.0, "default": 0.75}},
        min_dur=0.4, max_dur=2.0, accent="#f97316", icon="flame", cv_fn="render_vhs_film_burn",
    ),
    _spec(
        "newspaper_zoom", "Newspaper Zoom", "stylistic", "remotion_2d", "motion_graphics",
        "Tilted documentary newspaper clipping zooming in with highlighted headline.",
        "Use when citing historical events, press articles, or investigative reporting.",
        ["newspaper", "press", "documentary", "zoom", "headline"], ["paper_rip"],
        {"headline": {"type": "string", "default": "AI REDEFINES VIDEO"}, "subtitle": {"type": "string", "default": "Daily Tech Chronicle"}, "accent_color": {"type": "string", "default": "#f59e0b"}},
        neg_space=True, accent="#f59e0b", icon="newspaper",
    ),
    _spec(
        "map_route_trace", "Map Route Trace", "ui_graphic", "remotion_2d", "motion_graphics",
        "Animated vector map card tracing a route between two locations with glowing pins.",
        "Use when describing travel, supply chains, expansion, or geographic journeys.",
        ["map", "route", "travel", "location", "pins"], ["whoosh_soft"],
        {"headline": {"type": "string", "default": "SF → NYC → TOKYO"}, "subtitle": {"type": "string", "default": "Global Route"}, "accent_color": {"type": "string", "default": "#10b981"}},
        neg_space=True, accent="#10b981", icon="map-pin",
    ),
    _spec(
        "polaroid_drop", "Polaroid Drop", "stylistic", "remotion_2d", "motion_graphics",
        "Physics-eased Polaroid frame dropping onto the canvas with tactile border and caption.",
        "Use for personal anecdotes, throwback photos, or behind-the-scenes stories.",
        ["polaroid", "photo", "memory", "story", "drop"], ["shutter_click"],
        {"headline": {"type": "string", "default": "BEHIND THE SCENES"}, "subtitle": {"type": "string", "default": "Studio Day 01"}, "accent_color": {"type": "string", "default": "#f8fafc"}},
        neg_space=True, accent="#f8fafc", icon="camera",
    ),
]


def main() -> int:
    assert len(CATALOG_49) == 49, f"Expected 49 plugins, got {len(CATALOG_49)}"
    for item in CATALOG_49:
        manifest = item["manifest"]
        eid = manifest["id"]
        engine = manifest["engine"]
        cv_fn = item["cv_fn"]

        folder = REGISTRY_DIR / eid
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

        if engine == "ffmpeg_cv" and cv_fn:
            # Determine signature (3-arg vs 4-arg with frame_idx)
            needs_frame_idx = cv_fn in {
                "render_glitter_spotlight",
                "render_moody",
                "render_camera_shake_impact",
                "render_crt_glitch_scan",
            }
            call_str = (
                f"{cv_fn}(frame_bgr, progress, frame_idx, event, context)"
                if needs_frame_idx
                else f"{cv_fn}(frame_bgr, progress, event, context)"
            )
            py_code = (
                f'"""{manifest["name"]} ({eid}) OpenCV/FFmpeg plugin renderer."""\n\n'
                "from __future__ import annotations\n\n"
                "import numpy as np\n\n"
                f"from app.core.cv_effects_lib import {cv_fn}\n"
                "from app.core.render_primitives import EffectRenderContext\n\n\n"
                "def apply_frame(frame_bgr: np.ndarray, progress: float, frame_idx: int, event, context: EffectRenderContext):\n"
                f"    return {call_str}\n"
            )
            (folder / "renderer.py").write_text(py_code, encoding="utf-8")
        else:
            py_code = (
                f'"""{manifest["name"]} ({eid}) headless Pillow overlay renderer."""\n\n'
                "from __future__ import annotations\n\n"
                "from PIL import Image\n\n"
                "from app.core.overlay_effects_lib import render_overlay_by_style\n"
                "from app.core.render_primitives import EffectRenderContext\n\n\n"
                "def draw_overlay_rgba(canvas: Image.Image, progress: float, frame_idx: int, event, context: EffectRenderContext):\n"
                f'    render_overlay_by_style("{eid}", canvas, progress, frame_idx, event, context)\n'
            )
            (folder / "renderer.py").write_text(py_code, encoding="utf-8")

            if engine == "remotion_3d":
                tsx_code = (
                    'import React from "react";\n'
                    'import { Catalog3DEffectView } from "@renderer/three/Catalog3DComponents";\n'
                    'import type { EffectComponentProps } from "@renderer/types";\n\n'
                    "export const EffectComponent: React.FC<EffectComponentProps> = (props) => (\n"
                    f'  <Catalog3DEffectView {{...props}} variant="{eid}" />\n'
                    ");\n\n"
                    "export default EffectComponent;\n"
                )
            else:
                tsx_code = (
                    'import React from "react";\n'
                    'import { Catalog2DEffectView } from "@renderer/primitives/Catalog2DComponents";\n'
                    'import type { EffectComponentProps } from "@renderer/types";\n\n'
                    "export const EffectComponent: React.FC<EffectComponentProps> = (props) => (\n"
                    f'  <Catalog2DEffectView {{...props}} variant="{eid}" />\n'
                    ");\n\n"
                    "export default EffectComponent;\n"
                )
            (folder / "Component.tsx").write_text(tsx_code, encoding="utf-8")

    total = len([d for d in REGISTRY_DIR.iterdir() if d.is_dir() and (d / "manifest.json").is_file()])
    print(f"Populated 49 Phase 4 plugins. Total effects in /effects_registry/: {total}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
