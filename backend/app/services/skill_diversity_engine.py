"""Genre-Aware Multi-Suite Skill Diversity, Cross-Video Rotation & Graphic Text Coherence Engine.

Solves the root cause behind repetitive videos:
1. Classifies every video into its true genre (`personal_family_vlog`, `business_tech_explainer`,
   `product_showroom_demo`, `hype_motivational`) so family/birthday vlogs NEVER get corporate flowcharts,
   fake agency contact cards, or fake AI office strangers.
2. Unlocks all 139+ non-matting Python-rendered skills across every suite (`vl_*`, `lb_*`, `am_*`,
   `ec_*`, `ge_*`, `ag_*`, `3d_*`, `typography`, `ui_graphic`, `stylistic`) instead of funneling
   everything into the same 2-4 `ae_*` full-screen templates.
3. Tracks `round_skill_counts` across a multi-video batch so Video #2 automatically rotates to fresh
   visual suites & cards rather than duplicating Video #1 with only a color change.
4. Enforces strict phrase coherence & blocks fake contact placeholders (`+91 98765 43210`, `demo@startup.com`,
   `hello@familystudio.com`, `THIS WAY vs WAY`, `01 LOOK HERE / 02 LOOK HERE`, `Too | BUT | Few`, etc.).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from app.schemas.composition import CompositionEvent
from app.services.effect_registry import EffectRegistry

# ---------------------------------------------------------------------------
# 1. Genre Classification
# ---------------------------------------------------------------------------

_FAMILY_VLOG_KEYWORDS = frozenset(
    {
        "birthday",
        "cake",
        "cutting",
        "grandma",
        "grandpa",
        "mom",
        "dad",
        "mother",
        "father",
        "daughter",
        "son",
        "baby",
        "child",
        "kids",
        "family",
        "balloons",
        "balloon",
        "butterfly",
        "decoration",
        "decorations",
        "decor",
        "bunting",
        "celebration",
        "celebrate",
        "party",
        "wedding",
        "anniversary",
        "festival",
        "gift",
        "gifts",
        "candles",
        "feed",
        "feeding",
        "happy birthday",
        "father-in-law",
        "mother-in-law",
        "hanvika",
        "costume",
        "midnight",
        "relatives",
        "home",
        "vlog",
        # Hindi & Hinglish family vlog cues
        "जन्मदिन",
        "बर्थडे",
        "परिवार",
        "बेटी",
        "बेटा",
        "बच्चा",
        "केक",
        "पार्टी",
        "शादी",
        "मम्मी",
        "पापा",
        "दादी",
        "दादा",
        "व्लॉग",
        "janmadin",
        "parivaar",
        "beti",
        "beta",
        "shaadi",
        "mummy",
        "papa",
        "dadi",
        "dada",
    }
)

_BUSINESS_TECH_KEYWORDS = frozenset(
    {
        "business",
        "marketing",
        "sales",
        "budget",
        "startup",
        "scale",
        "scaling",
        "software",
        "automation",
        "ai",
        "algorithm",
        "editing",
        "editor",
        "script",
        "prompt",
        "prompts",
        "pipeline",
        "a-roll",
        "b-roll",
        "after effects",
        "client",
        "clients",
        "agency",
        "revenue",
        "profit",
        "investment",
        "finance",
        "brand",
        "content",
        "india",
        "product",
        "knowledge",
        "strategy",
        "workflow",
        "masterclass",
        "saas",
        "app",
        # Hindi & Hinglish business / tech cues
        "बिजनेस",
        "बिज़नेस",
        "व्यापार",
        "मार्केटिंग",
        "कंपनी",
        "प्रोडक्ट",
        "पैसा",
        "पैसे",
        "मुनाफा",
        "निवेश",
        "एडिटिंग",
        "सॉफ्टवेयर",
        "vyapar",
        "dukan",
        "munafa",
        "nivesh",
    }
)

_PRODUCT_DEMO_KEYWORDS = frozenset(
    {
        "scooter",
        "car",
        "suv",
        "vehicle",
        "ev",
        "electric",
        "two-wheeler",
        "dashboard",
        "touchscreen",
        "infotainment",
        "adas",
        "battery",
        "range",
        "mileage",
        "engine",
        "motor",
        "unboxing",
        "review",
        "specs",
        "headlights",
        "charging",
        "test drive",
        # Hindi & Hinglish vehicle / product demo cues
        "गाड़ी",
        "कार",
        "स्कूटर",
        "शोरूम",
        "माइलेज",
        "बैटरी",
        "रिव्यू",
        "अनबॉक्सिंग",
        "gaadi",
        "showroom",
    }
)

_HYPE_MOTIVATIONAL_KEYWORDS = frozenset(
    {
        "gym",
        "workout",
        "fitness",
        "muscle",
        "training",
        "grind",
        "hustle",
        "discipline",
        "unstoppable",
        "transformation",
        "beast",
        "champion",
        "motivation",
        "push harder",
        # Hindi & Hinglish fitness / motivation cues
        "जिम",
        "वर्कआउट",
        "फिटनेस",
        "मोटिवेशन",
        "मेहनत",
        "सफलता",
        "mehnat",
        "safalta",
    }
)


@dataclass(frozen=True)
class VideoGenreProfile:
    genre: str
    allow_corporate_flowcharts: bool
    allow_ai_generated_people_broll: bool
    allow_social_cta: bool
    allow_agency_outro: bool
    prefer_split_50_50_on_opaque: bool
    banned_effect_ids: frozenset[str] = field(default_factory=frozenset)
    preferred_skills: tuple[str, ...] = ()
    style_directive: str = ""


_FAMILY_VLOG_SKILLS: tuple[str, ...] = (
    "vl_typed_opener",
    "vl_camcorder_rec",
    "vl_tile_cascade_pip",
    "vl_whip_blur_cut",
    "polaroid_drop",
    "tegaki_handwriting_note",
    "quote_card_cinematic",
    "glitter_spotlight",
    "glass_lower_third",
    "lb_glass_edge_card",
    "lb_cutout_video_word",
    "lb_circle_wipe_split",
    "highlighter_sweep",
    "rough_circle_highlight",
    "rough_marker_underline",
    "doodle_boil",
    "scribble",
    "kinetic_keyword_callout",
    "lower_third",
    "scene_mood_aura",
    "vhs_film_burn",
    "moody",
    "am_cursor_click_ripple",
    "am_antigravity_float_strike",
    "bento_pip_layout",
)

_BUSINESS_TECH_SKILLS: tuple[str, ...] = (
    "ge_swiss_grid",
    "ge_clean_os",
    "ge_caption_news",
    "ge_halftone_dossier",
    "ge_hologram_hud",
    "ge_news_package",
    "ge_result_card",
    "ge_seoul_list",
    "ge_step_deck",
    "ge_tactile_paper",
    "ge_vector_explainer",
    "ge_whiteboard",
    "lb_receipt_printer",
    "lb_selection_drag_box",
    "lb_glass_edge_card",
    "lb_cutout_video_word",
    "ec_poster_dark",
    "ec_poster_light",
    "ec_marquee_scroll",
    "ec_3d_polyhedron",
    "ec_slabs_reveal",
    "ec_wheel_fan",
    "ec_watch_hands",
    "am_glass_turntable_poster",
    "am_exploded_glass_stack",
    "am_violet_stage",
    "ag_hero_kinetic_text",
    "animated_architecture_diagram",
    "browser_window_scroll",
    "claude_ui",
    "typewriter_terminal",
    "tweet_social_card",
    "newspaper_zoom",
    "notification_stack",
    "node_flowchart_card",
    "3d_card_tilt",
    "3d_globe_pin",
    "3d_magnifying_glass",
    "3d_perspective_grid",
    "device_3d_mockup",
    "floating_ui_overlay",
    "split_flap_counter",
    "bar_chart_comparison",
    "donut_ring_stat",
    "kpi_stat_card",
    "progress_meter_gauge",
    "big_number_pop",
    "vs_split_pill",
    "kinetic_keyword_callout",
    "ae_kinetic_title_slate",
    "ae_editorial_quote_card",
    "ae_split_stat_board",
    "ae_step_timeline_card",
)

_PRODUCT_DEMO_SKILLS: tuple[str, ...] = (
    "ge_product_page",
    "ge_hologram_hud",
    "ge_telestrator",
    "ge_clean_os",
    "ge_swiss_grid",
    "ge_result_card",
    "ge_tactile_paper",
    "lb_glass_edge_card",
    "lb_selection_drag_box",
    "lb_cutout_video_word",
    "lb_circle_wipe_split",
    "ag_hero_kinetic_text",
    "ag_phone_pov_zoom",
    "am_glass_turntable_poster",
    "am_cursor_click_ripple",
    "3d_card_tilt",
    "3d_magnifying_glass",
    "device_3d_mockup",
    "glass_lower_third",
    "glass_widgets",
    "kinetic_keyword_callout",
    "highlighter_sweep",
    "rough_circle_highlight",
    "arrow_change_badge",
    "colorful_meter_bar",
    "donut_ring_stat",
    "big_number_pop",
    "vs_split_pill",
    "bento_pip_layout",
    "split_screen_compare",
    "ae_kinetic_title_slate",
)

_HYPE_SKILLS: tuple[str, ...] = (
    "gy_border_punch_focus",
    "gy_stepped_white_wipe",
    "ec_poster_dark",
    "ec_marquee_scroll",
    "ec_slabs_reveal",
    "ec_wheel_fan",
    "ec_3d_polyhedron",
    "ag_hero_kinetic_text",
    "headline_wall",
    "red_collage",
    "kinetic_keyword_callout",
    "split_flap_counter",
    "countdown",
    "big_number_pop",
    "vl_whip_blur_cut",
    "flash_cut_transition",
    "whip_pan_blur",
    "camera_shake_impact",
    "reject_stamp",
    "ae_kinetic_title_slate",
    "ae_split_stat_board",
)

_FAMILY_BANNED_SKILLS = frozenset(
    {
        "ae_signal_flow_diagram",
        "ag_branded_outro_card",
        "ae_split_stat_board",
        "ae_step_timeline_card",
        "ge_news_package",
        "ge_caption_news",
        "ge_data_story",
        "ge_halftone_dossier",
        "ge_product_page",
        "animated_architecture_diagram",
        "node_flowchart_card",
        "bar_chart_comparison",
        "kpi_stat_card",
        "donut_ring_stat",
        "claude_ui",
        "typewriter_terminal",
        "neon_repo_list_card",
        "product_launch_cta",
        "subscribe_bell",
        "follow_cta",
        "ge_cta_card",
        "vs_split_pill",
    }
)


def classify_video_genre(
    transcript_text: str,
    video_title: str = "",
    *,
    project_brief: dict[str, Any] | None = None,
) -> VideoGenreProfile:
    """Classify the Short's true genre from its title and spoken words."""
    title_low = (video_title or "").lower()
    body_low = (transcript_text or "").lower()
    combined = f"{title_low} {title_low} {body_low}"
    # Preserve Unicode Indic/Hindi tokens (Devanagari vowel signs & viramas) alongside English tokens!
    tokens = {
        tok.strip("_-'")
        for tok in re.sub(r"[.,!?;:\"'()\[\]{}…–—।॥/\\]+", " ", combined).split()
        if tok.strip("_-'")
    }

    def _score_kws(kw_set: frozenset[str]) -> float:
        score = 0.0
        for kw in kw_set:
            if " " in kw:
                if kw in title_low:
                    score += 3.5
                elif kw in body_low:
                    score += 2.0
            else:
                if kw in title_low:
                    score += 2.5
                if kw in tokens:
                    score += 1.0
        return score

    fam_score = _score_kws(_FAMILY_VLOG_KEYWORDS)
    biz_score = _score_kws(_BUSINESS_TECH_KEYWORDS)
    prod_score = _score_kws(_PRODUCT_DEMO_KEYWORDS)
    hype_score = _score_kws(_HYPE_MOTIVATIONAL_KEYWORDS)

    # Strong birthday/family signal in title or heavy family vocabulary -> personal_family_vlog
    title_has_family = any(
        k in title_low
        for k in (
            "birthday",
            "cake",
            "hanvika",
            "hanshika",
            "grandma",
            "father",
            "family",
            "wedding",
            "baby",
            "जन्मदिन",
            "बर्थडे",
            "परिवार",
            "शादी",
            "janmadin",
            "parivaar",
            "shaadi",
        )
    )
    if (title_has_family and fam_score >= biz_score * 0.6) or (fam_score >= 4.0 and fam_score >= biz_score * 1.15):
        return VideoGenreProfile(
            genre="personal_family_vlog",
            allow_corporate_flowcharts=False,
            allow_ai_generated_people_broll=False,
            allow_social_cta=False,
            allow_agency_outro=False,
            prefer_split_50_50_on_opaque=True,
            banned_effect_ids=_FAMILY_BANNED_SKILLS,
            preferred_skills=_FAMILY_VLOG_SKILLS,
            style_directive=(
                "PERSONAL / FAMILY VLOG GENRE DETECTED: Keep edits warm, cinematic, and documentary! "
                "NEVER cover emotional family moments, cake cutting, or children with opaque corporate cards, "
                "NEVER use 'HOW IT WORKS' / 'DIGITAL PROCESS FLOW' flowcharts, NEVER insert fake AI stock strangers, "
                "NEVER add 'FOLLOW FOR MORE' or fake agency contact outro cards. Use subtle vlog chapter openers "
                "(`vl_typed_opener`, `vl_camcorder_rec`), warm handwriting/Polaroid overlays (`polaroid_drop`, "
                "`tegaki_handwriting_note`, `glass_lower_third`, `quote_card_cinematic`), and keep the real people "
                "visible at all times (use `split_50_50: true` if showing any cutaway card)."
            ),
        )

    if hype_score >= 4.0 and hype_score >= max(biz_score, prod_score):
        return VideoGenreProfile(
            genre="hype_motivational",
            allow_corporate_flowcharts=False,
            allow_ai_generated_people_broll=True,
            allow_social_cta=True,
            allow_agency_outro=False,
            prefer_split_50_50_on_opaque=True,
            banned_effect_ids=frozenset({"ag_branded_outro_card"}),
            preferred_skills=_HYPE_SKILLS,
            style_directive=(
                "HYPE / MOTIVATIONAL GENRE DETECTED: High-contrast kinetic typography, rapid punch cuts, "
                "poster reveals (`ec_poster_dark`, `ec_marquee_scroll`, `gy_border_punch_focus`, `headline_wall`, "
                "`split_flap_counter`, `ag_hero_kinetic_text`), and dynamic 50/50 split-screens."
            ),
        )

    if prod_score >= 4.0 and prod_score > biz_score:
        return VideoGenreProfile(
            genre="product_showroom_demo",
            allow_corporate_flowcharts=True,
            allow_ai_generated_people_broll=True,
            allow_social_cta=True,
            allow_agency_outro=True,
            prefer_split_50_50_on_opaque=True,
            banned_effect_ids=frozenset(),
            preferred_skills=_PRODUCT_DEMO_SKILLS,
            style_directive=(
                "PRODUCT / SHOWROOM DEMO GENRE DETECTED: Protect live product/vehicle shots with non-blocking "
                "HUDs, spec callouts (`ge_product_page`, `ge_hologram_hud`, `ge_telestrator`, `3d_magnifying_glass`, "
                "`lb_glass_edge_card`, `glass_widgets`), and 50/50 split comparisons keeping the product visible."
            ),
        )

    return VideoGenreProfile(
        genre="business_tech_explainer",
        allow_corporate_flowcharts=True,
        allow_ai_generated_people_broll=True,
        allow_social_cta=True,
        allow_agency_outro=True,
        prefer_split_50_50_on_opaque=True,
        banned_effect_ids=frozenset(),
        preferred_skills=_BUSINESS_TECH_SKILLS,
        style_directive=(
            "BUSINESS / TECH EXPLAINER GENRE DETECTED: Draw across ALL editorial, 3D, Lightbox, Eclipse, "
            "Amethyst, and Ghost Editor suites (`ge_swiss_grid`, `ge_clean_os`, `ge_data_story`, `ge_whiteboard`, "
            "`lb_receipt_printer`, `lb_selection_drag_box`, `ec_poster_dark`, `ec_pie_timer`, "
            "`am_glass_turntable_poster`, `3d_card_tilt`, `browser_window_scroll`, `typewriter_terminal`, "
            "`tweet_social_card`, `split_flap_counter`). "
            "NEVER repeat the same white quote box or generic 'HOW IT WORKS' flowchart across beats! Prefer 50/50 "
            "split-screen animations so the speaker stays visible while graphics explain the concept."
        ),
    )


# ---------------------------------------------------------------------------
# 2. Multi-Suite Non-Matting Skill Deck Selection + Cross-Video Cooldown
# ---------------------------------------------------------------------------

def _skill_suite_prefix(effect_id: str) -> str:
    for pfx in ("ge_", "lb_", "ec_", "am_", "vl_", "gy_", "ag_", "ae_", "3d_"):
        if effect_id.startswith(pfx):
            return pfx
    return "core"


def select_diverse_non_matting_skill_deck(
    registry: EffectRegistry,
    genre_profile: VideoGenreProfile,
    *,
    round_skill_counts: dict[str, int] | None = None,
    max_deck_size: int = 18,
) -> list[str]:
    """Select a fresh, multi-suite deck of non-matting skills rotated away from recently used ones in this batch."""
    usage = round_skill_counts or {}
    valid_non_matting = {
        m.id
        for m in registry.list_effects()
        if not m.visual_requirements.requires_subject_mask
        and m.default_track not in ("captions", "b_roll", "behind_subject")
        and m.id not in genre_profile.banned_effect_ids
    }
    preferred_valid = [eid for eid in genre_profile.preferred_skills if eid in valid_non_matting]
    other_valid = sorted(valid_non_matting - set(preferred_valid))

    # Sort preferred skills by (lowest batch usage count, suite diversity round-robin)
    by_suite: dict[str, list[str]] = {}
    for eid in preferred_valid:
        by_suite.setdefault(_skill_suite_prefix(eid), []).append(eid)
    for suite_list in by_suite.values():
        suite_list.sort(key=lambda sid: (usage.get(sid, 0), sid))

    # Order suites so least-used suites come first across consecutive videos in a batch
    suite_keys = sorted(
        by_suite.keys(),
        key=lambda sk: (sum(usage.get(s, 0) for s in by_suite[sk]) / max(1, len(by_suite[sk])), sk),
    )

    deck: list[str] = []
    # Interleave across suites so EVERY video gets a genuine mix of visual languages!
    while len(deck) < max_deck_size:
        added_this_pass = False
        for sk in suite_keys:
            if by_suite[sk]:
                deck.append(by_suite[sk].pop(0))
                added_this_pass = True
                if len(deck) >= max_deck_size:
                    break
        if not added_this_pass:
            break

    if len(deck) < max_deck_size and other_valid:
        other_valid.sort(key=lambda sid: (usage.get(sid, 0), sid))
        for sid in other_valid:
            if sid not in deck:
                deck.append(sid)
                if len(deck) >= max_deck_size:
                    break
    return deck


def build_params_for_diverse_skill(
    effect_id: str,
    registry: EffectRegistry,
    *,
    headline: str,
    kicker: str,
    subtitle: str,
    items: list[str],
    stat_value: str | None = None,
    accent_hex: str = "#f59e0b",
    split_50_50: bool = False,
) -> dict[str, Any]:
    """Populate schema-valid, non-placeholder parameters for ANY of the 139+ non-matting skills."""
    params = registry.apply_parameter_defaults(effect_id, {})
    reg = registry.get(effect_id)
    props = (reg.manifest.parameters_schema.get("properties") or {}) if reg else {}

    hl = headline.strip()[:42] or kicker.strip()[:30]
    k_clean = kicker.strip()[:22]
    sub_clean = subtitle.strip()[:48]
    clean_items = [it.strip()[:28] for it in items if it and len(it.strip()) >= 3][:4]
    hl_words = [w for w in hl.split() if w]
    first_word = (hl_words[0] if hl_words else k_clean).upper()[:12]
    last_word = (hl_words[-1] if len(hl_words) >= 2 else first_word).upper()[:14]

    for key in (
        "headline",
        "title",
        "text",
        "root_label",
        "message",
        "big_line",
        "hero_word",
        "word",
        "query",
        "display_word",
        "stage_word",
        "receipt_title",
        "keyword",
        "highlight_label",
    ):
        if key in props:
            if key in ("hero_word", "word", "display_word", "stage_word", "keyword"):
                params[key] = last_word if len(last_word) >= 3 else first_word
            elif key == "big_line":
                params[key] = " ".join(hl_words[:3]).lower()[:22]
            else:
                params[key] = hl.upper() if key in ("headline", "title", "receipt_title") else hl

    for key in (
        "kicker",
        "small_line",
        "top_line",
        "badge",
        "tag",
        "category",
        "label",
        "chapter",
        "channel_bug",
        "setup_line",
        "lead_text",
        "pane_word",
    ):
        if key in props:
            if key in ("small_line", "setup_line", "lead_text"):
                lead_src = " ".join(hl_words[:-1]) if len(hl_words) >= 2 else k_clean
                # Never repeat big_line / hero_word verbatim in small_line!
                big_low = str(params.get("big_line", "")).lower()
                params[key] = lead_src.lower()[:28] if lead_src.lower() != big_low else ""
            elif key == "top_line":
                params[key] = (k_clean or (first_word if first_word != last_word else "")).upper()[:18]
            elif k_clean:
                params[key] = k_clean.upper()[:22]
            elif key != "pane_word":
                params[key] = first_word if first_word != last_word else ""

    hero_up = str(params.get("hero_word") or params.get("word") or "").strip().upper()
    for key in (
        "subtitle",
        "subline",
        "bottom_line",
        "caption",
        "note",
        "subtext",
        "description",
        "receipt_sub",
        "label_text",
        "source_tag",
        "margin_label",
        "sub_label",
    ):
        if key in props:
            cand_s = sub_clean if sub_clean and sub_clean.upper() != hl.upper() else ""
            # Prevent `PROPER / PROCEDURE / Procedure` duplicate word bug!
            if key == "bottom_line" and cand_s.upper() == hero_up:
                cand_s = ""
            if key == "margin_label":
                cand_s = ""
            params[key] = cand_s

    # Skill-specific multi-slot fields (prevents manifest boilerplate like "GLASS 3D", "IT WAS|ALL DONE|INSIDE")
    if "ribbon_lines" in props:
        r_lines = [w.upper()[:12] for w in hl_words[:3]] or [first_word]
        params["ribbon_lines"] = "|".join(r_lines)
    if "label_top" in props:
        params["label_top"] = (k_clean or first_word).upper()[:18]
    if "label_mid" in props:
        params["label_mid"] = (" ".join(hl_words[:2]) or first_word).upper()[:18]
    if "label_bottom" in props:
        params["label_bottom"] = (sub_clean or last_word).upper()[:18]
    if "strike_prefix" in props:
        params["strike_prefix"] = ""
    if "strike_word" in props:
        params["strike_word"] = ""

    if "stat_value" in props and stat_value:
        params["stat_value"] = stat_value
    if "number" in props and stat_value:
        params["number"] = stat_value
    if "value" in props and stat_value:
        params["value"] = stat_value
    if "items" in props and clean_items:
        # `lb_receipt_printer` expects pipe-delimited string, while list cards expect `list[str]`
        if (props.get("items") or {}).get("type") == "string":
            params["items"] = "|".join(f"{it[:18]}:OK" for it in clean_items[:3])
        else:
            params["items"] = clean_items
    if "steps" in props and clean_items:
        params["steps"] = clean_items
    if "nodes" in props and clean_items:
        params["nodes"] = clean_items
    if "accent_hex" in props:
        params["accent_hex"] = accent_hex
    if "accent_color" in props:
        params["accent_color"] = accent_hex

    if split_50_50:
        params["split_50_50"] = True

    return registry.sanitize_event_parameters(effect_id, params)


# ---------------------------------------------------------------------------
# 3. Phrase Coherence, Fake Contact Info & Nonsense Text Guard
# ---------------------------------------------------------------------------

_FAKE_CONTACT_PATTERNS = (
    re.compile(r"98765\s*43210", re.IGNORECASE),
    re.compile(r"12345\s*67890", re.IGNORECASE),
    re.compile(r"\bdemo@startup\.com\b", re.IGNORECASE),
    re.compile(r"\bhello@familystudio\.com\b", re.IGNORECASE),
    re.compile(r"\bfamilystudio\.com\b", re.IGNORECASE),
    re.compile(r"\byourbrand\.com\b", re.IGNORECASE),
    re.compile(r"\bexample\.com\b", re.IGNORECASE),
    re.compile(r"\bstartup\.com\b", re.IGNORECASE),
    re.compile(r"@yourbrand\b", re.IGNORECASE),
    re.compile(r"@creator\b", re.IGNORECASE),
)

_NONSENSE_EXACT_PHRASES = frozenset(
    {
        "IN SUCH SITUATION",
        "IN THIS WAY",
        "SO TODAY",
        "LETS SEE TODAY",
        "LET'S SEE TODAY",
        "WHAT KEEP",
        "THIS WALL",
        "TOO BUT FEW",
        "NOW IF TAKE 4",
        "WISH HIM LIKE",
        "LOOK HERE",
        "HOW IT WORKS",
        "DIGITAL PROCESS FLOW",
        "CORE IDEA",
        "SMART PROCESS",
        "KEY EXECUTION",
        "REAL RESULT",
        "LETS",
        "LET'S",
        "SO YEAH",
        "AH RIGHT",
    }
)

_WEAK_CONNECTOR_WORDS = frozenset(
    {
        "this",
        "that",
        "way",
        "here",
        "there",
        "then",
        "too",
        "but",
        "few",
        "so",
        "and",
        "or",
        "if",
        "now",
        "in",
        "on",
        "of",
        "to",
        "for",
        "with",
        "like",
        "such",
        "what",
        "how",
        "who",
        "lets",
        "let's",
        "see",
        "it",
        "is",
        "are",
        "the",
        "a",
        "an",
        "him",
        "her",
        "them",
        "maybe",
        "hello",
        "fine",
        "okay",
        "ok",
        "yeah",
        "alright",
        "you",
        "your",
    }
)

_DANGLING_END_WORDS = frozenset(
    {
        "like",
        "for",
        "with",
        "to",
        "of",
        "in",
        "on",
        "at",
        "by",
        "and",
        "or",
        "but",
        "so",
        "if",
        "the",
        "a",
        "an",
        "your",
        "my",
        "our",
        "their",
        "his",
        "her",
        "from",
        "into",
        "about",
        "whether",
        "because",
    }
)


def has_fake_placeholder_contact(params: dict[str, Any]) -> bool:
    """Return True if any parameter contains fake/dummy phone numbers, emails, or URLs."""
    blob = " ".join(str(v) for v in (params or {}).values() if isinstance(v, str))
    return any(pat.search(blob) for pat in _FAKE_CONTACT_PATTERNS)


def is_coherent_graphic_phrase(text: str) -> bool:
    """Reject broken-English fragments, orphan generic words, dangling endings, and boilerplate from graphics."""
    raw = re.sub(r"\s+", " ", str(text or "")).strip(" :-–—|,.;")
    if len(raw) < 3:
        return False
    up = raw.upper()
    if up in _NONSENSE_EXACT_PHRASES or up in (
        "IT",
        "DIDNT",
        "DIDN'T",
        "HAVING",
        "EVEN",
        "OKAY",
        "OK",
        "FOCUS",
        "FOCUS FOCUS",
        "BRAND",
        "PREMIUM",
        "STUDIO",
        "WERE SAME",
        "ARE SAME",
        "THIS IS",
        "THAT IS",
        "LIKE THIS",
        "HIGHLIGHT LIKE THIS",
        "HIGHLIGHT LIKE",
        "MODEL",
        "MODELS",
        "VIEW",
        "GOOD",
        "SAME",
        "SITTING",
        "THING",
        "THINGS",
        "STUFF",
    ):
        return False
    words = [re.sub(r"[^a-zA-Z0-9₹$%+'-]", "", w) for w in raw.split()]
    words = [w for w in words if w]
    if not words:
        return False
    # Reject single weak/filler/orphan generic words ("DIDNT", "MODEL", "GOOD", "VIEW", "SITTING")
    if len(words) == 1 and words[0].lower() in (
        _WEAK_CONNECTOR_WORDS
        | {
            "didnt",
            "didn't",
            "dont",
            "don't",
            "having",
            "even",
            "okay",
            "like",
            "that",
            "this",
            "model",
            "models",
            "view",
            "good",
            "same",
            "sitting",
            "thing",
            "stuff",
            "highlight",
        }
    ):
        return False
    # Reject trailing dangling prepositions/connectors ("Standing in the", "The situation of", "Wish him like")
    if len(words) >= 2 and words[-1].lower() in _DANGLING_END_WORDS:
        return False
    # Must contain at least 1 meaningful content word (not 100% filler/connectors like "Too BUT Few" / "THIS WAY")
    if any(tok in up for tok in _BOILERPLATE_LEAK_SUBSTRINGS):
        return False
    content_words = [
        w
        for w in words
        if w.lower()
        not in (
            _WEAK_CONNECTOR_WORDS
            | {
                "highlight",
                "like",
                "this",
                "that",
                "same",
                "were",
                "was",
                "model",
                "models",
                "good",
                "view",
                "sitting",
                "thing",
                "stuff",
            }
        )
        and (len(w) >= 3 or w.isdigit())
    ]
    if not content_words:
        return False
    # Reject broken 2-word verb/pronoun fragments where first word is a weak auxiliary ("WERE SAME", "BEING GOOD")
    if len(words) == 2 and words[0].lower() in {"were", "was", "are", "is", "been", "being", "like", "highlight"}:
        if words[1].lower() in {"same", "good", "this", "that", "here", "there", "model", "view"}:
            return False
    return True


def is_valid_comparison_pair(left_label: str, right_label: str) -> bool:
    """Reject degenerate comparison badges like 'THIS WAY vs WAY' or identical labels."""
    l_clean = re.sub(r"[^a-z0-9 ]", "", (left_label or "").lower()).strip()
    r_clean = re.sub(r"[^a-z0-9 ]", "", (right_label or "").lower()).strip()
    if not l_clean or not r_clean or l_clean == r_clean:
        return False
    if l_clean in r_clean or r_clean in l_clean:
        # Reject "this way" vs "way"
        l_toks = set(l_clean.split()) - _WEAK_CONNECTOR_WORDS
        r_toks = set(r_clean.split()) - _WEAK_CONNECTOR_WORDS
        if not l_toks or not r_toks:
            return False
    return is_coherent_graphic_phrase(left_label) and is_coherent_graphic_phrase(right_label)


def is_valid_step_items(items: list[Any]) -> bool:
    """Reject duplicate/filler timeline steps like ['LOOK HERE', 'LOOK HERE'] or ['SO TODAY', 'IN THIS WAY']."""
    if not isinstance(items, list):
        return False
    cleaned = [str(x).strip() for x in items if str(x).strip()]
    if len(cleaned) < 2:
        return False
    norm_unique = {re.sub(r"[^a-z0-9]+", " ", x.lower()).strip() for x in cleaned}
    if len(norm_unique) < 2:
        return False
    coherent_count = sum(1 for x in cleaned if is_coherent_graphic_phrase(x))
    return coherent_count >= 2


_BOILERPLATE_LEAK_SUBSTRINGS = (
    "ONE SIMPLE SHIFT",
    "WHEN AN IDEA TAKES",
    "INSTEAD OF TWO HOURS",
    "NOT A MINUTE BEFORE",
    "VERIFIED LEDGER",
    "SOURCE: VERIFIED DATA",
    "THIS CHANGES EVERYTHING",
    "GLASS 3D",
    "GRID + LIGHT",
    "ACTIVE BATCH",
    "FIG. 2026",
    "IT WAS|ALL DONE|INSIDE",
    "+10X FASTER",
    "CORE IDEA",
    "SMART PROCESS",
    "KEY EXECUTION",
    "REAL RESULT",
    "AI STUDIO AUTO-STITCHED",
    "AI ASSISTANT",
    "ANALYZE PACING & ADD EFFECTS",
    "GENERATING STORYBOARD BEATS",
    "EDIT RAW EMBASSY FOOTAGE",
    "ECLIPSE · POSTER",
    "IDEA NO. 041",
    "FOCUS CREATES RESULTS",
    "HIGHLIGHT LIKE THIS",
    "PURCHASE COMPLETE",
    "CLIENT ONBOARDED",
    "DEAL CLOSED",
    "INTELLIGENT RANGE OS",
)


def enforce_readable_skill_durations(
    events: list[CompositionEvent],
    *,
    total_duration_sec: float,
    stitched_transcript: Any | None = None,
) -> list[CompositionEvent]:
    """Ensure every text-bearing skill stays on screen long enough to read & covers its spoken sentence.

    - Short 1-2 word badges stay snappy (~2.2s).
    - Multi-word cards/checklists/stopwatches/flowcharts get `1.5 + word_count * 0.36` sec (up to 5.6s)
      and extend smoothly to cover the spoken sentence (`translated_segments[i].end_sec`) without
      colliding with the next graphic event.
    Applies identically to BOTH Autopilot and Step-by-Step (Tabs 1-4).
    """
    if not events or total_duration_sec <= 1.0:
        return events

    # Collect spoken sentence/clause windows from stitched transcript
    sent_spans: list[tuple[float, float]] = []
    if stitched_transcript is not None and getattr(stitched_transcript, "clips", None):
        for cl in stitched_transcript.clips:
            for seg in (cl.translated_segments or []):
                s0 = float(getattr(seg, "start_sec", 0.0))
                s1 = float(getattr(seg, "end_sec", 0.0))
                if s1 > s0 + 0.3:
                    sent_spans.append((s0, s1))

    visual_tracks = {"motion_graphics", "3d_objects", "behind_subject"}
    ordered = sorted(events, key=lambda e: (e.start_sec, e.event_id))
    vis_indices = [i for i, e in enumerate(ordered) if e.track in visual_tracks]

    out = list(ordered)
    for pos_v, idx in enumerate(vis_indices):
        ev = out[idx]
        p = ev.parameters or {}
        # Count visible words across all displayed text parameters
        txt_chunks: list[str] = []
        for tk in (
            "headline",
            "title",
            "text",
            "kicker",
            "subtitle",
            "subline",
            "small_line",
            "big_line",
            "setup_line",
            "highlight_label",
            "top_line",
            "hero_word",
            "bottom_line",
            "label",
            "caption",
            "quote",
            "prompt",
            "response",
        ):
            v = p.get(tk)
            if isinstance(v, str) and v.strip():
                txt_chunks.append(v.strip())
        for lk in ("items", "steps", "nodes", "bullets"):
            lv = p.get(lk)
            if isinstance(lv, list):
                for it in lv[:5]:
                    if isinstance(it, str):
                        txt_chunks.append(it)
                    elif isinstance(it, dict):
                        txt_chunks.append(str(it.get("label") or it.get("title") or it.get("text") or ""))
        word_count = len([w for w in " ".join(txt_chunks).split() if len(w) >= 2])
        if word_count == 0:
            continue

        cur_dur = max(0.2, ev.end_sec - ev.start_sec)
        # Comfortable human reading speed (~2.8 words/sec + 1.5s visual entry/exit allowance)
        min_read_sec = max(2.1, min(5.4, 1.48 + word_count * 0.36))
        target_end = max(ev.end_sec, ev.start_sec + min_read_sec)

        # If this card illustrates a multi-word sentence (>=4 words), stretch gently to cover that sentence end!
        if word_count >= 4 and sent_spans:
            ev_mid = ev.start_sec + min(0.8, cur_dur * 0.4)
            for s0, s1 in sent_spans:
                if s0 - 0.35 <= ev_mid <= s1 + 0.15:
                    if s1 > target_end and (s1 - ev.start_sec) <= 5.8:
                        target_end = max(target_end, s1 + 0.12)
                    break

        # Never collide with the next visual graphic beat or exceed video end
        max_allowed_end = max(ev.end_sec, total_duration_sec - 0.15)
        if pos_v + 1 < len(vis_indices):
            next_ev = out[vis_indices[pos_v + 1]]
            gap_cap = next_ev.start_sec - 0.22
            if gap_cap > ev.start_sec + 1.2:
                max_allowed_end = min(max_allowed_end, gap_cap)

        final_end = round(min(target_end, max_allowed_end, ev.start_sec + 5.8), 3)
        if final_end > ev.end_sec + 0.08:
            out[idx] = ev.model_copy(update={"end_sec": final_end})

    return out


def _has_leaked_boilerplate(params: dict[str, Any]) -> bool:
    """Detect manifest default boilerplate that slipped into an event untouched (single or multi-field)."""
    vals = [str(v).strip().upper() for v in (params or {}).values() if isinstance(v, (str, list)) and str(v).strip()]
    if not vals:
        return False
    blob_pipe = " | ".join(vals)
    blob_space = " ".join(vals)
    return any((tok in blob_pipe) or (tok in blob_space) for tok in _BOILERPLATE_LEAK_SUBSTRINGS)


def is_event_opaque_fullscreen(ev: CompositionEvent) -> bool:
    """Identify full-screen opaque cards that would completely hide the live A-roll unless split 50/50."""
    eid = ev.effect_id
    if eid in (
        "ae_kinetic_title_slate",
        "ae_editorial_quote_card",
        "ae_step_timeline_card",
        "ae_split_stat_board",
        "ge_swiss_grid",
        "ge_clean_os",
        "ge_caption_news",
        "ge_data_story",
        "ge_halftone_dossier",
        "ge_kinetic_doc",
        "ge_news_package",
        "ge_result_card",
        "ge_step_deck",
        "ge_tactile_paper",
        "ge_vector_explainer",
        "ge_whiteboard",
        "ec_poster_dark",
        "ec_poster_light",
        "ec_pie_timer",
        "ec_3d_polyhedron",
        "ec_marquee_scroll",
        "ec_slabs_reveal",
        "ec_wheel_fan",
        "ec_watch_hands",
        "ec_lamp_reveal",
        "ec_tv_eye_screen",
        "am_glass_turntable_poster",
        "am_violet_stage",
        "am_exploded_glass_stack",
        "am_hero_silhouette_row",
        "am_walking_crowd_path",
        "ag_radial_wheel_explainer",
        "lb_chrome_stopwatch",
        "lb_receipt_printer",
    ):
        return True
    if eid == "ae_signal_flow_diagram":
        return str((ev.parameters or {}).get("layout", "hud_overlay")).strip().lower() == "fullscreen"
    return False


def filter_and_upgrade_events_for_genre_and_coherence(
    events: list[CompositionEvent],
    genre_profile: VideoGenreProfile,
    *,
    spoken_window_fn: Any = None,
    has_real_brand_contact: bool = False,
    protected_demo_windows: list[tuple[float, float]] | None = None,
) -> list[CompositionEvent]:
    """Enforce genre bans, boilerplate/fake-stat blocking, demo protection, coherence & auto 50/50 split flags."""
    demo_wins = list(protected_demo_windows or [])

    def _overlaps_live_demo(ev_s: float, ev_e: float) -> bool:
        for da, db in demo_wins:
            if min(ev_e, db) - max(ev_s, da) >= 0.35:
                return True
        return False

    cleaned: list[CompositionEvent] = []
    for ev in events:
        if ev.track in ("captions", "audio_fx"):
            cleaned.append(ev)
            continue

        params = dict(ev.parameters or {})

        # 0. Protect live laptop/phone/product show-and-tell demos from opaque cards, 50/50 splits & B-roll!
        if demo_wins and _overlaps_live_demo(ev.start_sec, ev.end_sec):
            if ev.track == "b_roll" or is_event_opaque_fullscreen(ev) or bool(params.get("split_50_50")):
                continue

        # 1. Hard ban on placeholder/fake contact info & leaked manifest boilerplate on ANY video
        if ev.effect_id == "ag_branded_outro_card":
            if (
                (not genre_profile.allow_agency_outro)
                or (not has_real_brand_contact)
                or has_fake_placeholder_contact(params)
            ):
                continue
        elif has_fake_placeholder_contact(params) or _has_leaked_boilerplate(params):
            continue

        # 2. Hard genre bans + glitchy talking-head distortions (`vl_split_grid`, `ag_phone_pov_zoom`)
        if ev.effect_id in genre_profile.banned_effect_ids or ev.effect_id in ("vl_split_grid", "ag_phone_pov_zoom"):
            continue

        # 3. Ban generic hardcoded fallback flowcharts ("HOW IT WORKS | CORE IDEA", "DIGITAL PROCESS FLOW",
        # empty nodes, or default VinFast "CAR SYSTEM" flow when video is not about cars!)
        if ev.effect_id == "ae_signal_flow_diagram":
            hl_u = str(params.get("headline") or "").strip().upper()
            nodes_u = {str(n).strip().upper() for n in (params.get("nodes") or []) if str(n).strip()}
            if (
                len(nodes_u) < 2
                or hl_u in ("", "HOW IT WORKS", "DIGITAL PROCESS FLOW")
                or {"CORE IDEA", "SMART PROCESS"}.issubset(nodes_u)
                or {"USER INPUT", "SMART PORTAL"}.issubset(nodes_u)
                or (
                    {"VOICE MIC", "CAR SYSTEM"}.issubset(nodes_u)
                    and genre_profile.genre != "product_showroom_demo"
                )
            ):
                continue

        # 4. Reject degenerate comparison badges ("THIS WAY vs WAY")
        if ev.effect_id in ("vs_split_pill", "split_screen_compare"):
            l_val = str(params.get("left_label") or params.get("left_text") or "")
            r_val = str(params.get("right_label") or params.get("right_text") or "")
            if (l_val or r_val) and not is_valid_comparison_pair(l_val, r_val):
                continue

        # 5. Reject nonsense / duplicate timeline lists ("01 LOOK HERE / 02 LOOK HERE")
        if ev.effect_id in ("ae_step_timeline_card", "ge_step_deck", "check_list", "glass_checklist_card", "tier_list"):
            raw_list = params.get("items") or params.get("steps")
            if raw_list is not None and not is_valid_step_items(raw_list):
                continue

        # 6. Reject fake/unspoken percentage & stat cards (100%, 85%, 90%, 75%) if no number was spoken!
        if ev.effect_id in (
            "ae_split_stat_board",
            "big_number_pop",
            "donut_ring_stat",
            "kpi_stat_card",
            "colorful_meter_bar",
            "glass_widgets",
            "progress_meter_gauge",
            "ge_data_story",
        ):
            stat_s = str(
                params.get("stat_value")
                or params.get("number")
                or params.get("value")
                or params.get("percentage")
                or params.get("percent")
                or ""
            ).strip()
            if callable(spoken_window_fn):
                win_txt = str(spoken_window_fn(ev.start_sec, ev.end_sec) or "")
                has_spoken_num = bool(re.search(r"\d", win_txt))
                _always_pct_ids = (
                    "colorful_meter_bar",
                    "donut_ring_stat",
                    "glass_widgets",
                    "progress_meter_gauge",
                )
                if not has_spoken_num and (
                    stat_s in ("100%", "100", "95%", "95", "90%", "90", "85%", "85", "75%", "75", "0%", "99%")
                    or ev.effect_id in _always_pct_ids
                ):
                    continue

        # 7. Reject incoherent / fragment-only / single-pronoun text graphics ("IT", "MAYBE", "Too | BUT | Few")
        if ev.track in ("motion_graphics", "3d_objects"):
            primary_txt = " ".join(
                str(params.get(k) or "").strip()
                for k in (
                    "headline",
                    "title",
                    "text",
                    "top_line",
                    "hero_word",
                    "bottom_line",
                    "display_word",
                    "stage_word",
                    "label",
                    "big_line",
                )
                if str(params.get(k) or "").strip()
            ).strip()
            if primary_txt and not is_coherent_graphic_phrase(primary_txt):
                continue
            # Clean redundant subtitle/subline when it merely echoes a word already inside headline
            hl_val = str(params.get("headline") or params.get("title") or "").strip()
            if hl_val:
                for sub_k in ("subtitle", "subline", "bottom_line"):
                    sv = str(params.get(sub_k) or "").strip()
                    if sv and (sv.lower() == hl_val.lower() or (len(sv.split()) == 1 and sv.lower() in hl_val.lower().split())):
                        params[sub_k] = ""
            # Also drop opaque full-screen cards during frame-1 opening (0.0s - 1.4s) so speaker is NEVER hidden!
            if is_event_opaque_fullscreen(ev) and ev.start_sec < 1.3:
                continue

        # 8. Auto-enable Focal-Tracked 50/50 Split-Screen ONLY on truly full-frame opaque graphics
        # (NEVER on `b_roll_overlay` `top_card` which would create a double speaker face!)
        is_pip_broll = (
            ev.effect_id == "b_roll_overlay"
            and str(params.get("layout", "fullscreen")).strip().lower() == "top_card"
        )
        if is_pip_broll and "split_50_50" in params:
            params.pop("split_50_50", None)
        elif (
            genre_profile.prefer_split_50_50_on_opaque
            and is_event_opaque_fullscreen(ev)
            and "split_50_50" not in params
        ):
            params["split_50_50"] = True

        cleaned.append(ev.model_copy(update={"parameters": params}))
    return cleaned
