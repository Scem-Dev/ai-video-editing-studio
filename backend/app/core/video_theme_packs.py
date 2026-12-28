"""AI Video Theme & Visual DNA Packs: auto-matches subtitle fonts, highlight colors & B-roll art direction to niche."""

from __future__ import annotations

import re
from dataclasses import dataclass


@dataclass(frozen=True)
class VideoThemePack:
    theme_id: str
    display_name: str
    caption_preset: str  # cinematic_two_line | cinematic_dual_font | cinematic_word_highlight
    primary_font_role: str
    highlight_font_role: str
    primary_color_hex: str
    highlight_color_hex: str
    glow_color_hex: str
    hook_banner_accent_hex: str
    broll_style_suffix: str
    transition_style: str  # dip_black | light_leak_flash


THEME_PACKS: dict[str, VideoThemePack] = {
    "finance_authority": VideoThemePack(
        theme_id="finance_authority",
        display_name="Finance & Business Authority (White Serif + Electric Gold Cursive)",
        caption_preset="cinematic_dual_font",
        primary_font_role="serif_bold",
        highlight_font_role="script_calligraphic",
        primary_color_hex="#FFFFFF",
        highlight_color_hex="#FFE01B",
        glow_color_hex="#F59E0B",
        hook_banner_accent_hex="#FFE01B",
        broll_style_suffix=(
            "dark luxury cinematic lighting, deep midnight navy shadows and warm metallic gold highlights, "
            "ultra-crisp editorial depth"
        ),
        transition_style="dip_black",
    ),
    "travel_lifestyle": VideoThemePack(
        theme_id="travel_lifestyle",
        display_name="Travel & Lifestyle Discovery (White Serif + Sky Cyan Cursive)",
        caption_preset="cinematic_dual_font",
        primary_font_role="serif_bold",
        highlight_font_role="script_calligraphic",
        primary_color_hex="#FFFFFF",
        highlight_color_hex="#38C8FF",
        glow_color_hex="#0EA5E9",
        hook_banner_accent_hex="#FDE047",
        broll_style_suffix=(
            "lush sunlit documentary cinematography, vibrant natural landscape colors, golden hour atmosphere, "
            "crisp travel reel framing"
        ),
        transition_style="light_leak_flash",
    ),
    "tech_modern": VideoThemePack(
        theme_id="tech_modern",
        display_name="Tech, Auto & Innovation (White Serif + Electric Cyan Cursive)",
        caption_preset="cinematic_dual_font",
        primary_font_role="serif_bold",
        highlight_font_role="script_calligraphic",
        primary_color_hex="#FFFFFF",
        highlight_color_hex="#00E5FF",
        glow_color_hex="#0284C7",
        hook_banner_accent_hex="#38BDF8",
        broll_style_suffix=(
            "sleek dark commercial studio lighting, precision modern engineering, subtle electric cyan rim light, "
            "razor-sharp macro depth"
        ),
        transition_style="dip_black",
    ),
    "health_trust": VideoThemePack(
        theme_id="health_trust",
        display_name="Health, Optical & Trust (White Serif + Fresh Teal Cursive)",
        caption_preset="cinematic_dual_font",
        primary_font_role="serif_bold",
        highlight_font_role="script_calligraphic",
        primary_color_hex="#FFFFFF",
        highlight_color_hex="#2DD4BF",
        glow_color_hex="#0D9488",
        hook_banner_accent_hex="#FBBF24",
        broll_style_suffix=(
            "clean bright daylight editorial cinematography, warm trustworthy tones, soft natural depth of field, "
            "modern clinical clarity"
        ),
        transition_style="light_leak_flash",
    ),
    "viral_storytelling": VideoThemePack(
        theme_id="viral_storytelling",
        display_name="Viral Storytelling & Motivation (White Serif + Warm Gold Cursive)",
        caption_preset="cinematic_dual_font",
        primary_font_role="serif_bold",
        highlight_font_role="script_calligraphic",
        primary_color_hex="#FFFFFF",
        highlight_color_hex="#FACC15",
        glow_color_hex="#F59E0B",
        hook_banner_accent_hex="#FACC15",
        broll_style_suffix=(
            "high-contrast dramatic storytelling cinematography, warm golden rim lighting, rich shadows, "
            "filmic shallow depth of field"
        ),
        transition_style="dip_black",
    ),
    "eclipse_poster": VideoThemePack(
        theme_id="eclipse_poster",
        display_name="Eclipse Moving Posters (Swiss Editorial Black, White & Crimson Red)",
        caption_preset="cinematic_two_line",
        primary_font_role="sans_bold",
        highlight_font_role="sans_bold",
        primary_color_hex="#FFFFFF",
        highlight_color_hex="#D30D0F",
        glow_color_hex="#D30D0F",
        hook_banner_accent_hex="#D30D0F",
        broll_style_suffix=(
            "high-contrast minimalist monochrome editorial photography, Swiss poster aesthetic, dramatic studio "
            "chiaroscuro lighting with a single bold crimson red accent"
        ),
        transition_style="dip_black",
    ),
    "agency_pro": VideoThemePack(
        theme_id="agency_pro",
        display_name="Commercial Agency Pro (Filmic Studio Grade + Glowing Red & Amber)",
        caption_preset="cinematic_two_line",
        primary_font_role="serif_bold",
        highlight_font_role="sans_bold",
        primary_color_hex="#FFFFFF",
        highlight_color_hex="#E51A1A",
        glow_color_hex="#E51A1A",
        hook_banner_accent_hex="#F59E0B",
        broll_style_suffix=(
            "clean bright commercial production studio cinematography, soft teal shadows and creamy warm golden "
            "highlights, crisp agency editorial framing with bold crimson and amber accents"
        ),
        transition_style="light_leak_flash",
    ),
    "lightbox_editorial": VideoThemePack(
        theme_id="lightbox_editorial",
        display_name="Lightbox Editorial (Warm Paper, Instrument Serif Italic & Signal Red)",
        caption_preset="cinematic_two_line",
        primary_font_role="serif_bold",
        highlight_font_role="serif_bold",
        primary_color_hex="#FFFFFF",
        highlight_color_hex="#F0352B",
        glow_color_hex="#F0352B",
        hook_banner_accent_hex="#F0352B",
        broll_style_suffix=(
            "warm minimalist editorial studio photography, soft gallery lighting, tactile archival paper texture, "
            "clean frosted glass and subtle crimson accents"
        ),
        transition_style="dip_black",
    ),
    "vlog_cinematic": VideoThemePack(
        theme_id="vlog_cinematic",
        display_name="Vlog Edits Cinematic (Warm Violet/Amber Film LUT & Bodoni Gold)",
        caption_preset="cinematic_dual_font",
        primary_font_role="serif_bold",
        highlight_font_role="sans_bold",
        primary_color_hex="#FFFFFF",
        highlight_color_hex="#F6B808",
        glow_color_hex="#F6B808",
        hook_banner_accent_hex="#F6B808",
        broll_style_suffix=(
            "cinematic handheld travel vlog cinematography, warm violet shadows and golden amber highlights, "
            "subtle 35mm film grain, rich natural contrast"
        ),
        transition_style="light_leak_flash",
    ),
    "amethyst_glass": VideoThemePack(
        theme_id="amethyst_glass",
        display_name="Amethyst Glass (Pastel Lavender Posters, Bodoni Violet & 3D Glass)",
        caption_preset="cinematic_two_line",
        primary_font_role="serif_bold",
        highlight_font_role="serif_bold",
        primary_color_hex="#FFFFFF",
        highlight_color_hex="#A654EA",
        glow_color_hex="#7A1FC8",
        hook_banner_accent_hex="#8A2FD2",
        broll_style_suffix=(
            "luxury pastel lavender editorial studio art direction, refractive violet glass objects, soft white "
            "bloom lighting and clean modern minimalism"
        ),
        transition_style="light_leak_flash",
    ),
    "gym_hype": VideoThemePack(
        theme_id="gym_hype",
        display_name="Gym / Hype Edits (Teal-Green Crushed Blacks, B&W Flicker & Crimson Anton)",
        caption_preset="cinematic_two_line",
        primary_font_role="sans_bold",
        highlight_font_role="sans_bold",
        primary_color_hex="#FFFFFF",
        highlight_color_hex="#DE171A",
        glow_color_hex="#DE171A",
        hook_banner_accent_hex="#DE171A",
        broll_style_suffix=(
            "high-contrast gritty athletic cinematography, moody teal-green shadows, crushed deep blacks, "
            "warm skin highlights, dramatic hard rim light"
        ),
        transition_style="dip_black",
    ),
}

_THEME_KEYWORDS: dict[str, tuple[str, ...]] = {
    "finance_authority": (
        "crypto",
        "bitcoin",
        "shiba",
        "market cap",
        "invest",
        "investor",
        "money",
        "lakhs",
        "lakh",
        "crore",
        "rupee",
        "finance",
        "loan",
        "lic",
        "bond",
        "insurance",
        "real estate",
        "passive income",
        "chit",
        "profit",
        "business",
        "bni",
        "revenue",
        "tax",
        "stock",
        "mutual fund",
        "salary",
        "wealth",
        "networking",
        "entrepreneur",
        "stall",
        "expo",
        "owner",
        "employee",
    ),
    "travel_lifestyle": (
        "travel",
        "visit",
        "visiting",
        "ooty",
        "kodaikanal",
        "munnar",
        "vattavada",
        "hill station",
        "mountain",
        "waterfall",
        "forest",
        "village",
        "resort",
        "hotel",
        "trip",
        "vacation",
        "holiday",
        "beach",
        "viewpoint",
        "wildlife",
        "elephant",
        "cave",
        "trek",
        "tour",
        "destination",
        "hidden place",
        "restaurant",
        "food",
        "cafe",
        "recipe",
        "wedding",
        "fashion",
    ),
    "tech_modern": (
        "ai",
        "software",
        "app",
        "tech",
        "car",
        "hyundai",
        "verna",
        "ev",
        "electric",
        "battery",
        "lithium",
        "engine",
        "mileage",
        "smartphone",
        "phone",
        "laptop",
        "gadget",
        "camera",
        "drone",
        "coding",
        "automation",
        "machine",
        "solar",
        "inverter",
    ),
    "health_trust": (
        "eye",
        "eyes",
        "glasses",
        "lens",
        "lenses",
        "glare",
        "vision",
        "optometrist",
        "doctor",
        "clinic",
        "hospital",
        "health",
        "medical",
        "water",
        "filter",
        "purifier",
        "ro",
        "tds",
        "skin",
        "hair",
        "dental",
        "diet",
        "fitness",
        "sleep",
        "screen time",
    ),
}


def detect_video_theme_pack(
    transcript_text: str,
    *,
    title: str = "",
    style_profile: str = "auto",
    explicit_theme_id: str | None = None,
) -> VideoThemePack:
    """Select the highest-fit VideoThemePack automatically from the video's transcript & topic."""
    if explicit_theme_id and explicit_theme_id in THEME_PACKS:
        return THEME_PACKS[explicit_theme_id]

    blob = f"{title} {transcript_text}".lower()
    scores: dict[str, int] = {}
    for tid, kws in _THEME_KEYWORDS.items():
        score = 0
        for kw in kws:
            if " " in kw:
                if kw in blob:
                    score += 3
            else:
                hits = len(re.findall(rf"\b{re.escape(kw)}\b", blob))
                score += min(4, hits)
        scores[tid] = score

    best_tid, best_score = max(scores.items(), key=lambda kv: kv[1])
    if best_score >= 2:
        return THEME_PACKS[best_tid]

    if style_profile == "lifestyle_vlog":
        return THEME_PACKS["travel_lifestyle"]
    if style_profile == "bento_explainer":
        return THEME_PACKS["tech_modern"]
    return THEME_PACKS["viral_storytelling"]


def get_theme_pack(theme_id: str | None) -> VideoThemePack:
    if theme_id and theme_id in THEME_PACKS:
        return THEME_PACKS[theme_id]
    return THEME_PACKS["finance_authority"]


_LIGHT_STOPWORDS = frozenset(
    {
        "the",
        "a",
        "an",
        "is",
        "are",
        "was",
        "were",
        "am",
        "be",
        "been",
        "being",
        "to",
        "of",
        "in",
        "on",
        "at",
        "for",
        "from",
        "by",
        "with",
        "as",
        "that",
        "this",
        "these",
        "those",
        "it",
        "its",
        "you",
        "your",
        "we",
        "our",
        "they",
        "their",
        "and",
        "or",
        "but",
        "if",
        "so",
        "just",
        "very",
        "also",
        "have",
        "has",
        "had",
        "do",
        "does",
        "did",
        "will",
        "can",
        "may",
        "might",
        "about",
        "into",
        "than",
        "then",
        "there",
    }
)


def pick_important_word_indices(words: list[dict]) -> set[int]:
    """Select 1–2 semantically important words in a caption page (numbers, currency, proper nouns, power terms)."""
    if not words:
        return set()
    scored: list[tuple[float, int]] = []
    for idx, wd in enumerate(words):
        raw = str(wd.get("text") or "").strip()
        clean = re.sub(r"[^a-zA-Z0-9₹$%]", "", raw)
        low = clean.lower()
        if not clean:
            continue
        score = 0.0
        if any(ch.isdigit() for ch in clean) or any(sym in raw for sym in ("₹", "$", "%", "×")):
            score += 6.0
        if idx > 0 and raw[:1].isupper() and len(clean) >= 3:
            score += 3.2  # Proper noun / place / brand name
        if low in _LIGHT_STOPWORDS:
            score -= 3.0
        else:
            score += min(3.0, len(clean) * 0.35)
        if wd.get("active"):
            score += 0.9
        scored.append((score, idx))

    if not scored:
        return {len(words) - 1}
    scored.sort(key=lambda item: (-item[0], item[1]))
    top_count = 2 if len(words) >= 5 and len(scored) >= 2 and scored[1][0] >= 2.2 else 1
    chosen = {idx for sc, idx in scored[:top_count] if sc > 0.5}
    return chosen or {scored[0][1]}
