"""Design-Engineering Tokens, Colorful Palettes, Important-Word Scorer, & AI Art Styles.

Distills typography/motion/color harmony principles inspired by:
- AgentsORG/design-engineering (spring physics, optical font pairing, layered glassmorphism)
- gongnyang/reelforge & tugrawork-creator/saas-motion-kit (vibrant palette rotation & variety)
- Editorial Reels typography (3-font Glass Editorial Captions, Glass Lower-Thirds, Serif+Starburst)
"""

from __future__ import annotations

import hashlib
import re
from typing import Any

# Vibrant curated gradient & glow palettes for important-word highlights and badges
COLOR_PALETTES: dict[str, dict[str, Any]] = {
    "golden_glow": {
        "name": "Golden Glow",
        "top_rgb": (255, 252, 210),
        "bottom_rgb": (250, 204, 21),
        "glow_rgb": (234, 179, 8),
        "hex": "#facc15",
        "top_hex": "#fffcd2",
    },
    "hot_magenta": {
        "name": "Hot Magenta",
        "top_rgb": (255, 138, 208),
        "bottom_rgb": (255, 30, 154),
        "glow_rgb": (236, 72, 153),
        "hex": "#ff1e9a",
        "top_hex": "#ff8ad0",
    },
    "cyber_lime": {
        "name": "Cyber Lime",
        "top_rgb": (236, 252, 203),
        "bottom_rgb": (163, 230, 53),
        "glow_rgb": (132, 204, 22),
        "hex": "#a3e635",
        "top_hex": "#ecfccb",
    },
    "electric_cyan": {
        "name": "Electric Cyan",
        "top_rgb": (207, 250, 254),
        "bottom_rgb": (34, 211, 238),
        "glow_rgb": (6, 182, 212),
        "hex": "#22d3ee",
        "top_hex": "#cffafe",
    },
    "coral_editorial": {
        "name": "Coral Editorial",
        "top_rgb": (254, 215, 170),
        "bottom_rgb": (251, 113, 133),
        "glow_rgb": (249, 115, 22),
        "hex": "#fb7185",
        "top_hex": "#fed7aa",
    },
    "violet_aurora": {
        "name": "Violet Aurora",
        "top_rgb": (233, 213, 255),
        "bottom_rgb": (168, 85, 247),
        "glow_rgb": (139, 92, 246),
        "hex": "#a855f7",
        "top_hex": "#e9d5ff",
    },
}

PALETTE_ROTATION_ORDER = [
    "golden_glow",
    "hot_magenta",
    "cyber_lime",
    "electric_cyan",
    "coral_editorial",
    "violet_aurora",
]

# Light grammatical / helper words that should act as Script Lead-in or Clean Sans Trailing words,
# NEVER stealing the Giant Colored Hero slot from the actual important keyword!
LIGHT_FUNCTION_WORDS = {
    "a",
    "an",
    "the",
    "that",
    "this",
    "these",
    "those",
    "here",
    "there",
    "where",
    "when",
    "what",
    "which",
    "who",
    "whom",
    "whose",
    "how",
    "why",
    "with",
    "from",
    "into",
    "onto",
    "upon",
    "over",
    "under",
    "about",
    "after",
    "before",
    "between",
    "through",
    "during",
    "without",
    "within",
    "your",
    "our",
    "their",
    "his",
    "her",
    "its",
    "my",
    "you",
    "we",
    "they",
    "them",
    "just",
    "only",
    "very",
    "also",
    "even",
    "still",
    "already",
    "will",
    "would",
    "could",
    "should",
    "can",
    "may",
    "might",
    "must",
    "have",
    "has",
    "had",
    "been",
    "being",
    "are",
    "was",
    "were",
    "is",
    "am",
    "do",
    "does",
    "did",
    "for",
    "and",
    "but",
    "or",
    "nor",
    "so",
    "yet",
    "to",
    "of",
    "in",
    "on",
    "at",
    "by",
    "as",
    "if",
    "than",
    "then",
    "some",
    "such",
    "each",
    "every",
    "both",
}

# 11 Curated AI B-Roll Visual Art Styles (Photorealistic + the 10 Viral Claude Animation Styles)
BROLL_ART_STYLES: dict[str, str] = {
    "photorealistic": (
        "Photorealistic 8K commercial cinematography, natural shallow depth of field, "
        "dramatic rim lighting, ARRI Alexa color science."
    ),
    "claymation": (
        "Handcrafted tactile stop-motion claymation diorama, soft studio key light, "
        "subtle fingerprint clay textures, miniature tilt-shift depth of field, Aardman / Laika aesthetic."
    ),
    "anime": (
        "High-detail Makoto Shinkai cinematic anime illustration, vibrant volumetric sky lighting, "
        "painterly backgrounds, crisp cel-shaded foreground focus."
    ),
    "pixel_art": (
        "Masterpiece 32-bit modern isometric pixel art scene, rich dithering, glowing neon ambient lighting, "
        "crisp pixel grid aesthetic."
    ),
    "flat_vector": (
        "Kurzgesagt-inspired modern geometric flat vector motion illustration, vibrant gradients, "
        "clean rounded shapes, dark space/slate contrast."
    ),
    "comic_book": (
        "Spider-Verse kinetic graphic novel illustration, bold ink halftones, Ben-Day dots, "
        "dramatic comic panel lighting, vibrant pop colors."
    ),
    "3d_animation": (
        "Pixar / Blender Cycles 3D stylized feature animation render, subsurface scattering, "
        "soft global illumination, expressive polished 3D materials."
    ),
    "cartoon": (
        "Modern 2D editorial cartoon animation frame, expressive bold outlines, vibrant cel colors, "
        "playful dynamic perspective."
    ),
    "retro_low_poly": (
        "Stylized PS1 / N64 retro low-poly 3D diorama with crisp faceted geometry, synthwave rim lighting, "
        "and nostalgic dithering."
    ),
    "storybook": (
        "Warm hand-painted watercolor & gouache children's storybook illustration on textured cotton paper, "
        "golden magical lighting."
    ),
    "toy_bricks": (
        "Macro Lego Movie style interlocking plastic toy bricks diorama, glossy ABS plastic reflections, "
        "studded baseplate, cinematic miniature studio lighting."
    ),
}


def _hex_to_rgb_tuple(hex_code: str) -> tuple[int, int, int]:
    h = (hex_code or "#F59E0B").strip().lstrip("#")
    if len(h) != 6:
        return (245, 158, 11)
    return (int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16))


def resolve_palette(
    palette_name: str,
    phrase_seed: str = "",
    custom_hex: str | None = None,
    scene_palette: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Return a rich gradient+glow palette (strictly locked to the active ColorHunt Studio Palette when set!)."""
    from app.core.color_palettes import get_active_studio_palette

    active_pal = get_active_studio_palette()
    if active_pal is not None:
        dark_rgb = _hex_to_rgb_tuple(active_pal.surface_dark_hex)
        prim_rgb = _hex_to_rgb_tuple(active_pal.primary_hex)
        sec_rgb = _hex_to_rgb_tuple(active_pal.secondary_hex)
        acc_rgb = _hex_to_rgb_tuple(active_pal.accent_hex)
        hi_rgb = _hex_to_rgb_tuple(active_pal.highlight_hex)
        # Alternate smoothly between accent & secondary within the SAME 6-color palette when requested
        use_alt = phrase_seed.endswith("_alt")
        bot_rgb = sec_rgb if use_alt else acc_rgb
        top_rgb = acc_rgb if use_alt else hi_rgb
        return {
            "name": active_pal.name,
            "top_rgb": top_rgb,
            "bottom_rgb": bot_rgb,
            "secondary_rgb": sec_rgb,
            "primary_rgb": prim_rgb,
            "glow_rgb": acc_rgb,
            "card_tint_rgba": (*dark_rgb, 224),
            "hex": active_pal.secondary_hex if use_alt else active_pal.accent_hex,
            "top_hex": active_pal.accent_hex if use_alt else active_pal.highlight_hex,
        }

    key = (palette_name or "scene_adaptive").strip().lower()
    if key == "scene_adaptive" and scene_palette is not None:
        return scene_palette
    if key in COLOR_PALETTES:
        return COLOR_PALETTES[key]
    if key in ("auto_rainbow", "scene_adaptive"):
        digest = int(hashlib.md5((phrase_seed or "default").encode("utf-8")).hexdigest()[:6], 16)
        chosen = PALETTE_ROTATION_ORDER[digest % len(PALETTE_ROTATION_ORDER)]
        return COLOR_PALETTES[chosen]
    if custom_hex and custom_hex.startswith("#") and len(custom_hex) == 7:
        r = int(custom_hex[1:3], 16)
        g = int(custom_hex[3:5], 16)
        b = int(custom_hex[5:7], 16)
        top = (min(255, r + 65), min(255, g + 65), min(255, b + 65))
        return {
            "name": "Custom",
            "top_rgb": top,
            "bottom_rgb": (r, g, b),
            "glow_rgb": (r, g, b),
            "hex": custom_hex,
            "top_hex": f"#{top[0]:02x}{top[1]:02x}{top[2]:02x}",
        }
    return COLOR_PALETTES["golden_glow"]


def score_word_importance(word_text: str, *, is_active: bool = False, position_idx: int = 0, total: int = 1) -> float:
    """Score a caption word so numbers, metrics, and strong nouns/verbs become the highlighted Hero Word."""
    clean = re.sub(r"[^\w%$₹+]", "", word_text.strip())
    lower = clean.lower()
    if not lower:
        return -10.0

    score = 0.0
    # Numbers, multipliers (10x, 3X), currencies, percentages are top-tier visual anchors
    if any(ch.isdigit() for ch in lower):
        score += 6.5
    if lower in LIGHT_FUNCTION_WORDS:
        score -= 5.0
    else:
        score += 2.5 + min(2.8, len(lower) * 0.34)

    # Slight preference for middle word in a 3-word window (creates balanced "Lead -> HERO -> Trail" layout!)
    if total == 3 and position_idx == 1 and lower not in LIGHT_FUNCTION_WORDS:
        score += 1.1
    elif total >= 2 and position_idx == 0 and lower in LIGHT_FUNCTION_WORDS:
        score -= 1.0

    if is_active and lower not in LIGHT_FUNCTION_WORDS:
        score += 0.9
    return score


def pick_hero_and_secondary_indices(words: list[dict[str, Any]]) -> tuple[int, int | None]:
    """Identify the primary Hero Keyword index (and optional secondary highlight index) in a caption window."""
    if not words:
        return 0, None
    n = len(words)
    scored = [
        (
            score_word_importance(
                str(w.get("text", "")),
                is_active=bool(w.get("active")),
                position_idx=i,
                total=n,
            ),
            i,
        )
        for i, w in enumerate(words)
    ]
    scored.sort(key=lambda pair: pair[0], reverse=True)
    hero_idx = scored[0][1]
    secondary_idx: int | None = None
    if n >= 4 and len(scored) >= 2 and scored[1][0] > 1.5 and abs(scored[1][1] - hero_idx) >= 1:
        secondary_idx = scored[1][1]
    return hero_idx, secondary_idx


def apply_broll_art_style(base_prompt: str, art_style: str | None) -> str:
    """Append curated visual art-direction tokens when a stylized B-roll look is chosen."""
    style_key = (art_style or "photorealistic").strip().lower()
    suffix = BROLL_ART_STYLES.get(style_key, BROLL_ART_STYLES["photorealistic"])
    if style_key == "photorealistic":
        return base_prompt.strip()
    return f"{base_prompt.strip()}. Art style: {suffix}"
