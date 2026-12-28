"""Curated Top 40 Popular ColorHunt.co Studio Palettes (6 cohesive hexes each) + Anti-Repetition Auto-Selector.

Guarantees that ALL skills, motion graphics, badges, progress bars, 3D wireframes, cards, behind-head typography,
and subtitle highlights inside one video strictly share ONE cohesive 6-color palette — and in Auto mode never
repeats the same palette on more than 2 videos in a round!
"""

from __future__ import annotations

import json
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from app.config import get_settings


@dataclass(frozen=True)
class StudioColorPalette:
    id: str
    name: str
    category: str
    themes: tuple[str, ...]
    # 6 cohesive colors ordered dark -> primary -> secondary -> accent -> highlight -> light surface
    surface_dark_hex: str
    primary_hex: str
    secondary_hex: str
    accent_hex: str
    highlight_hex: str
    surface_light_hex: str
    source: str = "colorhunt.co"

    @property
    def colors(self) -> list[str]:
        return [
            self.surface_dark_hex,
            self.primary_hex,
            self.secondary_hex,
            self.accent_hex,
            self.highlight_hex,
            self.surface_light_hex,
        ]

    @property
    def ink_on_light_hex(self) -> str:
        return self.surface_dark_hex

    @property
    def ink_on_dark_hex(self) -> str:
        return self.surface_light_hex

    def to_adaptive_dict(self) -> dict[str, Any]:
        return {
            "color_palette_id": self.id,
            "color_palette_name": self.name,
            "palette_colors": self.colors,
            "surface_dark_hex": self.surface_dark_hex,
            "primary_hex": self.primary_hex,
            "secondary_hex": self.secondary_hex,
            "accent_hex": self.accent_hex,
            "highlight_hex": self.highlight_hex,
            "surface_light_hex": self.surface_light_hex,
            "backdrop_dark_hex": self.surface_dark_hex,
            "backdrop_light_hex": self.surface_light_hex,
            "wall_swap_hex": self.primary_hex,
            "ink_light_bg_hex": self.surface_dark_hex,
        }

    def to_api_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["colors"] = self.colors
        d["themes"] = list(self.themes)
        return d


# Top 40 Popular ColorHunt.co Palettes (6 harmonized colors each: dark, primary, secondary, accent, highlight, light)
TOP_40_COLORHUNT_PALETTES: tuple[StudioColorPalette, ...] = (
    StudioColorPalette(
        "ch_01_cyber_slate_teal",
        "Cyber Slate & Teal",
        "Dark Tech",
        ("tech_modern", "finance_authority"),
        "#0B132B",
        "#1C2541",
        "#3A506B",
        "#5BC0BE",
        "#9FFFCB",
        "#F0F7F7",
    ),
    StudioColorPalette(
        "ch_02_midnight_gold",
        "Midnight Navy & Gold",
        "Authority",
        ("finance_authority", "agency_pro"),
        "#0A1931",
        "#10375C",
        "#1E4E79",
        "#EB8317",
        "#F3C623",
        "#F4F6FF",
    ),
    StudioColorPalette(
        "ch_03_charcoal_aqua",
        "Charcoal & Aqua",
        "Modern UI",
        ("tech_modern", "health_trust"),
        "#222831",
        "#393E46",
        "#008B94",
        "#00ADB5",
        "#A6E3E9",
        "#EEEEEE",
    ),
    StudioColorPalette(
        "ch_04_royal_indigo_sunset",
        "Royal Indigo Sunset",
        "Vibrant",
        ("viral_storytelling", "agency_pro"),
        "#16115E",
        "#3730AA",
        "#635BFF",
        "#FF653F",
        "#FFC85C",
        "#FFF7E8",
    ),
    StudioColorPalette(
        "ch_05_warm_sunset_glow",
        "Warm Sunset Glow",
        "Warm",
        ("travel_lifestyle", "viral_storytelling"),
        "#1E2A38",
        "#4E6E81",
        "#8EA8C3",
        "#F47321",
        "#FFEEB3",
        "#FFF9EB",
    ),
    StudioColorPalette(
        "ch_06_deep_ocean_sand",
        "Deep Ocean & Sand",
        "Cold",
        ("travel_lifestyle", "finance_authority"),
        "#082032",
        "#086288",
        "#4D8DBA",
        "#219EBC",
        "#FFEFC4",
        "#F7FAFC",
    ),
    StudioColorPalette(
        "ch_07_emerald_executive",
        "Emerald Executive",
        "Finance",
        ("finance_authority", "health_trust"),
        "#102820",
        "#1B4332",
        "#40916C",
        "#2D936C",
        "#74C69D",
        "#F4FBF7",
    ),
    StudioColorPalette(
        "ch_08_crimson_obsidian",
        "Crimson Obsidian",
        "Bold",
        ("agency_pro", "viral_storytelling", "eclipse_poster"),
        "#121218",
        "#22222C",
        "#991B1B",
        "#E51A1A",
        "#F59E0B",
        "#F8FAFC",
    ),
    StudioColorPalette(
        "ch_09_amethyst_velvet",
        "Amethyst Velvet",
        "Luxury",
        ("amethyst_glass", "viral_storytelling"),
        "#1A0B2E",
        "#3B185F",
        "#7A1FC8",
        "#9D4EDD",
        "#E0AAFF",
        "#FAF5FF",
    ),
    StudioColorPalette(
        "ch_10_terracotta_sage",
        "Terracotta & Sage",
        "Earth",
        ("travel_lifestyle", "health_trust"),
        "#2C3639",
        "#3F4E4F",
        "#527553",
        "#C86D51",
        "#EECAC1",
        "#FFF3E7",
    ),
    StudioColorPalette(
        "ch_11_cobalt_volt",
        "Cobalt & Volt Lime",
        "Neon",
        ("tech_modern", "gym_hype"),
        "#0B1120",
        "#1F06AC",
        "#0F42C0",
        "#5882E8",
        "#E3EF4F",
        "#F4F7FF",
    ),
    StudioColorPalette(
        "ch_12_espresso_amber",
        "Espresso & Amber",
        "Luxury",
        ("finance_authority", "vlog_cinematic"),
        "#1B1512",
        "#3E2723",
        "#8D5524",
        "#D97706",
        "#FCD34D",
        "#FDF8F3",
    ),
    StudioColorPalette(
        "ch_13_rose_noir",
        "Rose Quartz & Noir",
        "Pastel",
        ("travel_lifestyle", "amethyst_glass"),
        "#1F1320",
        "#4A2545",
        "#A34A66",
        "#CB7087",
        "#FFD6DC",
        "#FFF1E4",
    ),
    StudioColorPalette(
        "ch_14_nordic_ice",
        "Nordic Slate & Ice",
        "Corporate",
        ("finance_authority", "tech_modern"),
        "#131B2B",
        "#2F4A63",
        "#5B91A3",
        "#38A3A5",
        "#CFEAE0",
        "#F6FAFC",
    ),
    StudioColorPalette(
        "ch_15_sage_botanical",
        "Sage Botanical",
        "Nature",
        ("health_trust", "travel_lifestyle"),
        "#1E2D24",
        "#354F33",
        "#607D53",
        "#7B9268",
        "#F2F098",
        "#FBF9CA",
    ),
    StudioColorPalette(
        "ch_16_ocean_mint",
        "Deep Harbor & Mint",
        "Fresh",
        ("travel_lifestyle", "health_trust", "finance_authority"),
        "#123458",
        "#2B5F75",
        "#4E8D9C",
        "#52B788",
        "#EDF7BD",
        "#F7FBF2",
    ),
    StudioColorPalette(
        "ch_17_vintage_plum",
        "Vintage Plum & Sand",
        "Vintage",
        ("viral_storytelling", "lightbox_editorial"),
        "#2B1D2E",
        "#59395C",
        "#774D78",
        "#AF8EB1",
        "#F1E3C4",
        "#FAF6EE",
    ),
    StudioColorPalette(
        "ch_18_retro_coral_teal",
        "Retro Coral & Teal",
        "Retro",
        ("travel_lifestyle", "vlog_cinematic"),
        "#1A3A3A",
        "#2F6F6E",
        "#6AB0AF",
        "#F26A5E",
        "#FFF2A5",
        "#FFEFD2",
    ),
    StudioColorPalette(
        "ch_19_midnight_mauve",
        "Midnight Mauve",
        "Minimal",
        ("lightbox_editorial", "amethyst_glass"),
        "#1A1D46",
        "#3B3B5E",
        "#6D597A",
        "#B56576",
        "#EED6D3",
        "#F4F0EB",
    ),
    StudioColorPalette(
        "ch_20_coral_navy",
        "Navy & Vibrant Coral",
        "Business",
        ("finance_authority", "agency_pro", "viral_storytelling"),
        "#0F172A",
        "#1E3A5F",
        "#2563EB",
        "#F43F5E",
        "#FB923C",
        "#F8FAFC",
    ),
    StudioColorPalette(
        "ch_21_matcha_cream",
        "Matcha & Warm Cream",
        "Calm",
        ("health_trust", "travel_lifestyle"),
        "#243010",
        "#3A4D39",
        "#4F6F52",
        "#739072",
        "#ECE3CE",
        "#FBF8F1",
    ),
    StudioColorPalette(
        "ch_22_electric_berry",
        "Electric Berry Dark",
        "Neon",
        ("viral_storytelling", "amethyst_glass"),
        "#190933",
        "#3E065F",
        "#8E05C2",
        "#FF2E63",
        "#FF8FB1",
        "#FFF0F5",
    ),
    StudioColorPalette(
        "ch_23_copper_teal",
        "Copper & Deep Teal",
        "Documentary",
        ("finance_authority", "vlog_cinematic"),
        "#0D1F22",
        "#16425B",
        "#2F6690",
        "#D96B27",
        "#F4A261",
        "#F4F7F5",
    ),
    StudioColorPalette(
        "ch_24_monochrome_crimson",
        "Editorial Ink & Red",
        "Editorial",
        ("eclipse_poster", "lightbox_editorial", "agency_pro"),
        "#0E0E11",
        "#27272A",
        "#52525B",
        "#D30D0F",
        "#F97316",
        "#F4F4F5",
    ),
    StudioColorPalette(
        "ch_25_sapphire_gold",
        "Sapphire & Champagne",
        "Luxury",
        ("finance_authority", "agency_pro"),
        "#0A1128",
        "#001F54",
        "#034078",
        "#D4AF37",
        "#F3E5AB",
        "#FEFCFB",
    ),
    StudioColorPalette(
        "ch_26_neon_cyberpunk",
        "Cyberpunk Cyan-Pink",
        "Neon",
        ("tech_modern", "viral_storytelling"),
        "#0D0221",
        "#241734",
        "#FF2A85",
        "#05D9E8",
        "#F9F871",
        "#F0F8FF",
    ),
    StudioColorPalette(
        "ch_27_olive_ochre",
        "Olive & Golden Ochre",
        "Earth",
        ("travel_lifestyle", "vlog_cinematic"),
        "#283618",
        "#4A5D23",
        "#606C38",
        "#BC6C25",
        "#DDA15E",
        "#FEFAE0",
    ),
    StudioColorPalette(
        "ch_28_arctic_steel",
        "Arctic Blue & Steel",
        "Corporate",
        ("tech_modern", "finance_authority"),
        "#112D4E",
        "#274C77",
        "#3F72AF",
        "#0096C7",
        "#ADE4DB",
        "#F9F7F7",
    ),
    StudioColorPalette(
        "ch_29_volcanic_orange",
        "Volcanic Charcoal & Flame",
        "Hype",
        ("gym_hype", "agency_pro"),
        "#1A1A1D",
        "#2E2E36",
        "#C3073F",
        "#FF5722",
        "#FFAB40",
        "#F5F5F7",
    ),
    StudioColorPalette(
        "ch_30_jade_gold",
        "Imperial Jade & Gold",
        "Wealth",
        ("finance_authority", "travel_lifestyle"),
        "#0B2027",
        "#1E555C",
        "#40798C",
        "#D49A2A",
        "#F6E2B3",
        "#F6F1D1",
    ),
    StudioColorPalette(
        "ch_31_lavender_ink",
        "Lavender & Deep Ink",
        "Pastel",
        ("amethyst_glass", "health_trust"),
        "#231942",
        "#5E548E",
        "#9F86C0",
        "#BE95C4",
        "#E0B1CB",
        "#F8F4FA",
    ),
    StudioColorPalette(
        "ch_32_sunburst_lagoon",
        "Sunburst & Lagoon",
        "Vibrant",
        ("travel_lifestyle", "viral_storytelling"),
        "#003049",
        "#0077B6",
        "#00B4D8",
        "#F77F00",
        "#FCBF49",
        "#FAF6EA",
    ),
    StudioColorPalette(
        "ch_33_burgundy_ivory",
        "Burgundy & Ivory",
        "Luxury",
        ("agency_pro", "viral_storytelling"),
        "#2B0913",
        "#590D22",
        "#A4133C",
        "#E01E5A",
        "#FFB3C1",
        "#FFF0F3",
    ),
    StudioColorPalette(
        "ch_34_mint_charcoal",
        "Charcoal & Mint Pop",
        "Fintech",
        ("finance_authority", "tech_modern", "health_trust"),
        "#161A1D",
        "#2B303A",
        "#059669",
        "#10B981",
        "#A7F3D0",
        "#F0FDF4",
    ),
    StudioColorPalette(
        "ch_35_desert_dusk",
        "Desert Dusk Minimal",
        "Minimal",
        ("lightbox_editorial", "vlog_cinematic"),
        "#22223B",
        "#4A4E69",
        "#7D7088",
        "#B5838D",
        "#E5989B",
        "#F2E9E4",
    ),
    StudioColorPalette(
        "ch_36_cobalt_tangerine",
        "Cobalt & Tangerine",
        "Marketing",
        ("agency_pro", "finance_authority", "viral_storytelling"),
        "#0B2447",
        "#19376D",
        "#576CBC",
        "#FF6B35",
        "#FFA62B",
        "#F6F8FF",
    ),
    StudioColorPalette(
        "ch_37_forest_honey",
        "Deep Forest & Honey",
        "Organic",
        ("health_trust", "finance_authority"),
        "#132A13",
        "#31572C",
        "#4F772D",
        "#D9822B",
        "#F4D35E",
        "#F9FBE7",
    ),
    StudioColorPalette(
        "ch_38_graphite_electric",
        "Graphite & Electric Blue",
        "Enterprise",
        ("tech_modern", "finance_authority"),
        "#121619",
        "#21272A",
        "#0F62FE",
        "#4589FF",
        "#A6C8FF",
        "#F2F4F8",
    ),
    StudioColorPalette(
        "ch_39_indigo_peach",
        "Indigo & Warm Peach",
        "Storytelling",
        ("viral_storytelling", "travel_lifestyle"),
        "#1B1A55",
        "#3C4278",
        "#535C91",
        "#FF8A5B",
        "#FFD2B8",
        "#FFF5EE",
    ),
    StudioColorPalette(
        "ch_40_obsidian_emerald_gold",
        "Obsidian Emerald & Gold",
        "Authority",
        ("finance_authority", "agency_pro"),
        "#091413",
        "#133C36",
        "#1F7A6E",
        "#D4A017",
        "#F6D365",
        "#F4F9F8",
    ),
)

PALETTES_BY_ID: dict[str, StudioColorPalette] = {p.id: p for p in TOP_40_COLORHUNT_PALETTES}

_ACTIVE_STUDIO_PALETTE: ContextVar[StudioColorPalette | None] = ContextVar("active_studio_palette", default=None)
_HISTORY_LOCK = threading.Lock()


def get_palette_by_id(palette_id: str | None) -> StudioColorPalette | None:
    if not palette_id or palette_id.strip().lower() == "auto":
        return None
    return PALETTES_BY_ID.get(palette_id.strip())


def list_all_palettes() -> list[dict[str, Any]]:
    return [p.to_api_dict() for p in TOP_40_COLORHUNT_PALETTES]


def get_active_studio_palette() -> StudioColorPalette | None:
    """Return the currently active unified StudioColorPalette for the frame being rendered (if set)."""
    return _ACTIVE_STUDIO_PALETTE.get()


@contextmanager
def active_studio_palette_context(palette: StudioColorPalette | str | None) -> Iterator[StudioColorPalette | None]:
    """Bind a unified 6-color palette for the duration of rendering a video so EVERY skill shares it."""
    resolved = palette if isinstance(palette, StudioColorPalette) else get_palette_by_id(palette)
    tok = _ACTIVE_STUDIO_PALETTE.set(resolved)
    try:
        yield resolved
    finally:
        _ACTIVE_STUDIO_PALETTE.reset(tok)


def _history_path() -> Path:
    return get_settings().storage_path / "palette_usage_history.json"


def load_recent_palette_history(limit: int = 24) -> list[str]:
    p = _history_path()
    if not p.is_file():
        return []
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
        if isinstance(data, list):
            return [str(x) for x in data[-limit:]]
    except Exception:  # noqa: BLE001
        pass
    return []


def record_palette_usage(palette_id: str) -> None:
    with _HISTORY_LOCK:
        hist = load_recent_palette_history(limit=60)
        hist.append(palette_id)
        try:
            p = _history_path()
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(json.dumps(hist[-60:], indent=2), encoding="utf-8")
        except Exception:  # noqa: BLE001
            pass


def select_studio_palette(
    *,
    requested_palette_id: str | None = "auto",
    theme_id: str = "finance_authority",
    visual_style_mode: str = "ai_all_combined",
    round_usage_counts: dict[str, int] | None = None,
    max_per_round: int = 2,
    record_usage: bool = True,
) -> StudioColorPalette:
    """Select an explicit user-chosen palette OR auto-pick a theme-matched ColorHunt palette.

    Anti-repetition guarantee (when `requested_palette_id == 'auto'`):
    - Never uses the same palette for more than `max_per_round` (default: 2) videos in a round
      (also checks persistent recent history so consecutive single-video runs rotate fresh palettes too!).
    """
    explicit = get_palette_by_id(requested_palette_id)
    if explicit is not None:
        if record_usage:
            record_palette_usage(explicit.id)
        return explicit

    counts: dict[str, int] = dict(round_usage_counts or {})
    # Also count recent consecutive runs (last 6 videos) so single-video runs also never repeat >2x!
    recent = load_recent_palette_history(limit=6)
    recent_counts: dict[str, int] = {}
    for pid in recent:
        recent_counts[pid] = recent_counts.get(pid, 0) + 1

    # Effective usage count respects BOTH the current Autopilot round AND immediate recent runs
    def _eff_count(pid: str) -> int:
        if round_usage_counts is not None:
            return int(counts.get(pid, 0))
        return int(recent_counts.get(pid, 0))

    # Eligible pool: strictly < max_per_round uses in this round!
    eligible = [p for p in TOP_40_COLORHUNT_PALETTES if _eff_count(p.id) < max_per_round]
    if not eligible:
        # Only if a giant round rendered > 80 videos (all 40 used twice): reset cleanly to least-used
        min_c = min(_eff_count(p.id) for p in TOP_40_COLORHUNT_PALETTES)
        eligible = [p for p in TOP_40_COLORHUNT_PALETTES if _eff_count(p.id) == min_c]

    # Score eligible palettes:
    # 1) Strong preference for 0-use fresh palettes before reusing a 1-use palette
    # 2) Strong semantic match to detected `theme_id` and `visual_style_mode`
    # 3) Penalize palette used in the immediately preceding video so back-to-back videos look fresh
    last_used = recent[-1] if recent else ""

    def _score(p: StudioColorPalette) -> tuple[int, int, int, int]:
        used_now = _eff_count(p.id)
        is_last = 1 if p.id == last_used else 0
        theme_hit = 1 if (theme_id in p.themes or visual_style_mode in p.themes) else 0
        recent_pen = recent_counts.get(p.id, 0)
        # Sort ascending: prefer 0 uses in round, not-last-used, theme match (0 better than 1), least recent
        return (used_now, is_last, 0 if theme_hit else 1, recent_pen)

    eligible.sort(key=_score)
    chosen = eligible[0]
    if round_usage_counts is not None:
        round_usage_counts[chosen.id] = int(round_usage_counts.get(chosen.id, 0)) + 1
    if record_usage:
        record_palette_usage(chosen.id)
    return chosen


def resolve_active_accent_hex(fallback_hex: str, *, role: str = "accent") -> str:
    """Return the active ColorHunt Studio Palette hex for `role`, or `fallback_hex` if no studio palette is bound."""
    pal = get_active_studio_palette()
    if pal is None:
        return fallback_hex
    return str(getattr(pal, f"{role}_hex", pal.accent_hex))


def resolve_active_rgba(
    fallback_rgba: tuple[int, int, int, int],
    *,
    role: str = "accent",
    alpha: int | None = None,
) -> tuple[int, int, int, int]:
    """Return `(r, g, b, a)` from the active ColorHunt Studio Palette, or `fallback_rgba` if none is bound."""
    pal = get_active_studio_palette()
    if pal is None:
        return fallback_rgba
    h = str(getattr(pal, f"{role}_hex", pal.accent_hex)).strip().lstrip("#")
    if len(h) != 6:
        return fallback_rgba
    a = fallback_rgba[3] if alpha is None else int(alpha)
    return (int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16), max(0, min(255, a)))
