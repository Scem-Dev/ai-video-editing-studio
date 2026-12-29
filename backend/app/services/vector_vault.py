"""Shared Reusable AI Vector Vault (`storage/vector_vault/`) with loose situational matching & Gemini SVG generator.

Design goals:
1. Pre-seeds 48 rich palette-tokenized starter SVGs (`#PRIMARY#`, `#SECONDARY#`, `#ACCENT#`, `#SURFACE#`, `#INK#`).
2. Matches vectors LOOSELY by situation, concept, theme, mood, or genre (never locked to exact keywords!).
3. Rotates vectors across videos in a batch (`used_vector_ids` / `round_vector_counts`) so consecutive videos
   look genuinely distinct — not just color-swapped clones.
4. Optionally generates brand-new minimalist palette-tokenized SVGs via Gemini Flash (~₹0.01/vector),
   validates them with our pure-Python anti-aliased SVG renderer, and saves them permanently so ALL future
   videos reuse them at ₹0!
"""

from __future__ import annotations

import json
import re
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from app.core.starter_vectors import STARTER_VECTORS
from app.core.svg_vector_renderer import rasterize_svg_to_rgba

_DEFAULT_VAULT_ROOT = Path(__file__).resolve().parents[3] / "storage" / "vector_vault"

# Loose situational mood buckets so even when a video doesn't mention a literal object name,
# any beat in that broad situation/vibe gets a contextually fitting saved vector!
_SITUATION_CLUSTERS: dict[str, set[str]] = {
    "celebration": {
        "birthday",
        "party",
        "happy",
        "celebrate",
        "family",
        "kids",
        "wedding",
        "gift",
        "cake",
        "balloon",
        "festival",
        "joy",
        "surprise",
        "fun",
        "enjoy",
        "smile",
        "welcome",
        "friends",
        "anniversary",
        "milestone",
        "congrats",
        "memory",
        "memories",
        "vlog",
        "home",
    },
    "communication": {
        "call",
        "phone",
        "contact",
        "talk",
        "speak",
        "ask",
        "tell",
        "message",
        "whatsapp",
        "dm",
        "comment",
        "share",
        "follow",
        "subscribe",
        "reach",
        "client",
        "customer",
        "support",
        "enquiry",
        "booking",
        "audience",
        "announce",
        "listen",
        "explain",
        "story",
        "interview",
    },
    "idea_insight": {
        "idea",
        "tip",
        "trick",
        "hack",
        "secret",
        "smart",
        "learn",
        "understand",
        "know",
        "think",
        "reason",
        "why",
        "how",
        "solution",
        "strategy",
        "method",
        "way",
        "simple",
        "easy",
        "important",
        "point",
        "lesson",
        "mistake",
        "guide",
        "advice",
        "clarity",
        "compare",
    },
    "money_growth": {
        "business",
        "money",
        "profit",
        "price",
        "cost",
        "budget",
        "save",
        "revenue",
        "sales",
        "growth",
        "scale",
        "deal",
        "dealer",
        "brand",
        "market",
        "invest",
        "value",
        "roi",
        "income",
        "earn",
        "rich",
        "success",
        "win",
        "best",
        "top",
        "buy",
        "sell",
        "order",
    },
    "mobility_auto": {
        "scooter",
        "car",
        "suv",
        "ev",
        "electric",
        "vehicle",
        "bike",
        "battery",
        "range",
        "mileage",
        "charge",
        "charging",
        "motor",
        "showroom",
        "expo",
        "test",
        "drive",
        "ride",
        "model",
        "wheels",
        "road",
        "dashboard",
        "vinfast",
        "skandaa",
    },
    "tech_ai": {
        "ai",
        "app",
        "software",
        "digital",
        "online",
        "cloud",
        "system",
        "auto",
        "automatic",
        "autopilot",
        "video",
        "edit",
        "editing",
        "camera",
        "tool",
        "workflow",
        "process",
        "fast",
        "speed",
        "instant",
        "future",
        "modern",
        "tech",
        "computer",
        "laptop",
        "screen",
    },
    "travel_lifestyle": {
        "travel",
        "trip",
        "place",
        "visit",
        "city",
        "mountain",
        "hill",
        "nature",
        "view",
        "morning",
        "coffee",
        "weekend",
        "vacation",
        "flight",
        "map",
        "location",
        "hotel",
        "resort",
        "explore",
        "adventure",
        "peace",
        "relax",
        "india",
        "delhi",
        "munnar",
    },
    "warning_hook": {
        "stop",
        "avoid",
        "never",
        "wrong",
        "problem",
        "issue",
        "risk",
        "loss",
        "danger",
        "careful",
        "wait",
        "don't",
        "bad",
        "worst",
        "fail",
        "trap",
        "myth",
        "error",
        "warning",
    },
    "time_urgency": {
        "time",
        "minutes",
        "seconds",
        "hours",
        "today",
        "now",
        "fast",
        "quick",
        "daily",
        "everyday",
        "schedule",
        "plan",
        "date",
        "day",
        "deadline",
        "limited",
        "hurry",
    },
}

_GENRE_DEFAULT_CATEGORIES: dict[str, tuple[str, ...]] = {
    "personal_family_vlog": ("celebration", "story_emotion", "travel_lifestyle", "communication"),
    "product_showroom_demo": ("mobility_auto", "trust_authority", "money_growth", "idea_insight"),
    "business_tech_explainer": ("idea_insight", "tech_ai", "money_growth", "communication"),
    "hype_motivational": ("energy_speed", "money_growth", "trust_authority", "time_urgency"),
}


def get_vector_vault_dir(vault_root: Path | None = None) -> Path:
    root = (vault_root or _DEFAULT_VAULT_ROOT).resolve()
    root.mkdir(parents=True, exist_ok=True)
    (root / "svgs").mkdir(parents=True, exist_ok=True)
    return root


def ensure_vector_vault_seeded(vault_root: Path | None = None) -> list[dict[str, Any]]:
    """Ensure all built-in starter SVGs exist in `storage/vector_vault/` and return the full catalog."""
    root = get_vector_vault_dir(vault_root)
    cat_path = root / "catalog.json"
    svgs_dir = root / "svgs"

    existing: list[dict[str, Any]] = []
    if cat_path.is_file():
        try:
            data = json.loads(cat_path.read_text(encoding="utf-8"))
            if isinstance(data, list):
                existing = [r for r in data if isinstance(r, dict) and r.get("id")]
        except Exception:  # noqa: BLE001
            existing = []

    by_id = {str(item["id"]): item for item in existing}
    changed = False
    now_iso = datetime.now(UTC).isoformat()

    for sv in STARTER_VECTORS:
        vid = str(sv["id"])
        svg_file = svgs_dir / f"{vid}.svg"
        if not svg_file.is_file():
            svg_file.write_text(str(sv["svg"]).strip(), encoding="utf-8")
            changed = True
        if vid not in by_id:
            by_id[vid] = {
                "id": vid,
                "name": sv["name"],
                "category": sv["category"],
                "default_motion": sv["default_motion"],
                "broad_themes": list(sv["broad_themes"]),
                "mood_vibes": list(sv["mood_vibes"]),
                "source": "builtin_starter",
                "svg_path": str(svg_file),
                "usage_count": 0,
                "created_at": now_iso,
            }
            changed = True
        else:
            # Refresh file pointer if moved
            if not Path(str(by_id[vid].get("svg_path") or "")).is_file():
                by_id[vid]["svg_path"] = str(svg_file)
                changed = True

    catalog = list(by_id.values())
    if changed or not cat_path.is_file():
        cat_path.write_text(json.dumps(catalog, indent=2, ensure_ascii=False), encoding="utf-8")
    return catalog


def list_vault_vectors(vault_root: Path | None = None) -> list[dict[str, Any]]:
    """Return all saved starter + AI-generated vectors from the Shared Vector Vault."""
    return ensure_vector_vault_seeded(vault_root)


def load_vector_svg(vector_id: str, vault_root: Path | None = None) -> str | None:
    """Load the raw palette-tokenized SVG text for `vector_id` from the Shared Vector Vault."""
    root = get_vector_vault_dir(vault_root)
    direct = root / "svgs" / f"{vector_id}.svg"
    if direct.is_file():
        return direct.read_text(encoding="utf-8")
    catalog = ensure_vector_vault_seeded(root)
    for item in catalog:
        if item.get("id") == vector_id:
            p = Path(str(item.get("svg_path") or ""))
            if p.is_file():
                return p.read_text(encoding="utf-8")
    return None


def get_vector_metadata(vector_id: str, vault_root: Path | None = None) -> dict[str, Any] | None:
    for item in ensure_vector_vault_seeded(vault_root):
        if item.get("id") == vector_id:
            return item
    return None


def render_vault_vector_rgba(
    vector_id: str,
    size_px: int = 160,
    *,
    primary_hex: str = "#F59E0B",
    secondary_hex: str = "#0EA5E9",
    accent_hex: str = "#EC4899",
    surface_hex: str = "#F8FAFC",
    ink_hex: str = "#0F172A",
    finish: str = "matte_vector",
    vault_root: Path | None = None,
) -> Image.Image | None:
    """Load and rasterize a vault vector in the active palette & surface finish."""
    svg_txt = load_vector_svg(vector_id, vault_root=vault_root)
    if not svg_txt:
        return None
    return rasterize_svg_to_rgba(
        svg_txt,
        size_px=size_px,
        primary_hex=primary_hex,
        secondary_hex=secondary_hex,
        accent_hex=accent_hex,
        surface_hex=surface_hex,
        ink_hex=ink_hex,
        finish=finish,
    )


def _tokenize_loose(text: str) -> set[str]:
    low = (text or "").lower()
    words = set(re.findall(r"[a-z0-9\u0900-\u097f\u0b80-\u0bff]+", low))
    return {w for w in words if len(w) >= 2}


# Specific niche props that should ONLY appear when the video/beat actually hints at that subject
# (prevents a random laptop or shopping cart appearing on an embassy queue or frustration beat!)
_NICHE_GUARDED_VECTORS: dict[str, set[str]] = {
    "laptop_code": {"laptop", "computer", "software", "code", "website", "saas", "editing", "app", "dashboard", "tool"},
    "shopping_cart": {"cart", "checkout", "shop", "ecommerce", "store", "buy", "order", "sale", "discount", "retail"},
    "shopping_bag": {"shop", "store", "buy", "order", "sale", "retail", "shopping", "mall", "purchase"},
    "clapperboard": {"edit", "editing", "video", "shoot", "film", "director", "reel", "shorts", "studio", "footage"},
    "video_camera": {"camera", "video", "shoot", "film", "vlog", "lens", "studio", "recording", "footage"},
    "birthday_cake": {"cake", "birthday", "candles", "party", "anniversary", "sweet", "celebration", "केक", "जन्मदिन"},
    "ev_scooter": {"scooter", "ev", "bike", "two-wheeler", "electric", "ride", "mileage", "स्कूटर"},
    "electric_car": {"car", "suv", "vehicle", "drive", "auto", "vinfast", "skandaa", "showroom", "कार"},
}


def match_vector_for_context(
    context_text: str,
    *,
    genre: str = "business_tech_explainer",
    used_in_video: set[str] | None = None,
    round_vector_counts: dict[str, int] | None = None,
    seed_index: int = 0,
    vault_root: Path | None = None,
) -> dict[str, Any]:
    """Loosely match the best saved vector for a beat/video situation — never locked to exact keywords!

    3-Tier Loose Situational Scoring:
      Tier 1: Loose word / partial-stem affinity with the vector's `broad_themes` & `name`
      Tier 2: Broad situational cluster overlap (e.g. talking about 'customers' -> communication -> telephone/megaphone)
      Tier 3: Genre & mood vibe fallback + strict batch rotation so every video & beat gets fresh variety!
    """
    catalog = ensure_vector_vault_seeded(vault_root)
    if not catalog:
        raise RuntimeError("Vector Vault catalog is empty.")

    tokens = _tokenize_loose(context_text)
    low_text = (context_text or "").lower()
    used_vid = used_in_video or set()
    round_counts = round_vector_counts or {}

    # Detect active loose situational clusters from the spoken/visual context
    active_clusters: dict[str, float] = {}
    for cname, cwords in _SITUATION_CLUSTERS.items():
        hits = len(tokens & cwords)
        if hits > 0:
            active_clusters[cname] = float(hits)

    genre_cats = _GENRE_DEFAULT_CATEGORIES.get(genre, _GENRE_DEFAULT_CATEGORIES["business_tech_explainer"])

    scored: list[tuple[float, dict[str, Any]]] = []
    for idx, item in enumerate(catalog):
        vid = str(item["id"])
        # Niche guard: never put a laptop, shopping cart, or EV scooter on an unrelated embassy/frustration beat!
        niche_req = _NICHE_GUARDED_VECTORS.get(vid)
        if niche_req is not None and not (tokens & niche_req):
            continue
        score = 0.0

        # Tier 1: Direct or partial-stem concept overlap (even slight similarity counts!)
        themes = [str(t).lower() for t in (item.get("broad_themes") or [])]
        for th in themes:
            if " " in th:
                if th in low_text:
                    score += 3.2
            elif th in tokens:
                score += 2.6
            elif len(th) >= 4 and any((th[:4] in tok or tok[:4] in th) for tok in tokens if len(tok) >= 4):
                score += 1.15

        # Tier 2: Broad situational cluster affinity (matches similar situations without exact keywords!)
        cat = str(item.get("category") or "")
        vibes = {str(v).lower() for v in (item.get("mood_vibes") or [])}
        if cat in active_clusters:
            score += 2.0 + 0.45 * min(3.0, active_clusters[cat])
        for cname, chits in active_clusters.items():
            if cname in vibes:
                score += 1.1 + 0.25 * min(3.0, chits)

        # Tier 3: Genre baseline fit so even abstract beats pick a natural prop
        if cat in genre_cats:
            rank_bonus = (len(genre_cats) - genre_cats.index(cat)) * 0.35
            score += 0.65 + rank_bonus

        # Mild boost for user/AI-created custom vectors so new creations get actively reused!
        if item.get("source") == "ai_generated":
            score += 0.55

        # Strong rotation penalties so the same icon never repeats within a video or dominates a batch
        if vid in used_vid:
            score -= 6.5
        prev_round_uses = int(round_counts.get(vid, 0))
        if prev_round_uses > 0:
            score -= min(5.0, prev_round_uses * 1.85)

        # Deterministic tie-breaking jitter based on seed_index + item index for rich variety
        tie = ((idx * 37 + seed_index * 17) % 19) / 100.0
        scored.append((score + tie, item))

    scored.sort(key=lambda pair: pair[0], reverse=True)
    best_score, best_item = scored[0]
    return {
        **best_item,
        "match_score": round(best_score, 2),
    }


def increment_vector_usage(vector_id: str, vault_root: Path | None = None) -> None:
    """Increment persistent usage counter for a vault vector."""
    root = get_vector_vault_dir(vault_root)
    cat_path = root / "catalog.json"
    if not cat_path.is_file():
        return
    try:
        catalog = json.loads(cat_path.read_text(encoding="utf-8"))
        changed = False
        for item in catalog:
            if item.get("id") == vector_id:
                item["usage_count"] = int(item.get("usage_count") or 0) + 1
                changed = True
                break
        if changed:
            cat_path.write_text(json.dumps(catalog, indent=2, ensure_ascii=False), encoding="utf-8")
    except Exception:  # noqa: BLE001
        pass


def delete_vault_vector(vector_id: str, vault_root: Path | None = None) -> bool:
    """Delete a saved vector from the vault catalog & disk (allows deleting AI vectors or unwanted icons)."""
    root = get_vector_vault_dir(vault_root)
    cat_path = root / "catalog.json"
    if not cat_path.is_file():
        return False
    catalog = json.loads(cat_path.read_text(encoding="utf-8"))
    kept = []
    removed = False
    for item in catalog:
        if item.get("id") == vector_id:
            removed = True
            p = Path(str(item.get("svg_path") or ""))
            p.unlink(missing_ok=True)
        else:
            kept.append(item)
    if removed:
        cat_path.write_text(json.dumps(kept, indent=2, ensure_ascii=False), encoding="utf-8")
    return removed


def validate_svg_renderable(svg_text: str) -> tuple[bool, float]:
    """Verify an SVG parses cleanly and draws meaningful non-transparent coverage (5%..95%)."""
    if "<svg" not in (svg_text or "").lower():
        return False, 0.0
    img = rasterize_svg_to_rgba(svg_text, size_px=128)
    arr = np.asarray(img)
    cov = float(np.mean(arr[:, :, 3] > 30))
    return (0.04 <= cov <= 0.96), round(cov, 4)


def save_custom_vector_to_vault(
    *,
    name: str,
    svg_text: str,
    category: str = "idea_insight",
    broad_themes: list[str] | None = None,
    mood_vibes: list[str] | None = None,
    default_motion: str = "float_bob",
    source: str = "ai_generated",
    vault_root: Path | None = None,
) -> dict[str, Any]:
    """Validate and permanently save a new palette-tokenized SVG vector into the Shared Vector Vault."""
    ok, cov = validate_svg_renderable(svg_text)
    if not ok:
        raise ValueError(f"SVG failed renderability check (coverage={cov:.3f}).")

    root = get_vector_vault_dir(vault_root)
    catalog = ensure_vector_vault_seeded(root)
    slug = re.sub(r"[^a-z0-9]+", "_", name.strip().lower()).strip("_")[:32] or "custom_vector"
    existing_ids = {str(item["id"]) for item in catalog}
    vid = slug
    n = 2
    while vid in existing_ids:
        vid = f"{slug}_{n}"
        n += 1

    svg_file = root / "svgs" / f"{vid}.svg"
    svg_file.write_text(svg_text.strip(), encoding="utf-8")

    rec: dict[str, Any] = {
        "id": vid,
        "name": name.strip()[:48],
        "category": category.strip().lower() or "idea_insight",
        "default_motion": default_motion.strip().lower() or "float_bob",
        "broad_themes": [str(t).strip().lower() for t in (broad_themes or [name.lower()]) if str(t).strip()][:24],
        "mood_vibes": [str(v).strip().lower() for v in (mood_vibes or [category]) if str(v).strip()][:8],
        "source": source,
        "svg_path": str(svg_file),
        "usage_count": 0,
        "created_at": datetime.now(UTC).isoformat(),
    }
    catalog.append(rec)
    (root / "catalog.json").write_text(json.dumps(catalog, indent=2, ensure_ascii=False), encoding="utf-8")
    return rec


def generate_and_save_ai_vector(
    concept_prompt: str,
    *,
    category_hint: str = "idea_insight",
    vault_root: Path | None = None,
) -> dict[str, Any]:
    """Use Gemini Flash (~₹0.01) to create a clean, palette-tokenized 256x256 SVG and save it permanently."""
    from app.config import get_settings

    settings = get_settings()
    api_key = (settings.gemini_api_key or "").strip()
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY is not configured for AI vector creation.")

    from google import genai
    from google.genai import types

    client = genai.Client(api_key=api_key)
    prompt = (
        f"Create ONE clean, bold, colorful flat-vector motion-graphics icon in valid SVG format for:\n"
        f"SUBJECT: {concept_prompt.strip()}\n"
        f"CATEGORY HINT: {category_hint}\n\n"
        "STRICT SVG RULES:\n"
        '1. Must use exact `viewBox="0 0 256 256"` and center all shapes inside x=24..232, y=24..232.\n'
        "2. Use ONLY these 5 color tokens so our studio recolors it to any palette automatically:\n"
        "   `#PRIMARY#`, `#SECONDARY#`, `#ACCENT#`, `#SURFACE#`, `#INK#` (no gradients/defs/text/image).\n"
        "3. Use bold geometry (path, circle, ellipse, rect, polygon, line) with crisp `#INK#` strokes\n"
        '   (`stroke-width="7"` or `"8"`) and 4-12 clean layered shapes.\n'
        "4. Return STRICT JSON ONLY:\n"
        "{\n"
        '  "name": "Short 2-3 Word Icon Name",\n'
        '  "category": "celebration|communication|idea_insight|money_growth|mobility_auto|tech_ai|'
        'travel_lifestyle|trust_authority|time_urgency|warning_hook|energy_speed|story_emotion",\n'
        '  "default_motion": "float_bob|ring_wiggle|glow_pulse|rubber_pop|pendulum_swing|'
        'orbit_drift|stamp_slam|slide_peek|bounce_drop|tilt_3d",\n'
        '  "broad_themes": ["12-16 loose everyday situations, synonyms, or vibes"],\n'
        '  "mood_vibes": ["2-4 broad moods"],\n'
        '  "svg": "<svg viewBox=\\"0 0 256 256\\">...</svg>"\n'
        "}"
    )

    from app.core.cost_tracker import get_billing_settings, record_generate_content_usage

    billing_cfg = get_billing_settings()
    cfg_kwargs: dict[str, Any] = {
        "response_mime_type": "application/json",
        "temperature": 0.4,
    }
    if billing_cfg.service_tier == "flex":
        cfg_kwargs["service_tier"] = "flex"
    fast_model = settings.gemini_model_fast or "gemini-3.8-flash"
    resp = client.models.generate_content(
        model=fast_model,
        contents=prompt,
        config=types.GenerateContentConfig(**cfg_kwargs),
    )
    raw_txt = (resp.text or "").strip()

    record_generate_content_usage(
        resp,
        model=fast_model,
        stage="vector_vault",
        prompt_chars=len(prompt),
        output_chars=len(raw_txt),
        service_tier=billing_cfg.service_tier,
        note=f"SVG generation ({concept_prompt[:40]})",
    )
    data = json.loads(raw_txt)
    svg_str = str(data.get("svg") or "").strip()
    m_svg = re.search(r"<svg[\s\S]*?</svg>", svg_str, re.IGNORECASE)
    if not m_svg:
        raise ValueError("Gemini did not return a valid <svg>...</svg> block.")

    return save_custom_vector_to_vault(
        name=str(data.get("name") or concept_prompt[:32]),
        svg_text=m_svg.group(0),
        category=str(data.get("category") or category_hint),
        broad_themes=list(data.get("broad_themes") or [concept_prompt.lower()]),
        mood_vibes=list(data.get("mood_vibes") or [category_hint]),
        default_motion=str(data.get("default_motion") or "float_bob"),
        source="ai_generated",
        vault_root=vault_root,
    )
