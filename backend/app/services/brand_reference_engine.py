"""Brand & Product Reference Image Researcher + Permanent Source-Folder Cache.

Automatically detects real-world brands, vehicles, and products (e.g., "VinFast VF7", "Hyundai Verna",
"iPhone 16") mentioned in B-roll prompts or video context, researches clean official/press reference
photographs (Wikimedia Commons -> Wikipedia PageImages -> Gemini Google-Search grounding), verifies
the downloaded image with Pillow (+ optional Gemini Vision), and saves it permanently inside:
    `<working_folder>/_ai_brand_references/` (and mirrors to `<broll_folder>/_ai_brand_references/`).

Users can also drop their own official product/car photos directly into `_ai_brand_references/` and
the engine will automatically discover and use them to condition Gemini AI image & video generation!
"""

from __future__ import annotations

import io
import json
import logging
import re
import shutil
import threading
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx
from PIL import Image

from app.config import get_settings

logger = logging.getLogger(__name__)

BRAND_REFERENCES_SUBDIR = "_ai_brand_references"
BRAND_REFERENCES_INDEX = "brand_references_index.json"
_BRAND_INDEX_LOCK = threading.Lock()

_IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp"}

_HTTP_HEADERS = {
    "User-Agent": "AIVideoStudio/1.0 (https://github.com/ai-video-studio; reference-image-cache) httpx/0.27",
    "Accept": "application/json, image/*;q=0.9, */*;q=0.5",
}

# Known real-world automotive & consumer brands mapped to canonical display name + category
_KNOWN_BRANDS: dict[str, tuple[str, str]] = {
    "vinfast": ("VinFast", "automotive"),
    "hyundai": ("Hyundai", "automotive"),
    "tata": ("Tata Motors", "automotive"),
    "mahindra": ("Mahindra", "automotive"),
    "maruti": ("Maruti Suzuki", "automotive"),
    "suzuki": ("Suzuki", "automotive"),
    "kia": ("Kia", "automotive"),
    "mg": ("MG Motor", "automotive"),
    "byd": ("BYD", "automotive"),
    "tesla": ("Tesla", "automotive"),
    "toyota": ("Toyota", "automotive"),
    "honda": ("Honda", "automotive"),
    "bmw": ("BMW", "automotive"),
    "mercedes": ("Mercedes-Benz", "automotive"),
    "audi": ("Audi", "automotive"),
    "volvo": ("Volvo", "automotive"),
    "skoda": ("Skoda", "automotive"),
    "volkswagen": ("Volkswagen", "automotive"),
    "porsche": ("Porsche", "automotive"),
    "nissan": ("Nissan", "automotive"),
    "renault": ("Renault", "automotive"),
    "jeep": ("Jeep", "automotive"),
    "ford": ("Ford", "automotive"),
    "lexus": ("Lexus", "automotive"),
    "royalenfield": ("Royal Enfield", "automotive"),
    "ather": ("Ather Energy", "automotive"),
    "iphone": ("Apple iPhone", "tech"),
    "macbook": ("Apple MacBook", "tech"),
    "ipad": ("Apple iPad", "tech"),
    "samsung": ("Samsung Galaxy", "tech"),
    "oneplus": ("OnePlus", "tech"),
    "sony": ("Sony", "tech"),
    "canon": ("Canon", "tech"),
    "nikon": ("Nikon", "tech"),
    "dji": ("DJI", "tech"),
    "dyson": ("Dyson", "product"),
    "rolex": ("Rolex", "product"),
}

# Model tokens paired with their parent brand so "VF7" or "Verna" automatically binds the full brand+model!
_MODEL_TO_BRAND: dict[str, tuple[str, str]] = {
    "vf3": ("VinFast", "VF 3"),
    "vf5": ("VinFast", "VF 5"),
    "vf6": ("VinFast", "VF 6"),
    "vf7": ("VinFast", "VF 7"),
    "vf8": ("VinFast", "VF 8"),
    "vf9": ("VinFast", "VF 9"),
    "vfe34": ("VinFast", "VF e34"),
    "verna": ("Hyundai", "Verna"),
    "creta": ("Hyundai", "Creta"),
    "ioniq": ("Hyundai", "IONIQ 5"),
    "venue": ("Hyundai", "Venue"),
    "nexon": ("Tata", "Nexon EV"),
    "harrier": ("Tata", "Harrier"),
    "safari": ("Tata", "Safari"),
    "curvv": ("Tata", "Curvv EV"),
    "punch": ("Tata", "Punch EV"),
    "xuv700": ("Mahindra", "XUV700"),
    "xev9e": ("Mahindra", "XEV 9e"),
    "be6": ("Mahindra", "BE 6"),
    "thar": ("Mahindra", "Thar"),
    "scorpio": ("Mahindra", "Scorpio-N"),
    "seltos": ("Kia", "Seltos"),
    "ev6": ("Kia", "EV6"),
    "sonet": ("Kia", "Sonet"),
    "windsor": ("MG", "Windsor EV"),
    "comet": ("MG", "Comet EV"),
    "atto3": ("BYD", "Atto 3"),
    "fortuner": ("Toyota", "Fortuner"),
    "innova": ("Toyota", "Innova Hycross"),
}

_INTERIOR_CUES = (
    "interior",
    "dashboard",
    "touchscreen",
    "infotainment",
    "steering",
    "cabin",
    "cockpit",
    "seat",
    "seats",
    "ac vent",
    "climate control",
    "voice control",
    "voice command",
    "screen",
    "display",
)

_VEHICLE_PROMPT_CUES = (
    "car",
    "suv",
    "sedan",
    "scooter",
    "two-wheeler",
    "two wheeler",
    "motorbike",
    "motorcycle",
    "bike",
    "ebike",
    "e-bike",
    "ev",
    "electric vehicle",
    "vehicle",
    "highway",
    "driving",
    "riding",
    "road",
    "showroom",
    "factory",
    "manufacturing",
    "headlight",
    "headlights",
    "grille",
    "logo",
    "emblem",
    "adas",
    "window",
    "windows",
    "dashboard",
    "touchscreen",
    "infotainment",
    "steering",
    "cabin",
    "interior",
    "exterior",
    "parking",
    "charging",
)


@dataclass(frozen=True)
class BrandEntityQuery:
    brand_name: str  # e.g. "VinFast" or "Skandaa"
    model_name: str  # e.g. "VF 7" or ""
    category: str  # automotive | tech | product
    angle: str  # exterior | interior | product
    display_name: str  # e.g. "VinFast VF 7 SUV" or "Skandaa electric two-wheeler"
    slug: str  # e.g. "vinfast_vf_7_exterior" or "skandaa_exterior"
    search_queries: tuple[str, ...]


@dataclass(frozen=True)
class BrandReferenceAsset:
    entity_name: str
    brand_slug: str
    angle: str
    image_path: Path
    source_url: str
    from_cache: bool
    logo_image_path: Path | None = None
    visual_description: str = ""


def _slugify(txt: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", (txt or "").lower()).strip("_")


def detect_brand_product_entity(
    prompt: str,
    *,
    keywords: str = "",
    video_title: str = "",
    transcript_context: str = "",
) -> BrandEntityQuery | None:
    """Detect whether a B-roll prompt refers to a specific real-world brand/vehicle/product.

    Even when the B-roll prompt only says generic words like "electric SUV on highway" or
    "car dashboard touchscreen", if `video_title` or `transcript_context` names a specific brand
    (e.g. "VinFast"), this automatically binds the brand so AI images/videos show the real brand & logo!
    """
    prompt_blob = f"{prompt or ''} {keywords or ''}".strip()
    prompt_low = prompt_blob.lower()
    if not prompt_low:
        return None

    context_blob = f"{prompt_blob} {video_title or ''} {transcript_context or ''}".strip()
    context_low = context_blob.lower()

    # Check if prompt is depicting a vehicle or interior/exterior scene
    prompt_is_vehicle = any(
        re.search(rf"\b{re.escape(c)}\b", prompt_low) if len(c) <= 3 else (c in prompt_low)
        for c in _VEHICLE_PROMPT_CUES
    )
    is_interior = any(c in prompt_low for c in _INTERIOR_CUES)

    found_brand = ""
    found_model = ""
    found_cat = "product"

    # 1. Check explicit model names first (e.g. "VF 7", "VF7", "Verna", "Nexon")
    compact_prompt = re.sub(r"[^a-z0-9]+", "", prompt_low)
    compact_ctx = re.sub(r"[^a-z0-9]+", "", context_low)
    for m_key, (b_disp, m_disp) in _MODEL_TO_BRAND.items():
        if re.search(rf"\b{re.escape(m_key)}\b", prompt_low) or m_key in compact_prompt:
            found_brand, found_model, found_cat = b_disp, m_disp, "automotive"
            break

    # 2. Check explicit brand names directly in prompt/keywords
    if not found_brand:
        for b_key, (b_disp, b_cat) in _KNOWN_BRANDS.items():
            if len(b_key) <= 2:
                hit = bool(re.search(rf"\b{re.escape(b_key)}\b", prompt_low))
            else:
                hit = b_key in prompt_low or b_key in compact_prompt
            if hit:
                found_brand, found_cat = b_disp, b_cat
                break

    # 3. If prompt depicts a vehicle/product generically, inherit brand/model from video title or transcript!
    if not found_brand and prompt_is_vehicle:
        for m_key, (b_disp, m_disp) in _MODEL_TO_BRAND.items():
            if re.search(rf"\b{re.escape(m_key)}\b", context_low) or (len(m_key) >= 4 and m_key in compact_ctx):
                found_brand, found_model, found_cat = b_disp, m_disp, "automotive"
                break
        if not found_brand:
            for b_key, (b_disp, b_cat) in _KNOWN_BRANDS.items():
                if b_cat != "automotive":
                    continue
                if len(b_key) <= 2:
                    hit = bool(re.search(rf"\b{re.escape(b_key)}\b", context_low))
                else:
                    hit = b_key in context_low
                if hit:
                    found_brand, found_cat = b_disp, b_cat
                    break

    # Also check if a model name appears in context for the already-found brand (e.g. brand="VinFast", model="VF 7")
    if found_brand and not found_model and found_cat == "automotive":
        for m_key, (b_disp, m_disp) in _MODEL_TO_BRAND.items():
            if b_disp.lower() == found_brand.lower() and (
                re.search(rf"\b{re.escape(m_key)}\b", context_low) or m_key in compact_ctx
            ):
                found_model = m_disp
                break

    if not found_brand:
        return None

    # Do not force an automotive exterior reference onto a completely non-vehicle prompt (e.g. "happy family smiling")
    if found_cat == "automotive" and not prompt_is_vehicle and found_brand.lower() not in prompt_low:
        return None

    if found_cat == "automotive":
        angle = "interior" if is_interior else "exterior"
        base_name = f"{found_brand} {found_model}".strip()
        display_name = f"{base_name} interior dashboard" if angle == "interior" else f"{base_name} electric SUV car"
        slug = _slugify(f"{base_name}_{angle}")
        if angle == "interior":
            queries = (
                f"{base_name} interior dashboard",
                f"{found_brand} interior dashboard steering wheel",
                f"{base_name} interior",
                f"{found_brand} VF 8 interior",
            )
        else:
            if found_brand == "VinFast" and not found_model:
                queries = (
                    "VinFast VF 7 front",
                    "VinFast VF 8 front",
                    "VinFast VF 6",
                    "VinFast electric SUV",
                )
            else:
                queries = (
                    f"{base_name} front view",
                    f"{base_name} SUV",
                    f"{found_brand} car",
                )
    else:
        angle = "product"
        base_name = f"{found_brand} {found_model}".strip()
        display_name = base_name
        slug = _slugify(f"{base_name}_product")
        queries = (f"{base_name} official photo", base_name)

    return BrandEntityQuery(
        brand_name=found_brand,
        model_name=found_model,
        category=found_cat,
        angle=angle,
        display_name=display_name,
        slug=slug,
        search_queries=tuple(dict.fromkeys(q.strip() for q in queries if q.strip())),
    )


def resolve_brand_reference_dirs(
    working_folder: Path | None = None,
    broll_folder: Path | None = None,
    cache_dir: Path | None = None,
) -> tuple[Path | None, list[Path]]:
    """Return `(primary_save_dir, all_search_dirs)` prioritizing `<working_folder>/_ai_brand_references/`."""
    search_dirs: list[Path] = []
    seen: set[str] = set()
    for base in (working_folder, broll_folder, cache_dir):
        if base is None:
            continue
        ref_d = base.resolve() / BRAND_REFERENCES_SUBDIR
        key = str(ref_d).lower()
        if key not in seen:
            seen.add(key)
            search_dirs.append(ref_d)
    primary = search_dirs[0] if search_dirs else None
    return primary, search_dirs


def _load_brand_index_locked(ref_dir: Path) -> list[dict[str, Any]]:
    idx_f = ref_dir / BRAND_REFERENCES_INDEX
    if not idx_f.is_file():
        return []
    try:
        data = json.loads(idx_f.read_text(encoding="utf-8"))
        if isinstance(data, dict) and isinstance(data.get("references"), list):
            return [x for x in data["references"] if isinstance(x, dict)]
    except Exception:  # noqa: BLE001
        pass
    return []


def _write_brand_index_locked(ref_dir: Path, items: list[dict[str, Any]]) -> None:
    ref_dir.mkdir(parents=True, exist_ok=True)
    idx_f = ref_dir / BRAND_REFERENCES_INDEX
    payload = {
        "schema_version": "1.0",
        "references_dir": str(ref_dir),
        "updated_at": datetime.now(UTC).isoformat(),
        "total_references": len(items),
        "references": items,
    }
    idx_f.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def _is_valid_image_file(path: Path, *, allow_small_logo: bool = False) -> bool:
    min_bytes = 256 if allow_small_logo else 2048
    min_w, min_h = (64, 40) if allow_small_logo else (200, 150)
    if not path.is_file() or path.stat().st_size < min_bytes:
        return False
    try:
        with Image.open(path) as im:
            w, h = im.size
            return w >= min_w and h >= min_h
    except Exception:  # noqa: BLE001
        return False


def find_cached_brand_reference(
    entity: BrandEntityQuery,
    search_dirs: list[Path],
) -> BrandReferenceAsset | None:
    """Look up a previously saved OR user-dropped brand reference image in `_ai_brand_references/`."""
    brand_tok = _slugify(entity.brand_name).split("_")[0]
    model_tok = _slugify(entity.model_name)

    with _BRAND_INDEX_LOCK:
        # Pass 1: exact indexed match (same slug + angle)
        for ref_dir in search_dirs:
            if not ref_dir.is_dir():
                continue
            entries = _load_brand_index_locked(ref_dir)
            for it in entries:
                if str(it.get("slug") or "") == entity.slug:
                    fp = ref_dir / str(it.get("image_file") or "")
                    if _is_valid_image_file(fp):
                        return BrandReferenceAsset(
                            entity_name=str(it.get("entity_name") or entity.display_name),
                            brand_slug=entity.slug,
                            angle=entity.angle,
                            image_path=fp,
                            source_url=str(it.get("source_url") or ""),
                            from_cache=True,
                        )

        # Pass 2: manual drop-in image files in `_ai_brand_references/` (e.g. `vinfast_vf7.jpg`)
        for ref_dir in search_dirs:
            if not ref_dir.is_dir():
                continue
            best_drop: tuple[int, Path] | None = None
            for fp in sorted(ref_dir.iterdir()):
                if not fp.is_file() or fp.suffix.lower() not in _IMAGE_EXTS:
                    continue
                stem_low = fp.stem.lower()
                if brand_tok not in stem_low:
                    continue
                if not _is_valid_image_file(fp):
                    continue
                sc = 10
                if entity.angle in stem_low:
                    sc += 8
                elif entity.angle == "interior" and "exterior" in stem_low:
                    sc -= 5
                elif entity.angle == "exterior" and "interior" in stem_low:
                    sc -= 5
                if model_tok and model_tok in _slugify(stem_low):
                    sc += 6
                if best_drop is None or sc > best_drop[0]:
                    best_drop = (sc, fp)
            if best_drop is not None and best_drop[0] >= 8:
                return BrandReferenceAsset(
                    entity_name=entity.display_name,
                    brand_slug=entity.slug,
                    angle=entity.angle,
                    image_path=best_drop[1],
                    source_url="local_reference_folder",
                    from_cache=True,
                )

        # Pass 3: indexed match for same brand & same angle (even if model differs slightly)
        for ref_dir in search_dirs:
            if not ref_dir.is_dir():
                continue
            for it in _load_brand_index_locked(ref_dir):
                if (
                    str(it.get("brand_name") or "").lower() == entity.brand_name.lower()
                    and str(it.get("angle") or "") == entity.angle
                ):
                    fp = ref_dir / str(it.get("image_file") or "")
                    if _is_valid_image_file(fp):
                        return BrandReferenceAsset(
                            entity_name=str(it.get("entity_name") or entity.display_name),
                            brand_slug=entity.slug,
                            angle=entity.angle,
                            image_path=fp,
                            source_url=str(it.get("source_url") or ""),
                            from_cache=True,
                        )
    return None


def _search_wikimedia_commons_images(query: str, *, limit: int = 8) -> list[tuple[str, str]]:
    """Query Wikimedia Commons (free, high-res real photos, zero watermarks) returning `[(url, title)]`."""
    try:
        resp = httpx.get(
            "https://commons.wikimedia.org/w/api.php",
            params={
                "action": "query",
                "generator": "search",
                "gsrnamespace": 6,  # File: namespace
                "gsrsearch": query,
                "gsrlimit": limit,
                "prop": "imageinfo",
                "iiprop": "url|size|mime",
                "iiurlwidth": 1280,
                "format": "json",
            },
            headers=_HTTP_HEADERS,
            timeout=12.0,
        )
        resp.raise_for_status()
        pages = (resp.json().get("query") or {}).get("pages") or {}
    except Exception as exc:  # noqa: BLE001
        logger.debug("Wikimedia Commons search failed for '%s': %s", query, exc)
        return []

    scored: list[tuple[int, str, str]] = []
    q_tokens = [t for t in re.split(r"[^a-z0-9]+", query.lower()) if len(t) >= 2]
    for page in pages.values():
        title = str(page.get("title") or "")
        title_low = title.lower()
        # Reject logos-only SVGs, maps, diagrams, flags, and tiny icons
        if any(bad in title_low for bad in (".svg", "logo_only", "wordmark", "map", "chart", "diagram", "flag")):
            continue
        infos = page.get("imageinfo") or []
        if not infos:
            continue
        ii = infos[0]
        mime = str(ii.get("mime") or "").lower()
        if mime not in ("image/jpeg", "image/png", "image/webp"):
            continue
        w = int(ii.get("width") or 0)
        h = int(ii.get("height") or 0)
        if w < 500 or h < 320:
            continue
        ratio = w / float(max(1, h))
        if ratio < 0.55 or ratio > 2.6:
            continue
        url = str(ii.get("thumburl") or ii.get("url") or "").strip()
        if not url.startswith("http"):
            continue
        score = sum(3 for t in q_tokens if t in title_low)
        if any(good in title_low for good in ("front", "3/4", "exterior", "suv", "ev", "show", "auto")):
            score += 3
        if "rear" in title_low and "front" in query.lower():
            score -= 3
        scored.append((score, url, title))

    scored.sort(key=lambda x: x[0], reverse=True)
    return [(u, t) for _, u, t in scored]


def _search_wikipedia_lead_images(query: str) -> list[tuple[str, str]]:
    """Query English Wikipedia search + lead PageImages for official/press vehicle photos."""
    try:
        resp = httpx.get(
            "https://en.wikipedia.org/w/api.php",
            params={
                "action": "query",
                "generator": "search",
                "gsrsearch": query,
                "gsrlimit": 4,
                "prop": "pageimages",
                "pithumbsize": 1280,
                "format": "json",
            },
            headers=_HTTP_HEADERS,
            timeout=10.0,
        )
        resp.raise_for_status()
        pages = (resp.json().get("query") or {}).get("pages") or {}
    except Exception:  # noqa: BLE001
        return []

    out: list[tuple[str, str]] = []
    for page in pages.values():
        thumb = page.get("thumbnail") or {}
        src = str(thumb.get("source") or "").strip()
        title = str(page.get("title") or "")
        if src.startswith("http") and ".svg" not in src.lower():
            out.append((src, f"Wikipedia:{title}"))
    return out


def _search_gemini_grounded_image_urls(entity: BrandEntityQuery) -> list[tuple[str, str]]:
    """Fallback: ask Gemini with Google Search grounding for direct Wikimedia/press image URLs."""
    settings = get_settings()
    api_key = settings.gemini_api_key
    if not api_key or api_key == "your_gemini_api_key_here" or settings.ai_provider.lower() == "mock":
        return []
    try:
        from google import genai
        from google.genai import types

        client = genai.Client(api_key=api_key)
        prompt = (
            f"Find 3 direct high-resolution JPEG/PNG image URLs showing a real {entity.display_name} "
            f"(with clear brand design/logo, no stock watermarks). Prefer upload.wikimedia.org or official "
            f"pressroom URLs. Return ONLY the raw URLs, one per line."
        )
        from app.core.cost_tracker import get_billing_settings

        billing_cfg = get_billing_settings()
        cfg_kw: dict[str, Any] = {
            "tools": [types.Tool(google_search=types.GoogleSearch())],
            "temperature": 0.1,
        }
        if billing_cfg.service_tier == "flex":
            cfg_kw["service_tier"] = "flex"
        resp = client.models.generate_content(
            model=settings.gemini_model_fast or "gemini-3.8-flash",
            contents=prompt,
            config=types.GenerateContentConfig(**cfg_kw),
        )
        text = getattr(resp, "text", "") or ""
        urls = re.findall(r"https?://[^\s<>\"'()]+?\.(?:jpg|jpeg|png|webp)(?:\?[^\s<>\"'()]*)?", text, re.IGNORECASE)
        return [(u, f"GeminiSearch:{entity.display_name}") for u in dict.fromkeys(urls)][:4]
    except Exception as exc:  # noqa: BLE001
        logger.debug("Gemini grounded reference image search skipped: %s", exc)
        return []


def _download_and_validate_reference_jpeg(url: str) -> bytes | None:
    """Download a candidate URL, validate it is a clean high-res photo, and normalize to RGB JPEG (<=1280px)."""
    try:
        resp = httpx.get(url, headers=_HTTP_HEADERS, timeout=15.0, follow_redirects=True)
        resp.raise_for_status()
        ctype = (resp.headers.get("content-type") or "").lower()
        if "html" in ctype or "svg" in ctype or "xml" in ctype:
            return None
        raw = resp.content
        if len(raw) < 4096 or len(raw) > 18 * 1024 * 1024:
            return None
        with Image.open(io.BytesIO(raw)) as im:
            im.load()
            w, h = im.size
            if w < 400 or h < 240:
                return None
            ratio = w / float(max(1, h))
            if ratio < 0.45 or ratio > 2.8:
                return None
            rgb = im.convert("RGB")
            max_side = 1280
            if max(w, h) > max_side:
                scale = max_side / float(max(w, h))
                rgb = rgb.resize((max(2, int(w * scale)), max(2, int(h * scale))), Image.Resampling.LANCZOS)
            buf = io.BytesIO()
            rgb.save(buf, format="JPEG", quality=92, optimize=True)
            return buf.getvalue()
    except Exception:  # noqa: BLE001
        return None


def _verify_reference_photo_with_vision(jpeg_bytes: bytes, entity: BrandEntityQuery) -> bool:
    """Optional fast Gemini Vision sanity check ensuring the downloaded photo matches the requested brand/angle."""
    settings = get_settings()
    api_key = settings.gemini_api_key
    if not api_key or api_key == "your_gemini_api_key_here" or settings.ai_provider.lower() == "mock":
        return True
    try:
        from google import genai
        from google.genai import types

        client = genai.Client(api_key=api_key)
        check_prompt = (
            f"Does this photograph clearly show a real {entity.display_name} "
            f"(matching brand '{entity.brand_name}', angle '{entity.angle}') "
            "with NO large diagonal stock watermarks? Reply strictly YES or NO."
        )
        from app.core.cost_tracker import get_billing_settings

        billing_cfg = get_billing_settings()
        cfg_kw2: dict[str, Any] = {"temperature": 0.0, "max_output_tokens": 16}
        if billing_cfg.service_tier == "flex":
            cfg_kw2["service_tier"] = "flex"
        resp = client.models.generate_content(
            model=settings.gemini_model_fast or "gemini-3.8-flash",
            contents=[types.Part.from_bytes(data=jpeg_bytes, mime_type="image/jpeg"), check_prompt],
            config=types.GenerateContentConfig(**cfg_kw2),
        )
        ans = (getattr(resp, "text", "") or "").strip().upper()
        if "NO" in ans and "YES" not in ans:
            return False
        return True
    except Exception:  # noqa: BLE001
        return True


def save_brand_reference_to_folders(
    entity: BrandEntityQuery,
    jpeg_bytes: bytes,
    source_url: str,
    *,
    primary_dir: Path,
    mirror_dirs: list[Path] | None = None,
) -> BrandReferenceAsset:
    """Persist verified brand reference photo + metadata permanently into `<working_folder>/_ai_brand_references/`."""
    fname = f"{entity.slug}.jpg"
    now_iso = datetime.now(UTC).isoformat()
    entry = {
        "slug": entity.slug,
        "brand_name": entity.brand_name,
        "model_name": entity.model_name,
        "entity_name": entity.display_name,
        "category": entity.category,
        "angle": entity.angle,
        "image_file": fname,
        "source_url": source_url,
        "created_at": now_iso,
        "last_used_at": now_iso,
    }
    with _BRAND_INDEX_LOCK:
        primary_dir.mkdir(parents=True, exist_ok=True)
        out_path = primary_dir / fname
        out_path.write_bytes(jpeg_bytes)
        items = [it for it in _load_brand_index_locked(primary_dir) if it.get("slug") != entity.slug]
        items.append(entry)
        _write_brand_index_locked(primary_dir, items)

        for mdir in mirror_dirs or []:
            if mdir.resolve() == primary_dir.resolve():
                continue
            try:
                mdir.mkdir(parents=True, exist_ok=True)
                shutil.copy2(out_path, mdir / fname)
                m_items = [it for it in _load_brand_index_locked(mdir) if it.get("slug") != entity.slug]
                m_items.append(entry)
                _write_brand_index_locked(mdir, m_items)
            except Exception:  # noqa: BLE001
                pass

    return BrandReferenceAsset(
        entity_name=entity.display_name,
        brand_slug=entity.slug,
        angle=entity.angle,
        image_path=out_path,
        source_url=source_url,
        from_cache=False,
    )


def ensure_brand_references_folder(working_folder: Path | None) -> Path | None:
    """Ensure `<working_folder>/_ai_brand_references/` exists with a drop-in guide for vehicle + logo photos."""
    if working_folder is None:
        return None
    wf = Path(working_folder)
    if not wf.is_dir():
        return None
    ref_dir = wf.resolve() / BRAND_REFERENCES_SUBDIR
    ref_dir.mkdir(parents=True, exist_ok=True)
    readme = ref_dir / "README_PUT_VEHICLE_AND_LOGO_IMAGES_HERE.txt"
    if not readme.is_file():
        readme.write_text(
            "Drop your official vehicle/product photos AND brand logo images (.jpg, .png, .webp) in this folder!\n"
            "Examples:\n"
            "  - skandaa_logo.png          (brand logo / emblem)\n"
            "  - skandaa_scooter_front.jpg (product / vehicle photo)\n"
            "  - skandaa_showroom.jpg      (showroom / interior photo)\n\n"
            "AI Video Studio automatically scans & understands every image here using AI Vision and feeds BOTH\n"
            "your exact vehicle photo + your exact logo into AI Image & Moving AI Video B-roll generation.\n",
            encoding="utf-8",
        )
    return ref_dir


def _analyze_local_reference_image_with_vision(
    image_path: Path,
    *,
    company_name: str = "",
    business_vertical: str = "",
    allow_vision: bool = True,
) -> dict[str, Any]:
    """Understand a user-supplied vehicle/product/logo reference image via Gemini Vision (or filename heuristic)."""
    stem_low = image_path.stem.lower()
    if any(k in stem_low for k in ("logo", "emblem", "badge", "wordmark", "icon", "mark")):
        heur_role = "logo"
    elif any(k in stem_low for k in ("interior", "dashboard", "cabin", "screen", "handlebar", "cockpit")):
        heur_role = "vehicle_interior"
    elif any(k in stem_low for k in ("showroom", "factory", "store", "shop", "office")):
        heur_role = "showroom"
    elif any(k in stem_low for k in ("car", "suv", "scooter", "bike", "ev", "vehicle", "front", "side", "exterior")):
        heur_role = "vehicle_exterior"
    else:
        heur_role = "product"

    default_tokens = [
        t for t in re.split(r"[^a-z0-9]+", f"{stem_low} {company_name} {business_vertical}".lower()) if len(t) >= 2
    ]
    fallback = {
        "asset_role": heur_role,
        "brand_name": company_name.strip() or "",
        "subject_name": f"{company_name} {image_path.stem.replace('_', ' ')}".strip()[:80],
        "visual_description": (
            f"Authentic local reference photo of {company_name or image_path.stem} "
            f"({heur_role.replace('_', ' ')})."
        ),
        "tags": sorted(set(default_tokens))[:14],
        "analyzed_with_vision": False,
    }
    if not allow_vision:
        return fallback

    settings = get_settings()
    api_key = settings.gemini_api_key
    if not api_key or api_key == "your_gemini_api_key_here" or settings.ai_provider.lower() == "mock":
        return fallback

    try:
        from google import genai
        from google.genai import types

        with Image.open(image_path) as im:
            rgb = im.convert("RGB")
            rgb.thumbnail((960, 960), Image.Resampling.LANCZOS)
            buf = io.BytesIO()
            rgb.save(buf, format="JPEG", quality=88)
            img_bytes = buf.getvalue()

        client = genai.Client(api_key=api_key)
        ctx_hint = (
            f"Company/Brand: '{company_name}'. Business vertical: '{business_vertical}'."
            if (company_name or business_vertical)
            else ""
        )
        v_prompt = (
            f"Analyze this local brand reference image (filename: '{image_path.name}'). {ctx_hint} "
            "Return STRICT JSON with keys:\n"
            '- "asset_role": one of "logo", "vehicle_exterior", "vehicle_interior", "showroom", "product", "other"\n'
            '- "brand_name": exact brand name visible or given\n'
            '- "subject_name": concise 3-7 word subject title '
            '(e.g. "Skandaa Electric Scooter Front View" or "Skandaa Brand Logo")\n'
            '- "visual_description": 2 crisp sentences describing exact shape, headlights/grille/frame, '
            'paint colors, and logo/badge appearance so an image generator can reproduce it faithfully\n'
            '- "tags": list of 6-12 lowercase descriptive keywords\n'
            "Return ONLY valid JSON."
        )
        from app.core.cost_tracker import get_billing_settings, record_generate_content_usage

        billing_cfg = get_billing_settings()
        cfg_kwargs: dict[str, Any] = {
            "response_mime_type": "application/json",
            "temperature": 0.1,
            "max_output_tokens": 320,
        }
        if billing_cfg.service_tier == "flex":
            cfg_kwargs["service_tier"] = "flex"
        model_name = settings.gemini_model_fast or "gemini-3.8-flash"
        resp = client.models.generate_content(
            model=model_name,
            contents=[types.Part.from_bytes(data=img_bytes, mime_type="image/jpeg"), v_prompt],
            config=types.GenerateContentConfig(**cfg_kwargs),
        )
        raw_txt = (getattr(resp, "text", "") or "{}").strip()

        record_generate_content_usage(
            resp,
            model=model_name,
            stage="brand_references",
            prompt_chars=len(v_prompt),
            output_chars=len(raw_txt),
            image_count=1,
            service_tier=billing_cfg.service_tier,
            note=f"Brand reference photo Vision ({image_path.name})",
        )
        parsed = json.loads(raw_txt)
        if isinstance(parsed, dict):
            role_v = str(parsed.get("asset_role") or heur_role).strip().lower()
            if role_v not in ("logo", "vehicle_exterior", "vehicle_interior", "showroom", "product", "other"):
                role_v = heur_role
            tags_raw = parsed.get("tags") if isinstance(parsed.get("tags"), list) else []
            merged_tags = sorted(set(default_tokens + [str(t).strip().lower() for t in tags_raw if str(t).strip()]))[
                :18
            ]
            return {
                "asset_role": role_v,
                "brand_name": str(parsed.get("brand_name") or company_name or "").strip(),
                "subject_name": str(parsed.get("subject_name") or fallback["subject_name"]).strip()[:100],
                "visual_description": str(parsed.get("visual_description") or fallback["visual_description"]).strip()[
                    :450
                ],
                "tags": merged_tags,
                "analyzed_with_vision": True,
            }
    except Exception as exc:  # noqa: BLE001
        logger.debug("Local brand reference Vision analysis fell back for %s: %s", image_path.name, exc)
    return fallback


def scan_and_index_local_brand_references(
    *,
    working_folder: Path | None = None,
    broll_folder: Path | None = None,
    company_name: str = "",
    business_vertical: str = "",
    allow_vision: bool = True,
) -> dict[str, Any]:
    """Scan `_ai_brand_references/` folders, understand new photos with AI Vision, and index them."""
    if working_folder is not None and Path(working_folder).is_dir():
        ensure_brand_references_folder(Path(working_folder))
    _, search_dirs = resolve_brand_reference_dirs(working_folder=working_folder, broll_folder=broll_folder)

    total_found = 0
    newly_analyzed = 0
    all_entries: list[dict[str, Any]] = []

    for ref_dir in search_dirs:
        if not ref_dir.is_dir():
            continue
        with _BRAND_INDEX_LOCK:
            existing = _load_brand_index_locked(ref_dir)
        by_file = {str(it.get("image_file") or ""): it for it in existing if it.get("image_file")}
        updated_items: list[dict[str, Any]] = []
        changed = False

        for fp in sorted(ref_dir.iterdir()):
            if not fp.is_file() or fp.suffix.lower() not in _IMAGE_EXTS:
                continue
            if not _is_valid_image_file(fp, allow_small_logo=True):
                continue
            total_found += 1
            st = fp.stat()
            fp_sig = f"{st.st_size}_{st.st_mtime_ns}"
            prev = by_file.get(fp.name)
            if (
                prev is not None
                and prev.get("fingerprint") == fp_sig
                and prev.get("asset_role")
                and prev.get("visual_description")
            ):
                updated_items.append(prev)
                all_entries.append({**prev, "full_path": str(fp)})
                continue

            info = _analyze_local_reference_image_with_vision(
                fp,
                company_name=company_name,
                business_vertical=business_vertical,
                allow_vision=allow_vision,
            )
            now_iso = datetime.now(UTC).isoformat()
            role = info["asset_role"]
            angle = (
                "logo"
                if role == "logo"
                else (
                    "interior"
                    if role == "vehicle_interior"
                    else ("exterior" if role == "vehicle_exterior" else "product")
                )
            )
            slug = _slugify(f"{info['brand_name'] or company_name or fp.stem}_{fp.stem}")[:56]
            entry = {
                "slug": slug,
                "brand_name": info["brand_name"] or company_name.strip(),
                "model_name": "",
                "entity_name": info["subject_name"],
                "category": "automotive" if "vehicle" in role else "product",
                "angle": angle,
                "asset_role": role,
                "visual_description": info["visual_description"],
                "tags": info["tags"],
                "analyzed_with_vision": info["analyzed_with_vision"],
                "fingerprint": fp_sig,
                "image_file": fp.name,
                "source_url": "local_user_reference",
                "created_at": (prev or {}).get("created_at") or now_iso,
                "last_used_at": now_iso,
            }
            updated_items.append(entry)
            all_entries.append({**entry, "full_path": str(fp)})
            newly_analyzed += 1
            changed = True

        if changed or len(updated_items) != len(existing):
            with _BRAND_INDEX_LOCK:
                _write_brand_index_locked(ref_dir, updated_items)

    return {
        "references_dirs": [str(d) for d in search_dirs],
        "total_images": total_found,
        "newly_analyzed": newly_analyzed,
        "references": all_entries,
    }


def _match_local_analyzed_reference(
    prompt: str,
    *,
    keywords: str,
    company_name: str,
    search_dirs: list[Path],
) -> BrandReferenceAsset | None:
    """Match user-supplied vehicle/product photo + brand logo in `_ai_brand_references/` (e.g., private brands)."""
    prompt_blob = f"{prompt or ''} {keywords or ''}".lower()
    prompt_tokens = {t for t in re.split(r"[^a-z0-9]+", prompt_blob) if len(t) >= 2}
    wants_interior = any(c in prompt_blob for c in _INTERIOR_CUES)
    wants_showroom = any(k in prompt_blob for k in ("showroom", "factory", "manufacturing", "dealership", "workshop"))
    wants_logo = any(k in prompt_blob for k in ("logo", "brand", "emblem", "badge"))
    wants_product_or_vehicle = (
        any(c in prompt_blob for c in _VEHICLE_PROMPT_CUES)
        or (bool(company_name) and company_name.strip().lower() in prompt_blob)
        or wants_showroom
        or wants_logo
    )
    if not wants_product_or_vehicle:
        return None

    logo_candidate: tuple[Path, str] | None = None
    best_primary: tuple[int, dict[str, Any], Path] | None = None

    for ref_dir in search_dirs:
        if not ref_dir.is_dir():
            continue
        with _BRAND_INDEX_LOCK:
            entries = _load_brand_index_locked(ref_dir)
        # Also detect raw dropped files if scan hasn't been called yet
        indexed_names = {str(e.get("image_file") or "") for e in entries}
        for fp in sorted(ref_dir.iterdir()):
            if (
                fp.is_file()
                and fp.suffix.lower() in _IMAGE_EXTS
                and fp.name not in indexed_names
                and _is_valid_image_file(fp, allow_small_logo=True)
            ):
                heur = _analyze_local_reference_image_with_vision(fp, company_name=company_name, allow_vision=False)
                entries.append(
                    {
                        "slug": _slugify(f"{company_name or fp.stem}_{fp.stem}"),
                        "brand_name": company_name,
                        "entity_name": heur["subject_name"],
                        "angle": "logo" if heur["asset_role"] == "logo" else "exterior",
                        "asset_role": heur["asset_role"],
                        "visual_description": heur["visual_description"],
                        "tags": heur["tags"],
                        "image_file": fp.name,
                        "source_url": "local_user_reference",
                    }
                )

        for entry in entries:
            fp = ref_dir / str(entry.get("image_file") or "")
            if not _is_valid_image_file(fp, allow_small_logo=True):
                continue
            role = str(entry.get("asset_role") or "").lower()
            if role == "logo" or "logo" in fp.stem.lower():
                if logo_candidate is None:
                    logo_candidate = (fp, str(entry.get("visual_description") or ""))
                continue

            # Score non-logo vehicle/product/showroom photo against this prompt
            tag_blob = " ".join(
                [
                    str(entry.get("entity_name") or ""),
                    str(entry.get("visual_description") or ""),
                    " ".join(str(t) for t in (entry.get("tags") or [])),
                    fp.stem,
                ]
            ).lower()
            entry_tokens = {t for t in re.split(r"[^a-z0-9]+", tag_blob) if len(t) >= 2}
            sc = 10 + len(prompt_tokens & entry_tokens) * 3
            if wants_interior and role == "vehicle_interior":
                sc += 12
            elif wants_showroom and role == "showroom":
                sc += 10
            elif not wants_interior and role in ("vehicle_exterior", "product"):
                sc += 8
            if company_name and company_name.strip().lower() in tag_blob:
                sc += 6
            if best_primary is None or sc > best_primary[0]:
                best_primary = (sc, entry, fp)

    if best_primary is not None:
        _, entry, fp = best_primary
        desc = str(entry.get("visual_description") or "").strip()
        if logo_candidate and logo_candidate[1]:
            desc = f"{desc} Brand logo detail: {logo_candidate[1]}".strip()
        return BrandReferenceAsset(
            entity_name=str(entry.get("entity_name") or company_name or fp.stem),
            brand_slug=str(entry.get("slug") or _slugify(fp.stem)),
            angle=str(entry.get("angle") or "exterior"),
            image_path=fp,
            source_url=str(entry.get("source_url") or "local_user_reference"),
            from_cache=True,
            logo_image_path=logo_candidate[0] if logo_candidate else None,
            visual_description=desc,
        )

    # If user ONLY uploaded a brand logo image, still pass it when prompt explicitly mentions the brand/logo!
    if logo_candidate is not None and (wants_logo or (company_name and company_name.strip().lower() in prompt_blob)):
        return BrandReferenceAsset(
            entity_name=f"{company_name or 'Brand'} Logo".strip(),
            brand_slug=_slugify(f"{company_name or 'brand'}_logo"),
            angle="logo",
            image_path=logo_candidate[0],
            source_url="local_user_reference",
            from_cache=True,
            logo_image_path=None,
            visual_description=logo_candidate[1],
        )
    return None


def research_and_cache_brand_reference(
    prompt: str,
    *,
    keywords: str = "",
    video_title: str = "",
    transcript_context: str = "",
    company_name: str = "",
    working_folder: Path | None = None,
    broll_folder: Path | None = None,
    cache_dir: Path | None = None,
    allow_web_research: bool = True,
) -> BrandReferenceAsset | None:
    """Resolve local scanned vehicle+logo references FIRST, then known-brand web research & permanent cache."""
    primary_dir, search_dirs = resolve_brand_reference_dirs(
        working_folder=working_folder,
        broll_folder=broll_folder,
        cache_dir=cache_dir,
    )

    # 0. Priority #1: Local user-supplied & AI-Vision-understood vehicle + logo photos in `_ai_brand_references/`!
    # Works for ANY custom/private brand (like "Skandaa") even if it does not exist on Wikimedia!
    local_hit = _match_local_analyzed_reference(
        prompt,
        keywords=keywords,
        company_name=company_name,
        search_dirs=search_dirs,
    )
    if local_hit is not None:
        return local_hit

    entity = detect_brand_product_entity(
        prompt,
        keywords=keywords,
        video_title=video_title,
        transcript_context=f"{company_name} {transcript_context}".strip(),
    )
    if entity is None:
        return None

    cached = find_cached_brand_reference(entity, search_dirs)
    if cached is not None:
        # If found in broll_folder cache but not yet copied into current working_folder, mirror it there too!
        if primary_dir is not None and cached.image_path.parent.resolve() != primary_dir.resolve():
            try:
                save_brand_reference_to_folders(
                    entity,
                    cached.image_path.read_bytes(),
                    cached.source_url,
                    primary_dir=primary_dir,
                    mirror_dirs=[],
                )
            except Exception:  # noqa: BLE001
                pass
        return cached

    if not allow_web_research or primary_dir is None:
        return None

    # Multi-source reference research: Wikimedia Commons -> Wikipedia PageImages -> Gemini Google Search
    candidate_urls: list[tuple[str, str]] = []
    seen_u: set[str] = set()
    for q in entity.search_queries[:3]:
        for u, t in _search_wikimedia_commons_images(q, limit=6):
            if u not in seen_u:
                seen_u.add(u)
                candidate_urls.append((u, t))
        if len(candidate_urls) >= 6:
            break

    if len(candidate_urls) < 3:
        for q in entity.search_queries[:2]:
            for u, t in _search_wikipedia_lead_images(q):
                if u not in seen_u:
                    seen_u.add(u)
                    candidate_urls.append((u, t))

    if len(candidate_urls) < 2:
        for u, t in _search_gemini_grounded_image_urls(entity):
            if u not in seen_u:
                seen_u.add(u)
                candidate_urls.append((u, t))

    fallback_valid: tuple[bytes, str] | None = None
    for url, _title in candidate_urls[:6]:
        jpeg_bytes = _download_and_validate_reference_jpeg(url)
        if not jpeg_bytes:
            continue
        if fallback_valid is None:
            fallback_valid = (jpeg_bytes, url)
        if _verify_reference_photo_with_vision(jpeg_bytes, entity):
            return save_brand_reference_to_folders(
                entity,
                jpeg_bytes,
                url,
                primary_dir=primary_dir,
                mirror_dirs=search_dirs[1:],
            )

    if fallback_valid is not None:
        return save_brand_reference_to_folders(
            entity,
            fallback_valid[0],
            fallback_valid[1],
            primary_dir=primary_dir,
            mirror_dirs=search_dirs[1:],
        )
    return None
