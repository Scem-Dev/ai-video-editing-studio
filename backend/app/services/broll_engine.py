"""B-Roll Engine: local stock, Gemini AI image-to-motion B-roll generator, Pexels client, and fallback."""

from __future__ import annotations

import hashlib
import json
import re
import threading
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx

from app.config import get_settings
from app.core.cost_tracker import (
    assert_within_spend_cap,
    extract_sdk_usage_detailed,
    get_billing_settings,
    record_api_usage,
    record_cache_hit,
)
from app.core.ffmpeg_utils import probe_media, run_ffmpeg, run_ffmpeg_adaptive_encode
from app.core.queue import check_not_cancelled


@dataclass(frozen=True)
class BRollAsset:
    source: str  # vault_working | vault_broll | comedy_meme | user_b_roll | local | ai_generated | pexels | procedural
    title: str
    path: Path
    duration_sec: float
    width: int
    height: int
    orientation: str  # landscape | portrait | square
    image_path: Path | None = None
    insert_mode: str = "overlay_muted"  # cutaway_insert_pause_aroll | overlay_ducked_sfx | overlay_muted
    volume_db: float = -16.0
    source_start_sec: float = 0.0
    reused_from_library: bool = False


def _classify_orientation(width: int, height: int) -> str:
    if width > height * 1.05:
        return "landscape"
    if height > width * 1.05:
        return "portrait"
    return "square"


def _aspect_ratio_str(width: int, height: int) -> str:
    orient = _classify_orientation(width, height)
    if orient == "portrait":
        return "9:16"
    if orient == "square":
        return "1:1"
    return "16:9"


_AI_IMAGE_LIBRARY_SUBDIR = "AI_Generated_Images"
_AI_IMAGE_PROMPTS_FILE = "_ai_image_prompts.json"
_AI_IMAGE_INDEX_LOCK = threading.Lock()

_AI_VIDEO_LIBRARY_SUBDIR = "AI_Generated_Videos"
_AI_VIDEO_PROMPTS_FILE = "_ai_video_prompts.json"
_AI_VIDEO_INDEX_LOCK = threading.Lock()

# Generic visual/photography boilerplate stripped before comparing image prompts for semantic reuse
_PROMPT_BOILERPLATE_STOPWORDS = frozenset(
    {
        "a",
        "an",
        "the",
        "and",
        "or",
        "of",
        "in",
        "on",
        "at",
        "to",
        "for",
        "from",
        "with",
        "by",
        "into",
        "over",
        "under",
        "near",
        "inside",
        "outside",
        "showing",
        "depicting",
        "featuring",
        "cinematic",
        "photorealistic",
        "realistic",
        "editorial",
        "shot",
        "close",
        "closeup",
        "macro",
        "medium",
        "wide",
        "angle",
        "low",
        "high",
        "lighting",
        "light",
        "warm",
        "dramatic",
        "soft",
        "bright",
        "dark",
        "crisp",
        "sharp",
        "depth",
        "field",
        "bokeh",
        "focus",
        "focal",
        "subject",
        "modern",
        "contemporary",
        "sleek",
        "clean",
        "professional",
        "authentic",
        "natural",
        "detailed",
        "ultra",
        "quality",
        "frame",
        "framing",
        "camera",
        "view",
        "scene",
        "visual",
        "image",
        "photograph",
        "photography",
        "style",
        "aesthetic",
        "background",
        "portrait",
        "vertical",
        "landscape",
        "horizontal",
        "zero",
        "text",
        "letters",
        "watermarks",
        "no",
        "indian",
        "south",
        "asian",
        "urban",
        "setting",
        "settings",
        "attire",
    }
)


# Domain synonym groups mapped to canonical concept tags so paraphrased prompts across variations still match!
_CONCEPT_SYNONYM_GROUPS: dict[str, frozenset[str]] = {
    "concept_ev_scooter": frozenset(
        {"scooter", "twowheeler", "wheeler", "bike", "motorbike", "moped", "ev", "electric", "battery", "charger"}
    ),
    "concept_auto_vehicle": frozenset(
        {"car", "suv", "sedan", "automobile", "vehicle", "crossover", "dashboard", "steering", "headlight"}
    ),
    "concept_showroom": frozenset(
        {"showroom", "dealership", "storefront", "boutique", "outlet", "display", "floor", "retail"}
    ),
    "concept_manufacturing": frozenset(
        {"factory", "manufactur", "assembly", "plant", "production", "workshop", "warehouse", "industrial"}
    ),
    "concept_video_editing": frozenset(
        {"editor", "edit", "editing", "timeline", "montage", "workstation", "cut", "cutting", "reel", "video", "studio"}
    ),
    "concept_ai_tech": frozenset(
        {
            "ai",
            "artificial",
            "intelligence",
            "neural",
            "robot",
            "robotic",
            "algorithm",
            "automat",
            "automation",
            "holographic",
            "hologram",
            "software",
            "processor",
            "futuristic",
        }
    ),
    "concept_comment_feedback": frozenset(
        {"comment", "feedback", "mistake", "error", "review", "reply", "chat", "message", "discussion", "social"}
    ),
    "concept_finance": frozenset(
        {"money", "rupee", "profit", "saving", "finance", "investment", "income", "wealth", "cash", "bond", "chit"}
    ),
    "concept_business_network": frozenset(
        {"network", "meeting", "conference", "handshake", "founder", "entrepreneur", "owner", "business", "bni"}
    ),
    "concept_vision_optics": frozenset(
        {"eye", "glasse", "len", "vision", "glare", "optometrist", "spectacle", "eyewear"}
    ),
    "concept_water_filter": frozenset({"water", "filter", "purifier", "ro", "cartridge", "membrane", "drinking"}),
    "concept_real_estate": frozenset({"home", "house", "apartment", "property", "estate", "building", "plot", "villa"}),
}

_TOKEN_TO_CONCEPTS: dict[str, list[str]] = {}
for _c_tag, _c_words in _CONCEPT_SYNONYM_GROUPS.items():
    for _w in _c_words:
        _TOKEN_TO_CONCEPTS.setdefault(_w, []).append(_c_tag)


def extract_concept_tags(text: str) -> list[str]:
    """Extract canonical domain concepts from a prompt or spoken transcript snippet."""
    raw = re.findall(r"[a-z0-9]+", (text or "").lower())
    found: set[str] = set()
    for tok in raw:
        st = _stem_prompt_token(tok)
        for cand in (tok, st):
            if cand in _TOKEN_TO_CONCEPTS:
                found.update(_TOKEN_TO_CONCEPTS[cand])
            # Also handle prefix stems like "manufacturing" -> "manufactur", "automated" -> "automat"
            for pref in ("manufactur", "automat"):
                if cand.startswith(pref):
                    found.update(_TOKEN_TO_CONCEPTS.get(pref, ()))
    return sorted(found)


def _stem_prompt_token(tok: str) -> str:
    if len(tok) > 5 and tok.endswith("ies"):
        return tok[:-3] + "y"
    if len(tok) > 5 and tok.endswith("ing"):
        return tok[:-3]
    if len(tok) > 4 and tok.endswith("es") and tok[-3] in ("s", "x", "z", "h"):
        return tok[:-2]
    if len(tok) > 3 and tok.endswith("s") and not tok.endswith("ss"):
        return tok[:-1]
    return tok


def extract_prompt_content_tokens(prompt: str) -> list[str]:
    """Extract normalized domain/subject tokens from an image prompt (ignoring style boilerplate)."""
    raw = re.findall(r"[a-z0-9]+", (prompt or "").lower())
    out: list[str] = []
    for tok in raw:
        if len(tok) <= 1 or tok in _PROMPT_BOILERPLATE_STOPWORDS:
            continue
        st = _stem_prompt_token(tok)
        if len(st) <= 1 or st in _PROMPT_BOILERPLATE_STOPWORDS:
            continue
        out.append(st)
    return out


def compute_prompt_similarity(prompt_a: str, prompt_b: str) -> tuple[float, int]:
    """Return `(similarity_0_to_1, shared_subject_token_count)` for two prompts (with concept synonym boost)."""
    norm_a = re.sub(r"\s+", " ", (prompt_a or "").strip().lower())
    norm_b = re.sub(r"\s+", " ", (prompt_b or "").strip().lower())
    if not norm_a or not norm_b:
        return 0.0, 0
    if norm_a == norm_b:
        toks = set(extract_prompt_content_tokens(norm_a))
        return 1.0, max(1, len(toks))

    list_a = extract_prompt_content_tokens(norm_a)
    list_b = extract_prompt_content_tokens(norm_b)
    set_a, set_b = set(list_a), set(list_b)
    concepts_a = set(extract_concept_tags(norm_a))
    concepts_b = set(extract_concept_tags(norm_b))
    shared_concepts = concepts_a & concepts_b

    if not set_a or not set_b:
        return 0.0, 0

    shared = set_a & set_b
    shared_n = len(shared)
    effective_shared = shared_n + len(shared_concepts)
    if effective_shared == 0:
        return 0.0, 0

    dice = (2.0 * shared_n) / float(len(set_a) + len(set_b))
    jaccard = shared_n / float(len(set_a | set_b))
    bigrams_a = set(zip(list_a, list_a[1:], strict=False))
    bigrams_b = set(zip(list_b, list_b[1:], strict=False))
    if bigrams_a and bigrams_b:
        bg_shared = len(bigrams_a & bigrams_b)
        bg_dice = (2.0 * bg_shared) / float(len(bigrams_a) + len(bigrams_b))
    else:
        bg_dice = 0.0

    # Also reward subset containment when a concise prompt clearly matches a richer saved image description
    containment = shared_n / float(min(len(set_a), len(set_b)))
    lexical_score = 0.42 * dice + 0.23 * jaccard + 0.15 * bg_dice + 0.20 * containment

    # Concept-level overlap catches paraphrases like "EV scooter dealership" <-> "electric two-wheeler showroom"
    concept_score = 0.0
    if concepts_a and concepts_b and shared_concepts:
        c_dice = (2.0 * len(shared_concepts)) / float(len(concepts_a) + len(concepts_b))
        c_contain = len(shared_concepts) / float(min(len(concepts_a), len(concepts_b)))
        concept_score = 0.55 * c_dice + 0.45 * c_contain

    score = max(lexical_score, 0.48 * lexical_score + 0.52 * concept_score)
    return round(min(1.0, score), 4), effective_shared


def compute_broll_reuse_score(
    prompt: str,
    stored_prompt: str,
    *,
    spoken_transcript: str = "",
    stored_transcript: str = "",
    stored_concept_tags: list[str] | None = None,
) -> tuple[float, int, str]:
    """Combined B-roll similarity across visual prompt, spoken transcript line, and canonical domain concepts."""
    # Cross-genre guard for AI library reuse: never reuse birthday/family AI art on business/vehicle prompts!
    q_words = set(re.split(r"[^a-z0-9]+", f"{prompt} {spoken_transcript}".lower()))
    s_words = set(re.split(r"[^a-z0-9]+", f"{stored_prompt} {stored_transcript}".lower()))
    if _violates_broll_cross_genre(q_words, s_words):
        return 0.0, 0, "cross_genre_blocked"

    p_score, p_shared = compute_prompt_similarity(prompt, stored_prompt)

    t_score, t_shared = 0.0, 0
    if spoken_transcript.strip() and stored_transcript.strip():
        t_score, t_shared = compute_prompt_similarity(spoken_transcript, stored_transcript)

    # Also check cross-match between incoming prompt+transcript and stored concept tags
    req_concepts = set(extract_concept_tags(f"{prompt} {spoken_transcript}"))
    st_concepts = set(stored_concept_tags or []) | set(extract_concept_tags(f"{stored_prompt} {stored_transcript}"))
    c_overlap = req_concepts & st_concepts
    c_bonus = 0.0
    if req_concepts and st_concepts and c_overlap:
        c_bonus = 0.14 * (len(c_overlap) / float(min(len(req_concepts), len(st_concepts))))

    # Same spoken line across variations is the strongest reuse signal!
    if t_score >= 0.56 and t_shared >= 2:
        return round(min(1.0, max(t_score * 0.98, p_score + c_bonus)), 4), max(t_shared, p_shared), "spoken_transcript"

    combined = min(1.0, max(p_score + c_bonus, 0.55 * p_score + 0.45 * t_score + c_bonus))
    reason = "prompt+transcript" if (t_score >= 0.30 and p_score >= 0.25) else "prompt"
    return round(combined, 4), max(p_shared, t_shared, len(c_overlap)), reason


def resolve_ai_image_library_dir(
    broll_folder: Path | None = None,
    working_folder: Path | None = None,
) -> Path | None:
    """Resolve dedicated `<B-Roll Folder>/AI_Generated_Images/` folder for saving & reusing AI images + prompts."""
    if broll_folder is not None:
        lib = broll_folder.resolve() / _AI_IMAGE_LIBRARY_SUBDIR
        lib.mkdir(parents=True, exist_ok=True)
        return lib
    if working_folder is not None:
        lib = working_folder.resolve() / "B-Roll_Highlights" / _AI_IMAGE_LIBRARY_SUBDIR
        lib.mkdir(parents=True, exist_ok=True)
        return lib
    return None


def _load_ai_image_index_locked(library_dir: Path) -> list[dict[str, Any]]:
    idx_file = library_dir / _AI_IMAGE_PROMPTS_FILE
    if not idx_file.is_file():
        return []
    try:
        data = json.loads(idx_file.read_text(encoding="utf-8"))
        if isinstance(data, dict) and isinstance(data.get("images"), list):
            return [item for item in data["images"] if isinstance(item, dict)]
        if isinstance(data, list):
            return [item for item in data if isinstance(item, dict)]
    except Exception:  # noqa: BLE001
        pass
    return []


def _write_ai_image_index_locked(library_dir: Path, items: list[dict[str, Any]]) -> None:
    library_dir.mkdir(parents=True, exist_ok=True)
    idx_file = library_dir / _AI_IMAGE_PROMPTS_FILE
    payload = {
        "schema_version": "1.0",
        "library_dir": str(library_dir),
        "updated_at": datetime.now(UTC).isoformat(),
        "total_images": len(items),
        "images": items,
    }
    idx_file.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def _semantic_pick_library_asset_with_ai(
    prompt: str,
    *,
    spoken_transcript: str,
    candidates: list[dict[str, Any]],
    file_key: str,
) -> str | None:
    """Cheap Gemini Flex semantic matcher (~₹0.01) when lexical similarity misses a paraphrased prompt."""
    if not candidates:
        return None
    settings = get_settings()
    api_key = settings.active_gemini_api_key(prefer_paid=True)
    if not api_key or api_key == "your_gemini_api_key_here" or settings.ai_provider.lower() == "mock":
        return None
    try:
        from google import genai
        from google.genai import types

        client = genai.Client(api_key=api_key)
        catalog_lines: list[str] = []
        valid_files: set[str] = set()
        for it in candidates[:24]:
            fn = str(it.get(file_key) or "").strip()
            if not fn:
                continue
            valid_files.add(fn)
            p_txt = str(it.get("prompt") or "")[:140]
            t_txt = str(it.get("spoken_transcript") or "")[:120]
            line = f'- "{fn}": prompt="{p_txt}"'
            if t_txt:
                line += f' | spoken="{t_txt}"'
            catalog_lines.append(line)
        if not catalog_lines:
            return None

        req_sp = f' | spoken="{spoken_transcript[:160]}"' if spoken_transcript.strip() else ""
        q = (
            "We need a B-roll cutaway for:\n"
            f'Requested visual prompt="{prompt[:180]}"{req_sp}\n\n'
            "Already-saved AI B-roll assets on disk:\n"
            + "\n".join(catalog_lines)
            + "\n\nIf ONE saved asset clearly depicts the same subject/concept or spoken moment so it can be "
            'reused cleanly, return JSON `{"match_file": "<exact_filename>"}`. Otherwise return '
            '`{"match_file": null}`. Only match genuinely relevant assets — never force an unrelated clip.'
        )
        billing_cfg = get_billing_settings()
        cfg_kwargs: dict[str, Any] = {
            "response_mime_type": "application/json",
            "temperature": 0.0,
            "max_output_tokens": 80,
        }
        if billing_cfg.service_tier == "flex":
            cfg_kwargs["service_tier"] = "flex"
        model_name = settings.gemini_model_fast or "gemini-3.8-flash"
        resp = client.models.generate_content(
            model=model_name,
            contents=q,
            config=types.GenerateContentConfig(**cfg_kwargs),
        )
        raw_text = (getattr(resp, "text", "") or "{}").strip()
        from app.core.cost_tracker import record_generate_content_usage

        record_generate_content_usage(
            resp,
            model=model_name,
            stage="ai_broll_match",
            prompt_chars=len(q),
            output_chars=len(raw_text),
            service_tier=billing_cfg.service_tier,
            note="Semantic AI library B-roll match",
        )
        parsed = json.loads(raw_text)
        if isinstance(parsed, dict):
            chosen = str(parsed.get("match_file") or "").strip()
            if chosen and chosen in valid_files:
                return chosen
    except Exception:  # noqa: BLE001
        return None
    return None


def find_similar_ai_image_in_library(
    prompt: str,
    *,
    library_dir: Path,
    aspect: str,
    art_style: str = "photorealistic",
    min_similarity: float = 0.44,
    required_reference_entity: str | None = None,
    spoken_transcript: str = "",
    exclude_paths: set[str] | None = None,
    allow_semantic_ai_match: bool = True,
) -> tuple[Path, float, dict[str, Any]] | None:
    """Find a saved AI image in `<B-Roll>/AI_Generated_Images/` by prompt, spoken transcript, or semantics."""
    if not library_dir.is_dir():
        return None
    style_key = (art_style or "photorealistic").strip().lower()
    req_ref = (required_reference_entity or "").strip().lower()
    req_toks = extract_prompt_content_tokens(f"{prompt} {spoken_transcript}")
    min_shared = 1 if len(set(req_toks)) <= 2 else 2
    excl = {str(Path(p).resolve()).lower() for p in (exclude_paths or set()) if p}

    with _AI_IMAGE_INDEX_LOCK:
        items = _load_ai_image_index_locked(library_dir)
        if not items:
            return None

        best_idx = -1
        best_score = 0.0
        best_path: Path | None = None
        pruned = False
        kept_items: list[dict[str, Any]] = []
        eligible_for_ai: list[tuple[int, Path, dict[str, Any]]] = []

        for entry in items:
            fname = str(entry.get("image_file") or "")
            img_fp = library_dir / fname if fname else None
            if img_fp is None or not img_fp.is_file():
                pruned = True
                continue
            kept_items.append(entry)
            if str(img_fp.resolve()).lower() in excl:
                continue
            if str(entry.get("aspect") or "") != aspect:
                continue
            if req_ref and str(entry.get("reference_entity") or "").strip().lower() != req_ref:
                continue
            eligible_for_ai.append((len(kept_items) - 1, img_fp, entry))

            same_style = str(entry.get("art_style") or "photorealistic").strip().lower() == style_key
            stored_prompt = str(entry.get("prompt") or "")
            stored_tr = str(entry.get("spoken_transcript") or "")
            stored_concepts = entry.get("concept_tags") if isinstance(entry.get("concept_tags"), list) else None
            score, shared_n, reason = compute_broll_reuse_score(
                prompt,
                stored_prompt,
                spoken_transcript=spoken_transcript,
                stored_transcript=stored_tr,
                stored_concept_tags=stored_concepts,
            )
            eff_threshold = min_similarity if (same_style or reason == "spoken_transcript") else (min_similarity + 0.06)
            if shared_n < min_shared or score < eff_threshold:
                continue
            rank_score = min(1.0, score + (0.06 if same_style else 0.0))
            if rank_score > best_score:
                best_score = rank_score
                best_idx = len(kept_items) - 1
                best_path = img_fp

        if best_idx < 0 and allow_semantic_ai_match and eligible_for_ai:
            sem_fn = _semantic_pick_library_asset_with_ai(
                prompt,
                spoken_transcript=spoken_transcript,
                candidates=[e for _, _, e in eligible_for_ai],
                file_key="image_file",
            )
            if sem_fn:
                for k_idx, k_fp, k_ent in eligible_for_ai:
                    if str(k_ent.get("image_file") or "") == sem_fn:
                        best_idx = k_idx
                        best_path = k_fp
                        best_score = 0.78
                        break

        if best_idx >= 0 and best_path is not None:
            hit = kept_items[best_idx]
            hit["reuse_count"] = int(hit.get("reuse_count") or 0) + 1
            hit["last_used_at"] = datetime.now(UTC).isoformat()
            _write_ai_image_index_locked(library_dir, kept_items)
            return best_path, best_score, dict(hit)

        if pruned:
            _write_ai_image_index_locked(library_dir, kept_items)
        return None


def save_ai_image_prompt_metadata(
    library_dir: Path,
    *,
    image_path: Path,
    prompt: str,
    enriched_prompt: str,
    aspect: str,
    art_style: str,
    model: str,
    reference_entity: str | None = None,
    reference_image: str | None = None,
    spoken_transcript: str = "",
) -> None:
    """Persist generated image prompt + spoken transcript inside `_ai_image_prompts.json`."""
    now_iso = datetime.now(UTC).isoformat()
    tr_clean = re.sub(r"\s+", " ", (spoken_transcript or "").strip())[:240]
    entry = {
        "image_file": image_path.name,
        "prompt": prompt.strip(),
        "enriched_prompt": enriched_prompt.strip(),
        "spoken_transcript": tr_clean,
        "content_tokens": sorted(set(extract_prompt_content_tokens(f"{prompt} {tr_clean}"))),
        "concept_tags": extract_concept_tags(f"{prompt} {tr_clean}"),
        "aspect": aspect,
        "art_style": (art_style or "photorealistic").strip().lower(),
        "model": model,
        "reference_entity": (reference_entity or "").strip() or None,
        "reference_image": reference_image,
        "created_at": now_iso,
        "last_used_at": now_iso,
        "reuse_count": 0,
    }
    with _AI_IMAGE_INDEX_LOCK:
        items = [it for it in _load_ai_image_index_locked(library_dir) if it.get("image_file") != image_path.name]
        items.append(entry)
        _write_ai_image_index_locked(library_dir, items)


def _readable_image_slug(prompt: str, digest: str) -> str:
    toks = extract_prompt_content_tokens(prompt)[:5]
    prefix = "_".join(toks) if toks else "ai_broll"
    prefix = re.sub(r"[^a-z0-9_]+", "_", prefix).strip("_")[:48] or "ai_broll"
    return f"{prefix}_{digest[:8]}"


def resolve_ai_video_library_dir(
    broll_folder: Path | None = None,
    working_folder: Path | None = None,
) -> Path | None:
    """Resolve dedicated `<B-Roll Folder>/AI_Generated_Videos/` folder for saving & reusing Veo moving B-roll."""
    if broll_folder is not None:
        lib = broll_folder.resolve() / _AI_VIDEO_LIBRARY_SUBDIR
        lib.mkdir(parents=True, exist_ok=True)
        return lib
    if working_folder is not None:
        lib = working_folder.resolve() / "B-Roll_Highlights" / _AI_VIDEO_LIBRARY_SUBDIR
        lib.mkdir(parents=True, exist_ok=True)
        return lib
    return None


def _load_ai_video_index_locked(library_dir: Path) -> list[dict[str, Any]]:
    idx_file = library_dir / _AI_VIDEO_PROMPTS_FILE
    if not idx_file.is_file():
        return []
    try:
        data = json.loads(idx_file.read_text(encoding="utf-8"))
        if isinstance(data, dict) and isinstance(data.get("videos"), list):
            return [item for item in data["videos"] if isinstance(item, dict)]
        if isinstance(data, list):
            return [item for item in data if isinstance(item, dict)]
    except Exception:  # noqa: BLE001
        pass
    return []


def _write_ai_video_index_locked(library_dir: Path, items: list[dict[str, Any]]) -> None:
    library_dir.mkdir(parents=True, exist_ok=True)
    idx_file = library_dir / _AI_VIDEO_PROMPTS_FILE
    payload = {
        "schema_version": "1.0",
        "library_dir": str(library_dir),
        "updated_at": datetime.now(UTC).isoformat(),
        "total_videos": len(items),
        "videos": items,
    }
    idx_file.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def find_similar_ai_video_in_library(
    prompt: str,
    *,
    library_dir: Path,
    aspect: str,
    min_similarity: float = 0.42,
    required_reference_entity: str | None = None,
    spoken_transcript: str = "",
    exclude_paths: set[str] | None = None,
    allow_semantic_ai_match: bool = True,
) -> tuple[Path, float, dict[str, Any]] | None:
    """Find a saved Veo moving B-roll MP4 in `<B-Roll>/AI_Generated_Videos/` for ₹0 reuse."""
    if not library_dir.is_dir():
        return None
    req_ref = (required_reference_entity or "").strip().lower()
    req_toks = extract_prompt_content_tokens(f"{prompt} {spoken_transcript}")
    min_shared = 1 if len(set(req_toks)) <= 2 else 2
    excl = {str(Path(p).resolve()).lower() for p in (exclude_paths or set()) if p}

    with _AI_VIDEO_INDEX_LOCK:
        items = _load_ai_video_index_locked(library_dir)
        if not items:
            return None

        best_idx = -1
        best_score = 0.0
        best_path: Path | None = None
        pruned = False
        kept_items: list[dict[str, Any]] = []
        eligible_for_ai: list[tuple[int, Path, dict[str, Any]]] = []

        for entry in items:
            fname = str(entry.get("video_file") or "")
            vid_fp = library_dir / fname if fname else None
            if vid_fp is None or not vid_fp.is_file() or vid_fp.stat().st_size < 1024:
                pruned = True
                continue
            kept_items.append(entry)
            if str(vid_fp.resolve()).lower() in excl:
                continue
            if str(entry.get("aspect") or "") != aspect:
                continue
            if req_ref and str(entry.get("reference_entity") or "").strip().lower() != req_ref:
                continue
            eligible_for_ai.append((len(kept_items) - 1, vid_fp, entry))

            stored_prompt = str(entry.get("prompt") or "")
            stored_tr = str(entry.get("spoken_transcript") or "")
            stored_concepts = entry.get("concept_tags") if isinstance(entry.get("concept_tags"), list) else None
            score, shared_n, _ = compute_broll_reuse_score(
                prompt,
                stored_prompt,
                spoken_transcript=spoken_transcript,
                stored_transcript=stored_tr,
                stored_concept_tags=stored_concepts,
            )
            if shared_n < min_shared or score < min_similarity:
                continue
            if score > best_score:
                best_score = score
                best_idx = len(kept_items) - 1
                best_path = vid_fp

        if best_idx < 0 and allow_semantic_ai_match and eligible_for_ai:
            sem_fn = _semantic_pick_library_asset_with_ai(
                prompt,
                spoken_transcript=spoken_transcript,
                candidates=[e for _, _, e in eligible_for_ai],
                file_key="video_file",
            )
            if sem_fn:
                for k_idx, k_fp, k_ent in eligible_for_ai:
                    if str(k_ent.get("video_file") or "") == sem_fn:
                        best_idx = k_idx
                        best_path = k_fp
                        best_score = 0.80
                        break

        if best_idx >= 0 and best_path is not None:
            hit = kept_items[best_idx]
            hit["reuse_count"] = int(hit.get("reuse_count") or 0) + 1
            hit["last_used_at"] = datetime.now(UTC).isoformat()
            _write_ai_video_index_locked(library_dir, kept_items)
            return best_path, best_score, dict(hit)

        if pruned:
            _write_ai_video_index_locked(library_dir, kept_items)
        return None


def save_ai_video_prompt_metadata(
    library_dir: Path,
    *,
    video_path: Path,
    prompt: str,
    enriched_prompt: str,
    aspect: str,
    model: str,
    duration_sec: float,
    source_image: str | None = None,
    reference_entity: str | None = None,
    spoken_transcript: str = "",
) -> None:
    """Persist generated Veo video + prompt + spoken transcript inside `_ai_video_prompts.json`."""
    now_iso = datetime.now(UTC).isoformat()
    tr_clean = re.sub(r"\s+", " ", (spoken_transcript or "").strip())[:240]
    entry = {
        "video_file": video_path.name,
        "prompt": prompt.strip(),
        "enriched_prompt": enriched_prompt.strip(),
        "spoken_transcript": tr_clean,
        "content_tokens": sorted(set(extract_prompt_content_tokens(f"{prompt} {tr_clean}"))),
        "concept_tags": extract_concept_tags(f"{prompt} {tr_clean}"),
        "aspect": aspect,
        "model": model,
        "duration_sec": round(float(duration_sec), 2),
        "source_image": source_image,
        "reference_entity": (reference_entity or "").strip() or None,
        "created_at": now_iso,
        "last_used_at": now_iso,
        "reuse_count": 0,
    }
    with _AI_VIDEO_INDEX_LOCK:
        items = [it for it in _load_ai_video_index_locked(library_dir) if it.get("video_file") != video_path.name]
        items.append(entry)
        _write_ai_video_index_locked(library_dir, items)


def list_saved_ai_broll_catalog(
    *,
    broll_folder: Path | None = None,
    working_folder: Path | None = None,
    aspect: str | None = None,
    max_items: int = 24,
) -> list[dict[str, Any]]:
    """Return existing saved AI videos & images so Creative Director reuses Variation 1's assets in Variations 2+."""
    catalog: list[dict[str, Any]] = []
    vid_dir = resolve_ai_video_library_dir(broll_folder=broll_folder, working_folder=working_folder)
    if vid_dir and vid_dir.is_dir():
        with _AI_VIDEO_INDEX_LOCK:
            vids = _load_ai_video_index_locked(vid_dir)
        for it in reversed(vids):
            fn = str(it.get("video_file") or "")
            if not fn or not (vid_dir / fn).is_file():
                continue
            if aspect and str(it.get("aspect") or "") != aspect:
                continue
            catalog.append(
                {
                    "file_name": fn,
                    "media_type": "video",
                    "prompt": str(it.get("prompt") or "")[:140],
                    "spoken_transcript": str(it.get("spoken_transcript") or "")[:120],
                    "reference_entity": it.get("reference_entity"),
                }
            )
            if len(catalog) >= max_items:
                return catalog

    img_dir = resolve_ai_image_library_dir(broll_folder=broll_folder, working_folder=working_folder)
    if img_dir and img_dir.is_dir():
        with _AI_IMAGE_INDEX_LOCK:
            imgs = _load_ai_image_index_locked(img_dir)
        for it in reversed(imgs):
            fn = str(it.get("image_file") or "")
            if not fn or not (img_dir / fn).is_file():
                continue
            if aspect and str(it.get("aspect") or "") != aspect:
                continue
            catalog.append(
                {
                    "file_name": fn,
                    "media_type": "image",
                    "prompt": str(it.get("prompt") or "")[:140],
                    "spoken_transcript": str(it.get("spoken_transcript") or "")[:120],
                    "reference_entity": it.get("reference_entity"),
                }
            )
            if len(catalog) >= max_items:
                break
    return catalog


def generate_veo_broll_clip(
    prompt: str,
    *,
    duration_sec: float = 5.0,
    width: int = 1080,
    height: int = 1920,
    ai_video_library_dir: Path,
    seed_image_path: Path | None = None,
    theme_style_suffix: str = "",
    reference_entity: str | None = None,
    spoken_transcript: str = "",
    exclude_paths: set[str] | None = None,
) -> BRollAsset | None:
    """Tier-2 Moving AI Video B-Roll via Gemini Veo (`generate_videos`), permanently saved for ₹0 future reuse."""
    settings = get_settings()
    aspect = _aspect_ratio_str(width, height)
    orient = _classify_orientation(width, height)

    # 1. Check permanent `<B-Roll Folder>/AI_Generated_Videos/` library FIRST (₹0 reuse!)
    hit = find_similar_ai_video_in_library(
        prompt,
        library_dir=ai_video_library_dir,
        aspect=aspect,
        required_reference_entity=reference_entity,
        spoken_transcript=spoken_transcript,
        exclude_paths=exclude_paths,
    )
    if hit is not None:
        matched_mp4, sim_score, meta = hit
        try:
            info = probe_media(matched_mp4)
            v_dur = float(info.duration_sec or meta.get("duration_sec") or duration_sec)
            vw, vh = info.width or width, info.height or height
        except Exception:  # noqa: BLE001
            v_dur, vw, vh = duration_sec, width, height
        record_cache_hit(
            stage="ai_broll_veo_video",
            model=str(meta.get("model") or settings.gemini_model_veo),
            saved_usd=0.60,
            note=f"Reused saved Veo moving B-roll ({sim_score:.0%} match): {matched_mp4.name}",
        )
        return BRollAsset(
            source="ai_veo_video",
            title=f"Veo B-Roll (Reused): {prompt[:40]}",
            path=matched_mp4,
            duration_sec=v_dur,
            width=vw,
            height=vh,
            orientation=orient,
            reused_from_library=True,
        )

    api_key = settings.active_gemini_api_key(prefer_paid=True)
    if not api_key or api_key == "your_gemini_api_key_here" or settings.ai_provider.lower() == "mock":
        return None

    assert_within_spend_cap()
    style_bit = f" {theme_style_suffix.strip()}." if theme_style_suffix.strip() else ""
    motion_prompt = (
        f"Smooth cinematic moving B-roll shot ({aspect}): {prompt.strip()}.{style_bit} "
        "Fluid camera motion, subtle parallax depth, authentic real-world documentary/commercial lighting "
        "(avoid generic Western corporate men-in-suits boardroom stock clichés unless explicitly requested), "
        "zero text, zero garbled letters, zero gibberish logos, zero watermarks."
    )
    digest = hashlib.md5(f"veo|{motion_prompt.lower()}|{aspect}".encode()).hexdigest()[:12]
    ai_video_library_dir.mkdir(parents=True, exist_ok=True)
    out_mp4 = ai_video_library_dir / f"{_readable_image_slug(prompt, digest)}.mp4"

    veo_models: list[str] = []
    # Prefer Gemini Omni 1.2 Flash (Interactions API on v1beta — replaces shut-down Veo models & ~2x cheaper!)
    for cand in (
        settings.gemini_model_veo,
        "gemini-omni-1.2-flash",
        "gemini-omni-flash-preview",
    ):
        if cand and "-lite" not in cand.lower() and "veo-3.1" not in cand.lower() and cand not in veo_models:
            veo_models.append(cand)

    import base64
    import logging
    import mimetypes

    logger = logging.getLogger(__name__)
    aspect_val = aspect if aspect in ("9:16", "16:9") else "9:16"
    # Gemini Omni 1.2 Flash supports 3s..15s; matching shorter 3-5s cutaways saves ~25% per clip
    clip_dur = max(3, min(8, int(round(duration_sec))))

    last_err: str | None = None
    try:
        from google import genai
        from google.genai import types

        client = genai.Client(api_key=api_key)

        for vid_model in veo_models:
            check_not_cancelled()
            try:
                raw_bytes: bytes | None = None

                if "omni" in vid_model.lower():
                    # Active Gemini Image-to-Video & Text-to-Video via Interactions API (`v1beta` required for Omni!)
                    if seed_image_path is not None and seed_image_path.is_file():
                        img_bytes = seed_image_path.read_bytes()
                        b64_img = base64.b64encode(img_bytes).decode("ascii")
                        mime = mimetypes.guess_type(str(seed_image_path))[0] or "image/png"
                        i2v_prompt = (
                            f"Animate this exact scene into smooth cinematic moving B-roll ({aspect_val}): "
                            f"{prompt.strip()}.{style_bit} Gentle realistic camera motion, natural subtle movement, "
                            "maintain the exact visual subject and framing, zero text, zero letters, zero watermarks."
                        )
                        input_payload: Any = [
                            {"type": "image", "data": b64_img, "mime_type": mime},
                            {"type": "text", "text": i2v_prompt},
                        ]
                    else:
                        input_payload = motion_prompt

                    interaction = client.interactions.create(
                        model=vid_model,
                        input=input_payload,
                        response_format={
                            "type": "video",
                            "aspect_ratio": aspect_val,
                            "duration": f"{clip_dur}s",
                            "resolution": "720p",
                        },
                        api_version="v1beta",
                        timeout=240.0,
                    )
                    out_vid = getattr(interaction, "output_video", None)
                    vid_b64 = getattr(out_vid, "data", None) if out_vid is not None else None
                    if not vid_b64:
                        # Fallback inspection of steps/outputs if SDK returned nested content
                        for step in getattr(interaction, "steps", None) or []:
                            for item in getattr(step, "content", None) or []:
                                if getattr(item, "type", None) == "video" and getattr(item, "data", None):
                                    vid_b64 = item.data
                                    break
                    if not vid_b64:
                        for item in getattr(interaction, "outputs", None) or []:
                            if getattr(item, "type", None) == "video" and getattr(item, "data", None):
                                vid_b64 = item.data
                                break
                    if vid_b64:
                        raw_bytes = base64.b64decode(vid_b64)
                    elif out_vid is not None and getattr(out_vid, "uri", None):
                        dl = client.files.download(file=str(out_vid.uri))
                        if isinstance(dl, (bytes, bytearray)):
                            raw_bytes = bytes(dl)
                else:
                    # Legacy fallback (`veo-2.0-generate-001` via `generate_videos`)
                    veo_img = (
                        types.Image.from_file(location=str(seed_image_path))
                        if (seed_image_path is not None and seed_image_path.is_file())
                        else None
                    )
                    cfg_kwargs: dict[str, Any] = {
                        "aspect_ratio": aspect_val,
                        "number_of_videos": 1,
                        "duration_seconds": max(5, min(8, clip_dur)),
                    }
                    op = client.models.generate_videos(
                        model=vid_model,
                        prompt=motion_prompt,
                        image=veo_img,
                        config=types.GenerateVideosConfig(**cfg_kwargs),
                    )
                    deadline = time.monotonic() + 240.0
                    while not getattr(op, "done", False):
                        check_not_cancelled()
                        if time.monotonic() > deadline:
                            raise TimeoutError("Video generation timed out after 240s")
                        time.sleep(6.0)
                        op = client.operations.get(op)

                    resp = getattr(op, "response", None) or getattr(op, "result", None)
                    gen_vids = list(getattr(resp, "generated_videos", None) or []) if resp else []
                    if not gen_vids:
                        continue
                    vid_obj = getattr(gen_vids[0], "video", None)
                    if vid_obj is None:
                        continue
                    raw_bytes = getattr(vid_obj, "video_bytes", None)
                    if not raw_bytes:
                        dl = client.files.download(file=vid_obj)
                        if isinstance(dl, (bytes, bytearray)):
                            raw_bytes = bytes(dl)
                        elif hasattr(vid_obj, "save"):
                            vid_obj.save(str(out_mp4))

                if raw_bytes:
                    out_mp4.write_bytes(raw_bytes)
                if out_mp4.is_file() and out_mp4.stat().st_size > 2048:
                    err_marker = ai_video_library_dir / "_last_video_gen_error.txt"
                    if err_marker.is_file():
                        err_marker.unlink(missing_ok=True)
                    info = probe_media(out_mp4)
                    actual_dur = float(info.duration_sec or clip_dur)
                    save_ai_video_prompt_metadata(
                        ai_video_library_dir,
                        video_path=out_mp4,
                        prompt=prompt,
                        enriched_prompt=motion_prompt,
                        aspect=aspect,
                        model=vid_model,
                        duration_sec=actual_dur,
                        source_image=seed_image_path.name if seed_image_path else None,
                        reference_entity=reference_entity,
                        spoken_transcript=spoken_transcript,
                    )
                    # Record exact cost transparently (~$0.07/sec for Gemini Omni 1.2 Flash 720p @ 5,792 tok/s)
                    rate_per_sec = 0.07 if "omni" in vid_model.lower() else 0.35
                    est_out_tokens = int(round(actual_dur * 5792)) if "omni" in vid_model.lower() else 0
                    record_api_usage(
                        stage="ai_broll_veo_video",
                        model=vid_model,
                        input_tokens=1500 if seed_image_path else 250,
                        output_tokens=est_out_tokens,
                        service_tier="standard",
                        explicit_usd=round(actual_dur * rate_per_sec, 4),
                        note=f"AI Moving B-roll ({vid_model}, {actual_dur:.1f}s): {out_mp4.name}",
                    )
                    return BRollAsset(
                        source="ai_veo_video",
                        title=f"AI Moving B-Roll: {prompt[:40]}",
                        path=out_mp4,
                        duration_sec=actual_dur,
                        width=info.width or width,
                        height=info.height or height,
                        orientation=orient,
                    )
                last_err = f"{vid_model} returned empty video payload for '{prompt[:60]}'"
                logger.error("AI Image-to-Video empty response: %s", last_err)
            except Exception as exc:  # noqa: BLE001
                last_err = f"{vid_model} failed ({type(exc).__name__}): {exc}"
                logger.error("AI Image-to-Video failed for '%s': %s", prompt[:60], last_err)
                continue
    except Exception as exc:  # noqa: BLE001
        last_err = f"Client init failed ({type(exc).__name__}): {exc}"
        logger.error("AI Image-to-Video client init failed: %s", exc)
    if last_err:
        try:
            (ai_video_library_dir / "_last_video_gen_error.txt").write_text(last_err, encoding="utf-8")
        except Exception:  # noqa: BLE001
            pass
    return None


def _animate_image_to_broll_clip(
    image_path: Path,
    out_mp4: Path,
    *,
    duration_sec: float,
    width: int,
    height: int,
    fps: int = 30,
) -> Path:
    """Turn a high-res AI-generated still image into a smooth 5-variant 2.5D camera-motion MP4 clip."""
    # Guarantee even dimensions for libx264 yuv420p (prevents `height not divisible by 2` errors!)
    width = max(2, int(width) - (int(width) % 2))
    height = max(2, int(height) - (int(height) % 2))
    dur = max(1.5, min(12.0, round(duration_sec, 2)))
    total_frames = max(30, int(round(dur * fps)))
    # 5 varied cinematic moves (push-in, pull-out, left-right glide, right-left glide, diagonal rise)
    variant = int(hashlib.md5(image_path.stem.encode()).hexdigest()[:4], 16) % 5
    if variant == 0:
        z_expr = f"'min(1.18,1.0+0.18*on/{total_frames})'"
        x_expr = "'iw/2-(iw/zoom/2)'"
        y_expr = "'ih/2-(ih/zoom/2)'"
    elif variant == 1:
        z_expr = f"'max(1.0,1.18-0.18*on/{total_frames})'"
        x_expr = "'iw/2-(iw/zoom/2)'"
        y_expr = "'ih/2-(ih/zoom/2)'"
    elif variant == 2:
        z_expr = f"'min(1.16,1.06+0.10*on/{total_frames})'"
        x_expr = f"'(iw-iw/zoom)*(0.15+0.70*on/{total_frames})'"
        y_expr = "'(ih-ih/zoom)*0.45'"
    elif variant == 3:
        z_expr = f"'min(1.16,1.06+0.10*on/{total_frames})'"
        x_expr = f"'(iw-iw/zoom)*(0.85-0.70*on/{total_frames})'"
        y_expr = "'(ih-ih/zoom)*0.50'"
    else:
        z_expr = f"'min(1.16,1.04+0.12*on/{total_frames})'"
        x_expr = f"'(iw-iw/zoom)*(0.30+0.40*on/{total_frames})'"
        y_expr = f"'(ih-ih/zoom)*(0.68-0.36*on/{total_frames})'"

    vf = (
        f"scale={width * 2}:{height * 2}:force_original_aspect_ratio=increase,"
        f"crop={width * 2}:{height * 2},"
        f"zoompan=z={z_expr}:x={x_expr}:y={y_expr}:d={total_frames}:s={width}x{height}:fps={fps},"
        f"format=yuv420p"
    )
    run_ffmpeg_adaptive_encode(
        ["-y", "-loop", "1", "-i", str(image_path), "-vf", vf, "-t", f"{dur:.2f}"],
        ["-fps_mode", "cfr", "-r", str(fps), "-movflags", "+faststart", str(out_mp4)],
        quality="veryfast",
        crf=21,
        long_edge=max(width, height),
    )
    return out_mp4


def generate_ai_broll_clip(
    prompt: str,
    *,
    art_style: str = "photorealistic",
    duration_sec: float = 3.0,
    width: int = 1080,
    height: int = 1920,
    cache_dir: Path | None = None,
    ai_image_library_dir: Path | None = None,
    reference_image_path: Path | None = None,
    logo_image_path: Path | None = None,
    reference_entity_name: str | None = None,
    reference_entity_slug: str | None = None,
    reference_visual_description: str = "",
    theme_style_suffix: str = "",
    spoken_transcript: str = "",
    exclude_paths: set[str] | None = None,
) -> BRollAsset | None:
    """Generate (or reuse similar from `<B-Roll>/AI_Generated_Images/`) an AI B-roll image + 2.5D camera motion."""
    from app.core.design_tokens import apply_broll_art_style

    settings = get_settings()
    target_dir = cache_dir or (settings.storage_path / "stock_cache")
    target_dir.mkdir(parents=True, exist_ok=True)
    orient = _classify_orientation(width, height)
    aspect = _aspect_ratio_str(width, height)
    dur = max(2.0, min(10.0, round(duration_sec, 1)))
    style_key = (art_style or "photorealistic").strip().lower()
    enriched_prompt = apply_broll_art_style(prompt, style_key)
    if theme_style_suffix.strip():
        enriched_prompt = f"{enriched_prompt}. {theme_style_suffix.strip()}"

    # 1. ALWAYS check shared `<B-Roll Folder>/AI_Generated_Images/` library FIRST (even in lifestyle_vlog mode!)
    # When a brand reference entity is active, ONLY reuse previously saved images conditioned on that SAME entity!
    if ai_image_library_dir is not None:
        lib_hit = find_similar_ai_image_in_library(
            prompt,
            library_dir=ai_image_library_dir,
            aspect=aspect,
            art_style=style_key,
            required_reference_entity=reference_entity_slug,
            spoken_transcript=spoken_transcript,
            exclude_paths=exclude_paths,
        )
        if lib_hit is not None:
            matched_img, sim_score, meta = lib_hit
            mp4_reuse = target_dir / f"ai_reuse_{matched_img.stem}_{width}x{height}_{dur:.1f}s.mp4"
            if not mp4_reuse.is_file():
                try:
                    _animate_image_to_broll_clip(matched_img, mp4_reuse, duration_sec=dur, width=width, height=height)
                except Exception:  # noqa: BLE001
                    mp4_reuse = None  # type: ignore[assignment]
            if mp4_reuse is not None and mp4_reuse.is_file():
                record_cache_hit(
                    stage="ai_broll_image",
                    model=str(meta.get("model") or settings.gemini_model_image),
                    saved_usd=0.036,
                    note=f"Reused similar AI image ({sim_score:.0%} match): {matched_img.name}",
                )
                return BRollAsset(
                    source="ai_generated",
                    title=f"AI B-Roll (Reused): {prompt[:42]}",
                    path=mp4_reuse,
                    duration_sec=dur,
                    width=width,
                    height=height,
                    orientation=orient,
                    image_path=matched_img,
                    reused_from_library=True,
                )

    api_key = settings.active_gemini_api_key(prefer_paid=True)
    if not api_key or api_key == "your_gemini_api_key_here" or settings.ai_provider.lower() == "mock":
        return None

    ref_tag = reference_image_path.stem if (reference_image_path and reference_image_path.is_file()) else "noref"
    slug = hashlib.md5(f"{enriched_prompt.strip().lower()}_{aspect}_{ref_tag}_{style_key}".encode()).hexdigest()[:12]
    if ai_image_library_dir is not None:
        ai_image_library_dir.mkdir(parents=True, exist_ok=True)
        img_path = ai_image_library_dir / f"{_readable_image_slug(prompt, slug)}.png"
    else:
        img_path = target_dir / f"ai_broll_{slug}.png"
    mp4_path = target_dir / f"ai_broll_{slug}_{width}x{height}_{dur:.1f}s.mp4"

    if mp4_path.is_file():
        record_cache_hit(
            stage="ai_broll_image",
            model=settings.gemini_model_image,
            saved_usd=0.036,
            note=f"Reused cached AI B-roll '{prompt[:40]}'",
        )
        return BRollAsset(
            source="ai_generated",
            title=f"AI B-Roll: {prompt[:48]}",
            path=mp4_path,
            duration_sec=dur,
            width=width,
            height=height,
            orientation=orient,
            image_path=img_path if img_path.is_file() else None,
        )

    if not img_path.is_file():
        assert_within_spend_cap()
        has_ref = bool(reference_image_path and reference_image_path.is_file())
        # Keep AI B-roll culturally authentic when prompts depict people/settings without explicit Western cues
        low_p = enriched_prompt.lower()
        has_region_cue = any(
            k in low_p
            for k in (
                "indian",
                "south asian",
                "european",
                "american",
                "japanese",
                "korean",
                "african",
                "middle eastern",
                "western",
            )
        )
        has_people_or_biz = any(
            k in low_p
            for k in (
                "business",
                "executive",
                "office",
                "client",
                "handshake",
                "meeting",
                "entrepreneur",
                "doctor",
                "optometrist",
                "auditorium",
                "conference",
                "networking",
                "customer",
                "shop",
                "store",
                "family",
                "man",
                "woman",
                "person",
                "people",
                "team",
                "accountant",
            )
        )
        region_hint = (
            " Depict authentic modern Indian / South Asian professionals, attire, currency, "
            "and contemporary urban settings when people appear."
            if (has_people_or_biz and not has_region_cue)
            else ""
        )
        has_logo_ref = bool(logo_image_path and logo_image_path.is_file())
        desc_bit = (
            f" Visual details from reference analysis: {reference_visual_description.strip()}."
            if reference_visual_description.strip()
            else ""
        )
        if has_ref and reference_entity_name:
            logo_clause = (
                " The second attached image is the official brand logo/emblem — display this exact brand logo cleanly "
                "on the vehicle badge/showroom branding without distorting its letters or emblem."
                if has_logo_ref
                else " Preserve its authentic brand logo and styling accurately."
            )
            is_interior_shot = any(
                k in low_p
                for k in (
                    "interior",
                    "dashboard",
                    "touchscreen",
                    "infotainment",
                    "steering",
                    "cabin",
                    "cockpit",
                    "voice",
                    "screen",
                    "seat",
                )
            )
            is_adas_shot = any(k in low_p for k in ("adas", "safety", "assist", "lane", "radar", "collision"))
            if is_interior_shot:
                framing_clause = (
                    " Frame cleanly inside the authentic cabin showing the real steering wheel emblem and crisp "
                    "infotainment display geometry; avoid warped glass, split/double window panes, or garbled UI text."
                )
            else:
                adas_bit = (
                    " Show the vehicle cruising smoothly on a clean modern highway with crisp lane markings "
                    "conveying smart driver-assistance safety."
                    if is_adas_shot
                    else ""
                )
                framing_clause = (
                    " Compose a crisp front three-quarter hero angle so the authentic front grille, signature LED "
                    "headlights/DRL light bar, and brand emblem are clearly visible (never a dark faceless side or "
                    f"rear silhouette).{adas_bit}"
                )
            styled_prompt = (
                f"The first attached reference photograph shows the authentic real-world {reference_entity_name} "
                f"(exact exterior/interior design, headlights, bodywork, colors, and proportions).{desc_bit}"
                f"{logo_clause}{framing_clause} Faithfully reproduce THIS EXACT {reference_entity_name} "
                f"placed naturally into this cinematic {aspect} scene: "
                f"{enriched_prompt}.{region_hint} Photorealistic commercial automotive/product photography, "
                "natural reflections, physically accurate glass and bodywork, crisp depth of field, "
                "zero added caption text, zero stock watermarks."
            )
        elif has_ref:
            styled_prompt = (
                "Use the attached frame from the main video as visual reference for subject, product colors, "
                f"lighting, and environment aesthetic. Generate a cohesive cinematic B-roll image ({aspect}): "
                f"{prompt.strip()}.{region_hint} Authentic real-world photography matching the video's setting "
                "(never generic corporate men-in-suits boardroom stock scenes unless requested), crisp depth of field, "
                "zero text, zero garbled brand logos, zero watermarks."
            )
        else:
            styled_prompt = (
                f"Editorial visual storytelling ({aspect} framing): {enriched_prompt}.{region_hint} "
                "Subject-accurate technical and real-world detail, authentic setting (avoid generic corporate "
                "suit-and-tie stock office clichés unless requested), rich dramatic lighting, crisp focal subject, "
                "zero text, zero garbled letters or brand emblems, zero watermarks, zero UI."
            )
        try:
            from google import genai
            from google.genai import types

            client = genai.Client(api_key=api_key)
            saved = False

            contents: str | list = styled_prompt
            if has_ref and reference_image_path is not None:
                ref_bytes = reference_image_path.read_bytes()
                mime = "image/png" if reference_image_path.suffix.lower() == ".png" else "image/jpeg"
                parts_in: list[Any] = [types.Part.from_bytes(data=ref_bytes, mime_type=mime)]
                if has_logo_ref and logo_image_path is not None:
                    l_bytes = logo_image_path.read_bytes()
                    l_mime = "image/png" if logo_image_path.suffix.lower() == ".png" else "image/jpeg"
                    parts_in.append(types.Part.from_bytes(data=l_bytes, mime_type=l_mime))
                parts_in.append(styled_prompt)
                contents = parts_in

            # Current SDK: Paid Gemini Image chain (Nano Banana 2.1, never lite or legacy <3.8 models)
            image_models: list[str] = []
            for cand_m in (
                settings.gemini_model_image,
                "gemini-nano-banana-2.1",
            ):
                if cand_m and "-lite" not in cand_m.lower() and cand_m not in image_models:
                    image_models.append(cand_m)

            billing_cfg = get_billing_settings()
            prefer_flex = billing_cfg.service_tier == "flex"

            for img_model in image_models:
                # Try Flex (-50%) first, then seamlessly fall back to Standard if Flex is unavailable
                tiers_to_try = ("flex", "standard") if prefer_flex else ("standard",)
                resp = None
                used_tier = "standard"
                for tier_name in tiers_to_try:
                    check_not_cancelled()
                    for try_idx in range(2 if tier_name == "flex" else 2):
                        try:
                            cfg_kwargs: dict[str, Any] = {
                                "response_modalities": ["IMAGE"],
                                "image_config": types.ImageConfig(aspect_ratio=aspect),
                            }
                            if tier_name == "flex":
                                cfg_kwargs["service_tier"] = "flex"
                            resp = client.models.generate_content(
                                model=img_model,
                                contents=contents,
                                config=types.GenerateContentConfig(**cfg_kwargs),
                            )
                            used_tier = tier_name
                            break
                        except Exception:  # noqa: BLE001
                            resp = None
                            if try_idx == 0:
                                time.sleep(2.5)
                    if resp is not None:
                        break
                if resp is None:
                    continue
                try:
                    det = extract_sdk_usage_detailed(
                        resp,
                        model=img_model,
                        prompt_chars=len(styled_prompt),
                        image_count=1 if has_ref else 0,
                    )
                    parts_to_scan = list(getattr(resp, "parts", None) or [])
                    if not parts_to_scan:
                        for cand_obj in getattr(resp, "candidates", None) or []:
                            c_content = getattr(cand_obj, "content", None)
                            parts_to_scan.extend(getattr(c_content, "parts", None) or [])
                    for part in parts_to_scan:
                        inline = getattr(part, "inline_data", None)
                        if inline and getattr(inline, "data", None):
                            img_path.write_bytes(inline.data)
                            saved = True
                            break
                    record_api_usage(
                        model=img_model,
                        input_tokens=det.input_tokens,
                        cached_input_tokens=det.cached_input_tokens,
                        output_tokens=det.output_tokens,
                        thought_tokens=det.thought_tokens,
                        image_output_tokens=det.image_output_tokens,
                        images_generated=1 if saved else 0,
                        estimated=det.estimated,
                        service_tier=used_tier,
                        stage="ai_broll_image",
                        note=f"AI B-roll image ({used_tier}): {prompt[:40]}" + ("" if saved else " [no image part]"),
                    )
                    if saved:
                        if ai_image_library_dir is not None and img_path.is_file():
                            save_ai_image_prompt_metadata(
                                ai_image_library_dir,
                                image_path=img_path,
                                prompt=prompt,
                                enriched_prompt=enriched_prompt,
                                aspect=aspect,
                                art_style=style_key,
                                model=img_model,
                                reference_entity=reference_entity_slug,
                                reference_image=reference_image_path.name if has_ref and reference_image_path else None,
                                spoken_transcript=spoken_transcript,
                            )
                        break
                except Exception:  # noqa: BLE001
                    continue

            if not saved or not img_path.is_file():
                return None
        except Exception:  # noqa: BLE001
            return None

    try:
        _animate_image_to_broll_clip(img_path, mp4_path, duration_sec=dur, width=width, height=height)
    except Exception:  # noqa: BLE001
        return None

    return BRollAsset(
        source="ai_generated",
        title=f"AI B-Roll: {prompt[:48]}",
        path=mp4_path,
        duration_sec=dur,
        width=width,
        height=height,
        orientation=orient,
        image_path=img_path,
    )


_BROLL_MATCH_STOPWORDS = frozenset(
    {
        "the",
        "and",
        "for",
        "with",
        "from",
        "this",
        "that",
        "your",
        "our",
        "their",
        "about",
        "into",
        "over",
        "video",
        "videos",
        "clip",
        "clips",
        "shot",
        "shots",
        "broll",
        "roll",
        "footage",
        "scene",
        "visual",
        "cinematic",
        "realistic",
        "photorealistic",
        "mp4",
        "mov",
        "mkv",
        "img",
        "vid",
        "cut",
        "auto",
        "usable",
    }
)
_BROLL_FAMILY_DOMAIN_WORDS = frozenset(
    {
        "birthday",
        "cake",
        "balloons",
        "balloon",
        "toddler",
        "baby",
        "child",
        "children",
        "kid",
        "kids",
        "party",
        "celebration",
        "grandma",
        "grandpa",
        "feeding",
        "kitkat",
        "chocolate",
        "candles",
        "hanvika",
        "hanshika",
        "toy",
        "kiddie",
        "janmadin",
        "parivaar",
        "beti",
        "beta",
        "shaadi",
    }
)
_BROLL_BIZ_VEHICLE_DOMAIN_WORDS = frozenset(
    {
        "marketing",
        "sales",
        "budget",
        "startup",
        "software",
        "automation",
        "editing",
        "editor",
        "script",
        "prompt",
        "pipeline",
        "coding",
        "laptop",
        "analytics",
        "revenue",
        "profit",
        "client",
        "agency",
        "strategy",
        "scaling",
        "algorithm",
        "advertisement",
        "brand",
        "product",
        "car",
        "cars",
        "suv",
        "vehicle",
        "vinfast",
        "hyundai",
        "scooter",
        "showroom",
        "ev",
    }
)


def _extract_broll_match_tokens(text: str) -> set[str]:
    return {
        t
        for t in re.split(r"[^a-z0-9]+", (text or "").lower())
        if (len(t) >= 3 or t in ("ai", "ev", "3d")) and t not in _BROLL_MATCH_STOPWORDS
    }


_BROLL_FOOD_DOMAIN_WORDS = frozenset(
    {
        "food",
        "noodle",
        "noodles",
        "meal",
        "eat",
        "eating",
        "dinner",
        "lunch",
        "breakfast",
        "restaurant",
        "cafe",
        "kitchen",
        "dish",
        "plate",
        "bowl",
        "biryani",
        "snack",
        "coffee",
        "tea",
        "hong",
        "hongs",
        "chowmein",
    }
)
_BROLL_VISITING_CARD_WORDS = frozenset(
    {
        "visiting",
        "pamnani",
        "brochure",
        "pamphlet",
        "qrcode",
        "gstin",
        "khasra",
        "letterhead",
        "flyer",
    }
)


def _violates_broll_cross_genre(query_words: set[str], clip_words: set[str]) -> bool:
    q_fam = bool(query_words & _BROLL_FAMILY_DOMAIN_WORDS)
    q_biz = bool(query_words & _BROLL_BIZ_VEHICLE_DOMAIN_WORDS)
    q_food = bool(query_words & _BROLL_FOOD_DOMAIN_WORDS)
    c_fam = bool(clip_words & _BROLL_FAMILY_DOMAIN_WORDS)
    c_biz = bool(clip_words & _BROLL_BIZ_VEHICLE_DOMAIN_WORDS)
    c_food = bool(clip_words & _BROLL_FOOD_DOMAIN_WORDS)
    c_card = bool(clip_words & _BROLL_VISITING_CARD_WORDS)
    if c_card and "visiting" not in query_words:
        return True
    if c_fam and not q_fam:
        return True
    if c_food and not q_food:
        return True
    if q_fam and not q_biz and c_biz:
        return True
    return False


def search_local_stock(
    keywords: str,
    *,
    orientation: str = "landscape",
    min_duration_sec: float = 1.0,
    stock_dir: Path | None = None,
) -> list[BRollAsset]:
    root = stock_dir or (get_settings().storage_path / "local_stock")
    if not root.is_dir():
        return []

    tokens = _extract_broll_match_tokens(keywords)
    if not tokens:
        return []
    min_req = 2 if len(tokens) >= 2 else 1
    matches: list[tuple[int, BRollAsset]] = []

    for f in root.rglob("*"):
        if f.suffix.lower() not in {".mp4", ".mov", ".mkv", ".webm"}:
            continue
        stem_words = _extract_broll_match_tokens(f.stem)
        if _violates_broll_cross_genre(tokens, stem_words):
            continue
        # Strict whole-word match (NEVER substring like "ai" inside "chair" or "car" inside "card"!)
        score = len(tokens & stem_words)
        if score < min_req:
            continue
        try:
            info = probe_media(f)
        except Exception:  # noqa: BLE001
            continue
        if not info.has_video or info.duration_sec < min_duration_sec:
            continue
        orient = _classify_orientation(info.width or 1920, info.height or 1080)
        if orientation != "any" and orient != orientation:
            continue
        matches.append(
            (
                score,
                BRollAsset(
                    source="local",
                    title=f.stem,
                    path=f,
                    duration_sec=info.duration_sec,
                    width=info.width or 1920,
                    height=info.height or 1080,
                    orientation=orient,
                ),
            )
        )

    matches.sort(key=lambda item: item[0], reverse=True)
    return [asset for _, asset in matches]


def _search_pexels(
    keywords: str,
    orientation: str,
    min_duration_sec: float,
    cache_dir: Path,
) -> BRollAsset | None:
    api_key = get_settings().pexels_api_key
    if not api_key:
        return None

    try:
        resp = httpx.get(
            "https://api.pexels.com/videos/search",
            params={"query": keywords, "orientation": orientation, "per_page": 5},
            headers={"Authorization": api_key},
            timeout=15.0,
        )
        resp.raise_for_status()
        videos = resp.json().get("videos", [])
    except Exception:  # noqa: BLE001
        return None

    for vid in videos:
        dur = float(vid.get("duration") or 0)
        if dur < min_duration_sec:
            continue
        files = sorted(
            vid.get("video_files", []),
            key=lambda x: abs((x.get("height") or 0) - 1080),
        )
        if not files:
            continue
        best = files[0]
        link = best.get("link")
        if not link:
            continue
        vid_id = vid.get("id", hashlib.md5(link.encode()).hexdigest()[:10])
        cached = cache_dir / f"pexels_{vid_id}.mp4"
        if not cached.is_file():
            with httpx.stream("GET", link, timeout=60.0) as dl:
                dl.raise_for_status()
                with cached.open("wb") as out_f:
                    for chunk in dl.iter_bytes():
                        out_f.write(chunk)
        info = probe_media(cached)
        return BRollAsset(
            source="pexels",
            title=f"pexels_{vid_id}",
            path=cached,
            duration_sec=info.duration_sec,
            width=info.width or 1920,
            height=info.height or 1080,
            orientation=_classify_orientation(info.width or 1920, info.height or 1080),
        )
    return None


def _generate_procedural_broll(
    keywords: str,
    duration_sec: float,
    width: int,
    height: int,
    cache_dir: Path,
) -> BRollAsset:
    """Offline fallback: synthesize a clean animated motion gradient B-roll clip via FFmpeg."""
    width = max(2, int(width) - (int(width) % 2))
    height = max(2, int(height) - (int(height) % 2))
    slug = hashlib.md5(f"{keywords}_{width}x{height}_{round(duration_sec, 1)}".encode()).hexdigest()[:10]
    out_path = cache_dir / f"procedural_broll_{slug}.mp4"
    if not out_path.is_file():
        dur = max(1.0, round(duration_sec, 2))
        run_ffmpeg_adaptive_encode(
            [
                "-y",
                "-f",
                "lavfi",
                "-i",
                f"gradients=s={width}x{height}:r=30:d={dur}:c0=#1e1b4b:c1=#0f172a:c2=#312e81:speed=0.4",
            ],
            [str(out_path)],
            quality="ultrafast",
            crf=22,
            long_edge=max(width, height),
        )
    return BRollAsset(
        source="procedural",
        title=f"B-Roll: {keywords}",
        path=out_path,
        duration_sec=max(1.0, duration_sec),
        width=width,
        height=height,
        orientation=_classify_orientation(width, height),
    )


def _match_user_broll_pool(
    keywords: str,
    user_broll_pool: list[dict] | None,
    *,
    width: int,
    height: int,
    exclude_paths: set[str] | None = None,
    round_broll_usage: dict[str, int] | None = None,
) -> BRollAsset | None:
    if not user_broll_pool:
        return None
    tokens = _extract_broll_match_tokens(keywords)
    if not tokens:
        return None
    min_req = 2 if len(tokens) >= 2 else 1
    excl = exclude_paths or set()
    usage_map = round_broll_usage or {}

    scored: list[tuple[float, dict]] = []
    for item in user_broll_pool:
        if item.get("role") != "user_b_roll":
            continue
        fp = Path(str(item.get("file_path") or ""))
        if not fp.is_file():
            continue
        norm_fp = str(fp.resolve()).lower()
        if norm_fp in excl:
            continue
        haystack = " ".join(
            [
                str(item.get("filename", "")),
                str(item.get("description", "")),
                " ".join(item.get("tags") or []),
            ]
        )
        clip_words = _extract_broll_match_tokens(haystack)
        if _violates_broll_cross_genre(tokens, clip_words):
            continue
        # Strict whole-word match (NEVER substring match or 1-word generic filename hit!)
        hits = len(tokens & clip_words)
        if hits < min_req:
            continue
        prior_uses = int(usage_map.get(norm_fp, 0))
        eff_score = float(hits) * 2.0 - float(prior_uses) * 3.0
        scored.append((eff_score, item))
    if not scored:
        return None
    scored.sort(key=lambda pair: pair[0], reverse=True)
    _, best = scored[0]
    fp = Path(str(best["file_path"]))
    return BRollAsset(
        source="user_b_roll",
        title=str(best.get("filename", fp.stem)),
        path=fp,
        duration_sec=float(best.get("duration_sec") or 3.0),
        width=width,
        height=height,
        orientation=str(best.get("orientation") or _classify_orientation(width, height)),
    )


def resolve_broll_clip(
    keywords: str,
    *,
    ai_prompt: str | None = None,
    art_style: str = "photorealistic",
    user_broll_pool: list[dict] | None = None,
    project_raw_dir: Path | None = None,
    working_folder: Path | None = None,
    broll_folder: Path | None = None,
    comedy_memes_folder: Path | None = None,
    prefer_comedy_meme: bool = False,
    active_speaker_face_ids: set[str] | None = None,
    active_speaker_people: list[str] | None = None,
    cache_dir: Path | None = None,
    reference_image_path: Path | None = None,
    min_duration_sec: float = 2.0,
    width: int = 1920,
    height: int = 1080,
    allow_ai_generation: bool | None = None,
    enable_veo_broll: bool = False,
    theme_style_suffix: str = "",
    allow_procedural_fallback: bool = True,
    exclude_paths: set[str] | None = None,
    brand_context: str = "",
    company_name: str = "",
    allow_brand_reference_research: bool = True,
    spoken_transcript: str = "",
    preferred_library_file: str | None = None,
    round_broll_usage: dict[str, int] | None = None,
) -> BRollAsset | None:
    """Resolve B-roll: 3-Folder Vault (Working/B-Roll/Comedy Memes) -> user_b_roll -> local -> opt-in AI -> Pexels."""
    settings = get_settings()
    eff_allow_ai = get_billing_settings().allow_paid_ai_broll if allow_ai_generation is None else allow_ai_generation
    orientation = _classify_orientation(width, height)
    eff_cache_dir = cache_dir or (settings.storage_path / "stock_cache")
    eff_cache_dir.mkdir(parents=True, exist_ok=True)
    excluded_norm = {str(Path(p).resolve()).lower() for p in (exclude_paths or set()) if p}

    def _is_excluded(p: Path | None) -> bool:
        if p is None:
            return False
        try:
            return str(p.resolve()).lower() in excluded_norm
        except Exception:  # noqa: BLE001
            return False

    # 0. Self-contained 3-Folder Intelligence Vault (Working -> Shared B-Roll -> Comedy Memes, ₹0!)
    if working_folder or broll_folder or comedy_memes_folder:
        try:
            from app.services.folder_vault import search_vault_folders

            vault_hit = search_vault_folders(
                f"{keywords} {ai_prompt or ''}",
                working_folder=working_folder,
                broll_folder=broll_folder,
                comedy_memes_folder=comedy_memes_folder,
                prefer_comedy_meme=prefer_comedy_meme,
                active_speaker_face_ids=active_speaker_face_ids,
                active_speaker_people=active_speaker_people,
                exclude_paths=excluded_norm,
                round_broll_usage=round_broll_usage,
            )
            if vault_hit and Path(vault_hit.file_path).is_file() and not _is_excluded(Path(vault_hit.file_path)):
                if round_broll_usage is not None:
                    rk = str(Path(vault_hit.file_path).resolve()).lower()
                    round_broll_usage[rk] = int(round_broll_usage.get(rk, 0)) + 1
                src_tag = (
                    "comedy_meme"
                    if vault_hit.folder_category == "comedy_memes"
                    else f"vault_{vault_hit.folder_category}"
                )
                return BRollAsset(
                    source=src_tag,
                    title=vault_hit.filename,
                    path=Path(vault_hit.file_path),
                    duration_sec=max(1.0, float(vault_hit.duration_sec or min_duration_sec)),
                    width=vault_hit.width or width,
                    height=vault_hit.height or height,
                    orientation=vault_hit.orientation or orientation,
                    insert_mode=vault_hit.recommended_insert_mode,
                    volume_db=float(vault_hit.default_volume_db),
                    source_start_sec=float(vault_hit.best_start_sec or 0.0),
                )
        except Exception:  # noqa: BLE001
            pass

    # 1. Explicitly uploaded user_b_roll clips in this project (strict whole-word + cross-genre + rotation guarded!)
    user_hit = _match_user_broll_pool(
        f"{keywords} {ai_prompt or ''}",
        user_broll_pool,
        width=width,
        height=height,
        exclude_paths=excluded_norm,
        round_broll_usage=round_broll_usage,
    )
    if user_hit and not _is_excluded(user_hit.path):
        if round_broll_usage is not None:
            k_u = str(user_hit.path.resolve()).lower()
            round_broll_usage[k_u] = int(round_broll_usage.get(k_u, 0)) + 1
        return user_hit

    # 2. Matching video clips already in the same project's raw/ folder (excluding current A-roll & already-used clips!)
    if project_raw_dir and project_raw_dir.is_dir():
        proj_hits = [
            h
            for h in search_local_stock(
                keywords,
                orientation=orientation,
                min_duration_sec=min_duration_sec,
                stock_dir=project_raw_dir,
            )
            if not _is_excluded(h.path)
        ]
        if proj_hits:
            return proj_hits[0]

    # 3. Shared local_stock library
    local_hits = [
        h
        for h in search_local_stock(keywords, orientation=orientation, min_duration_sec=min_duration_sec)
        if not _is_excluded(h.path)
    ]
    if local_hits:
        return local_hits[0]

    # 3.4 Brand / Product Reference Image Auto-Research & Source-Folder Cache (`<working_folder>/_ai_brand_references/`)
    # When a prompt depicts a real-world brand/vehicle (e.g. "VinFast car"), fetch & cache an authentic reference photo
    # so BOTH Gemini AI Image AND Gemini Omni Moving Video render the REAL brand design + logo!
    effective_ref_path = reference_image_path
    effective_logo_path: Path | None = None
    ref_entity_name: str | None = None
    ref_entity_slug: str | None = None
    ref_visual_desc: str = ""
    if eff_allow_ai and allow_brand_reference_research and effective_ref_path is None:
        try:
            from app.services.brand_reference_engine import research_and_cache_brand_reference

            brand_ref = research_and_cache_brand_reference(
                ai_prompt or keywords,
                keywords=keywords,
                transcript_context=brand_context,
                company_name=company_name,
                working_folder=working_folder,
                broll_folder=broll_folder,
                cache_dir=eff_cache_dir,
                allow_web_research=True,
            )
            if brand_ref is not None and brand_ref.image_path.is_file():
                effective_ref_path = brand_ref.image_path
                effective_logo_path = brand_ref.logo_image_path
                ref_entity_name = brand_ref.entity_name
                ref_entity_slug = brand_ref.brand_slug
                ref_visual_desc = brand_ref.visual_description
        except Exception:  # noqa: BLE001
            pass

    # 3.45 Direct reuse when Creative Director explicitly selected a saved file from `existing_ai_broll_catalog` (₹0!)
    ai_vid_lib_dir = resolve_ai_video_library_dir(broll_folder=broll_folder, working_folder=working_folder)
    ai_lib_dir = resolve_ai_image_library_dir(broll_folder=broll_folder, working_folder=working_folder)
    pref_name = Path(str(preferred_library_file or "")).name if preferred_library_file else ""
    if pref_name:
        if ai_vid_lib_dir is not None:
            pref_vid = ai_vid_lib_dir / pref_name
            if pref_vid.is_file() and pref_vid.stat().st_size >= 1024 and not _is_excluded(pref_vid):
                try:
                    v_info = probe_media(pref_vid)
                    vdur = float(v_info.duration_sec or min_duration_sec)
                    vw, vh = v_info.width or width, v_info.height or height
                except Exception:  # noqa: BLE001
                    vdur, vw, vh = max(min_duration_sec, 4.0), width, height
                record_cache_hit(
                    stage="ai_broll_veo_video",
                    model=settings.gemini_model_veo,
                    saved_usd=0.60,
                    note=f"Director explicitly reused saved AI video: {pref_vid.name}",
                )
                return BRollAsset(
                    source="ai_veo_video",
                    title=f"Veo B-Roll (Reused): {(ai_prompt or keywords)[:40]}",
                    path=pref_vid,
                    duration_sec=vdur,
                    width=vw,
                    height=vh,
                    orientation=orientation,
                    reused_from_library=True,
                )
        if ai_lib_dir is not None:
            pref_img = ai_lib_dir / pref_name
            if pref_img.is_file() and not _is_excluded(pref_img):
                dur_img = max(2.0, min(10.0, round(max(min_duration_sec + 0.5, 2.5), 1)))
                mp4_pref = eff_cache_dir / f"ai_reuse_{pref_img.stem}_{width}x{height}_{dur_img:.1f}s.mp4"
                if not mp4_pref.is_file():
                    try:
                        _animate_image_to_broll_clip(
                            pref_img, mp4_pref, duration_sec=dur_img, width=width, height=height
                        )
                    except Exception:  # noqa: BLE001
                        mp4_pref = None  # type: ignore[assignment]
                if mp4_pref is not None and mp4_pref.is_file() and not _is_excluded(mp4_pref):
                    record_cache_hit(
                        stage="ai_broll_image",
                        model=settings.gemini_model_image,
                        saved_usd=0.036,
                        note=f"Director explicitly reused saved AI image: {pref_img.name}",
                    )
                    return BRollAsset(
                        source="ai_generated",
                        title=f"AI B-Roll (Reused): {(ai_prompt or keywords)[:40]}",
                        path=mp4_pref,
                        duration_sec=dur_img,
                        width=width,
                        height=height,
                        orientation=orientation,
                        image_path=pref_img,
                        reused_from_library=True,
                    )

    # 3.5 Always check previously saved `<B-Roll>/AI_Generated_Videos/` FIRST (₹0 reuse even when Veo toggle is off!)
    if ai_vid_lib_dir is not None:
        saved_veo = find_similar_ai_video_in_library(
            ai_prompt or keywords,
            library_dir=ai_vid_lib_dir,
            aspect=_aspect_ratio_str(width, height),
            required_reference_entity=ref_entity_slug,
            spoken_transcript=spoken_transcript,
            exclude_paths=excluded_norm,
        )
        if saved_veo is not None and not _is_excluded(saved_veo[0]):
            v_mp4, v_sim, v_meta = saved_veo
            try:
                v_info = probe_media(v_mp4)
                vdur = float(v_info.duration_sec or v_meta.get("duration_sec") or min_duration_sec)
                vw, vh = v_info.width or width, v_info.height or height
            except Exception:  # noqa: BLE001
                vdur, vw, vh = max(min_duration_sec, 4.0), width, height
            record_cache_hit(
                stage="ai_broll_veo_video",
                model=str(v_meta.get("model") or settings.gemini_model_veo),
                saved_usd=0.60,
                note=f"Reused saved Veo moving B-roll ({v_sim:.0%} match): {v_mp4.name}",
            )
            return BRollAsset(
                source="ai_veo_video",
                title=f"Veo B-Roll (Reused): {(ai_prompt or keywords)[:40]}",
                path=v_mp4,
                duration_sec=vdur,
                width=vw,
                height=vh,
                orientation=orientation,
                reused_from_library=True,
            )

    # 4. AI Image (Tier 1: 2.5D Ken Burns) + Optional Veo Video (Tier 2: saved in AI_Generated_Videos/)
    if eff_allow_ai:
        ai_hit = generate_ai_broll_clip(
            ai_prompt or keywords,
            art_style=art_style,
            duration_sec=max(min_duration_sec + 0.5, 2.5),
            width=width,
            height=height,
            cache_dir=eff_cache_dir,
            ai_image_library_dir=ai_lib_dir,
            reference_image_path=effective_ref_path,
            logo_image_path=effective_logo_path,
            reference_entity_name=ref_entity_name,
            reference_entity_slug=ref_entity_slug,
            reference_visual_description=ref_visual_desc,
            theme_style_suffix=theme_style_suffix,
            spoken_transcript=spoken_transcript,
            exclude_paths=excluded_norm,
        )
        if enable_veo_broll:
            eff_vid_lib = ai_vid_lib_dir or (eff_cache_dir / _AI_VIDEO_LIBRARY_SUBDIR)
            veo_hit = generate_veo_broll_clip(
                ai_prompt or keywords,
                duration_sec=max(4.0, min(8.0, min_duration_sec + 0.8)),
                width=width,
                height=height,
                ai_video_library_dir=eff_vid_lib,
                seed_image_path=ai_hit.image_path if ai_hit else effective_ref_path,
                theme_style_suffix=theme_style_suffix,
                reference_entity=ref_entity_slug,
                spoken_transcript=spoken_transcript,
                exclude_paths=excluded_norm,
            )
            if veo_hit is not None:
                return veo_hit
        if ai_hit:
            return ai_hit

    pexels_hit = _search_pexels(
        keywords, orientation=orientation, min_duration_sec=min_duration_sec, cache_dir=eff_cache_dir
    )
    if pexels_hit:
        return pexels_hit

    if allow_procedural_fallback:
        return _generate_procedural_broll(keywords, max(min_duration_sec + 0.5, 2.5), width, height, eff_cache_dir)
    return None
