"""Regression tests for cross-variation AI B-roll reuse (transcript, concepts, style tolerance, & catalog)."""

from __future__ import annotations

from pathlib import Path

from PIL import Image

from app.services.broll_engine import (
    compute_broll_reuse_score,
    find_similar_ai_image_in_library,
    find_similar_ai_video_in_library,
    generate_ai_broll_clip,
    list_saved_ai_broll_catalog,
    resolve_ai_image_library_dir,
    resolve_ai_video_library_dir,
    resolve_broll_clip,
    save_ai_image_prompt_metadata,
    save_ai_video_prompt_metadata,
)


def _write_png(path: Path, color: tuple[int, int, int] = (40, 90, 160)) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (540, 960), color).save(path)


def _write_dummy_mp4(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"\x00\x00\x00\x18ftypmp42" + b"\x00" * 4096)


def test_spoken_transcript_reuses_ai_video_and_image_even_with_paraphrased_prompt_and_different_style(
    tmp_path: Path,
) -> None:
    """Variation 2 paraphrasing the prompt + picking another art_style MUST reuse Variation 1's saved B-roll."""
    broll_dir = tmp_path / "B-Roll_Highlights"
    img_lib = resolve_ai_image_library_dir(broll_folder=broll_dir)
    vid_lib = resolve_ai_video_library_dir(broll_folder=broll_dir)
    assert img_lib is not None and vid_lib is not None

    saved_img = img_lib / "ai_timeline_v1.png"
    saved_vid = vid_lib / "ai_timeline_v1.mp4"
    _write_png(saved_img)
    _write_dummy_mp4(saved_vid)

    spoken_v1 = "This entire video was completely edited by AI, not by a human editor."
    save_ai_image_prompt_metadata(
        img_lib,
        image_path=saved_img,
        prompt="futuristic glowing neural processor automating digital video timeline",
        enriched_prompt="futuristic glowing neural processor automating digital video timeline",
        aspect="9:16",
        art_style="photorealistic",
        model="gemini-nano-banana-2.1",
        spoken_transcript=spoken_v1,
    )
    save_ai_video_prompt_metadata(
        vid_lib,
        video_path=saved_vid,
        prompt="futuristic glowing neural processor automating digital video timeline",
        enriched_prompt="smooth camera glide over glowing AI timeline",
        aspect="9:16",
        model="gemini-omni-1.2-flash",
        duration_sec=4.0,
        source_image=saved_img.name,
        spoken_transcript=spoken_v1,
    )

    # Variation 2 invents a totally different visual metaphor & art_style for the SAME spoken sentence!
    img_hit = find_similar_ai_image_in_library(
        "sleek dark desk with holographic workspace cutting clips automatically",
        library_dir=img_lib,
        aspect="9:16",
        art_style="editorial_film",
        spoken_transcript="This video was completely edited by AI, not by a human editor",
        allow_semantic_ai_match=False,
    )
    assert img_hit is not None
    assert img_hit[0] == saved_img

    vid_hit = find_similar_ai_video_in_library(
        "sleek dark desk with holographic workspace cutting clips automatically",
        library_dir=vid_lib,
        aspect="9:16",
        spoken_transcript="This video was completely edited by AI, not by a human editor",
        allow_semantic_ai_match=False,
    )
    assert vid_hit is not None
    assert vid_hit[0] == saved_vid


def test_concept_synonym_matching_bridges_paraphrased_ev_showroom_prompts() -> None:
    """Paraphrases like 'EV scooter dealership' <-> 'electric two-wheeler showroom' should score well above 0.44."""
    score, shared_n, _ = compute_broll_reuse_score(
        "modern EV scooter dealership floor",
        "bright electric two-wheeler showroom display",
    )
    assert shared_n >= 2
    assert score >= 0.50


def test_lifestyle_vlog_speaker_ref_still_reuses_saved_ai_image_library(tmp_path: Path, monkeypatch) -> None:
    """Passing a speaker ref frame in lifestyle_vlog mode must NOT bypass AI_Generated_Images reuse."""
    broll_dir = tmp_path / "B-Roll_Highlights"
    img_lib = resolve_ai_image_library_dir(broll_folder=broll_dir)
    assert img_lib is not None
    saved_img = img_lib / "ev_factory_floor.png"
    speaker_ref = tmp_path / "ref_evt_1.jpg"
    _write_png(saved_img)
    _write_png(speaker_ref, (120, 80, 60))

    save_ai_image_prompt_metadata(
        img_lib,
        image_path=saved_img,
        prompt="electric scooter manufacturing assembly workshop",
        enriched_prompt="electric scooter manufacturing assembly workshop",
        aspect="9:16",
        art_style="photorealistic",
        model="gemini-nano-banana-2.1",
        spoken_transcript="we are into electric two-wheeler sales and manufacturing",
    )

    def _fake_animate(img_p: Path, out_mp4: Path, **_kwargs) -> Path:
        _write_dummy_mp4(out_mp4)
        return out_mp4

    monkeypatch.setattr("app.services.broll_engine._animate_image_to_broll_clip", _fake_animate)

    asset = generate_ai_broll_clip(
        "modern EV bike production factory plant",
        art_style="photorealistic",
        duration_sec=3.0,
        width=720,
        height=1280,
        cache_dir=tmp_path / "cache",
        ai_image_library_dir=img_lib,
        reference_image_path=speaker_ref,
        spoken_transcript="we are into electric two-wheeler sales and manufacturing",
    )
    assert asset is not None
    assert asset.reused_from_library is True
    assert asset.image_path == saved_img


def test_catalog_listing_and_explicit_preferred_library_file_reuse(tmp_path: Path) -> None:
    """Creative Director catalog exposes saved videos/images and `preferred_library_file` binds them at ₹0."""
    broll_dir = tmp_path / "B-Roll_Highlights"
    vid_lib = resolve_ai_video_library_dir(broll_folder=broll_dir)
    assert vid_lib is not None
    saved_vid = vid_lib / "skandaa_showroom_demo.mp4"
    _write_dummy_mp4(saved_vid)

    save_ai_video_prompt_metadata(
        vid_lib,
        video_path=saved_vid,
        prompt="Skandaa electric scooter showroom reveal",
        enriched_prompt="Skandaa electric scooter showroom reveal",
        aspect="9:16",
        model="gemini-omni-1.2-flash",
        duration_sec=4.5,
        spoken_transcript="Welcome to Skandaa electric two wheelers",
    )

    cat = list_saved_ai_broll_catalog(broll_folder=broll_dir, aspect="9:16")
    assert len(cat) == 1
    assert cat[0]["file_name"] == "skandaa_showroom_demo.mp4"
    assert cat[0]["media_type"] == "video"
    assert "Skandaa" in cat[0]["spoken_transcript"]

    hit = resolve_broll_clip(
        "scooter reveal",
        ai_prompt="showroom shot",
        broll_folder=broll_dir,
        cache_dir=tmp_path / "cache",
        width=720,
        height=1280,
        allow_ai_generation=False,
        allow_procedural_fallback=False,
        preferred_library_file="skandaa_showroom_demo.mp4",
    )
    assert hit is not None
    assert hit.path == saved_vid
    assert hit.reused_from_library is True

    # Excluding it inside the same video prevents duplicate reuse within the same video!
    hit_excl = resolve_broll_clip(
        "scooter reveal",
        ai_prompt="showroom shot",
        broll_folder=broll_dir,
        cache_dir=tmp_path / "cache",
        width=720,
        height=1280,
        allow_ai_generation=False,
        allow_procedural_fallback=False,
        preferred_library_file="skandaa_showroom_demo.mp4",
        exclude_paths={str(saved_vid)},
    )
    assert hit_excl is None
