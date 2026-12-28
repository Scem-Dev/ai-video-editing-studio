"""Regression tests for B-Roll Library Manager (list, delete file+metadata+cache, index existing, & edit)."""

from __future__ import annotations

import json
from pathlib import Path

from PIL import Image

from app.services.broll_engine import (
    _AI_IMAGE_PROMPTS_FILE,
    _AI_VIDEO_PROMPTS_FILE,
    resolve_ai_image_library_dir,
    resolve_ai_video_library_dir,
    save_ai_image_prompt_metadata,
    save_ai_video_prompt_metadata,
)
from app.services.broll_library_manager import (
    delete_broll_library_items,
    index_existing_broll_library,
    list_broll_library_items,
    update_broll_library_item_metadata,
)


def _write_png(path: Path, color: tuple[int, int, int] = (20, 90, 140)) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (540, 960), color).save(path)


def _write_mp4(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"\x00\x00\x00\x18ftypmp42" + b"\x00" * 4096)


def test_list_and_delete_broll_cleans_file_metadata_and_derived_cache(tmp_path: Path) -> None:
    """Deleting a bad AI image/video removes the file, its JSON prompt record, and derived Ken Burns cache."""
    broll_dir = tmp_path / "B-Roll_Highlights"
    cache_dir = tmp_path / "broll_cache"
    cache_dir.mkdir(parents=True)

    img_dir = resolve_ai_image_library_dir(broll_folder=broll_dir)
    vid_dir = resolve_ai_video_library_dir(broll_folder=broll_dir)
    assert img_dir is not None and vid_dir is not None

    bad_img = img_dir / "bad_scooter_a1b2c3d4.png"
    good_img = img_dir / "good_showroom_e5f60718.png"
    bad_vid = vid_dir / "bad_motion_99aa11bb.mp4"
    _write_png(bad_img)
    _write_png(good_img, (180, 90, 30))
    _write_mp4(bad_vid)

    # Create derived cached Ken Burns MP4 that must also be purged when `bad_img` is deleted
    derived_mp4 = cache_dir / "ai_reuse_bad_scooter_a1b2c3d4_720x1280_3.0s.mp4"
    _write_mp4(derived_mp4)

    save_ai_image_prompt_metadata(
        img_dir,
        image_path=bad_img,
        prompt="generic unbranded scooter",
        enriched_prompt="generic unbranded scooter",
        aspect="9:16",
        art_style="photorealistic",
        model="gemini-nano-banana-2.1",
        spoken_transcript="electric scooter",
    )
    save_ai_image_prompt_metadata(
        img_dir,
        image_path=good_img,
        prompt="Skandaa electric scooter showroom",
        enriched_prompt="Skandaa electric scooter showroom",
        aspect="9:16",
        art_style="photorealistic",
        model="gemini-nano-banana-2.1",
        spoken_transcript="welcome to Skandaa showroom",
    )
    save_ai_video_prompt_metadata(
        vid_dir,
        video_path=bad_vid,
        prompt="glitched motion clip",
        enriched_prompt="glitched motion clip",
        aspect="9:16",
        model="gemini-omni-1.2-flash",
        duration_sec=4.0,
    )

    listed = list_broll_library_items(broll_folder=broll_dir)
    assert listed["counts"]["total"] == 3
    assert listed["counts"]["ai_images"] == 2
    assert listed["counts"]["ai_videos"] == 1

    # Also test security boundary: external path outside broll_dir MUST be blocked!
    outside_file = tmp_path / "do_not_delete.txt"
    outside_file.write_text("safe", encoding="utf-8")

    res = delete_broll_library_items(
        [str(bad_img), str(bad_vid), str(outside_file)],
        broll_folder=broll_dir,
        cache_dirs=[cache_dir],
    )
    assert res["deleted_count"] == 2
    assert res["cleaned_metadata_entries"] == 2
    assert res["cleaned_cache_files"] == 1
    assert len(res["errors"]) == 1
    assert outside_file.is_file()
    assert not bad_img.exists()
    assert not bad_vid.exists()
    assert not derived_mp4.exists()
    assert good_img.is_file()

    # Verify JSON metadata indices were scrubbed cleanly
    img_idx = json.loads((img_dir / _AI_IMAGE_PROMPTS_FILE).read_text(encoding="utf-8"))
    assert [it["image_file"] for it in img_idx["images"]] == ["good_showroom_e5f60718.png"]
    vid_idx = json.loads((vid_dir / _AI_VIDEO_PROMPTS_FILE).read_text(encoding="utf-8"))
    assert vid_idx["videos"] == []


def test_index_existing_brolls_creates_reusable_metadata_and_allows_editing(tmp_path: Path) -> None:
    """Unindexed existing AI images & videos get metadata generated so they become reusable immediately."""
    broll_dir = tmp_path / "B-Roll_Highlights"
    img_dir = resolve_ai_image_library_dir(broll_folder=broll_dir)
    vid_dir = resolve_ai_video_library_dir(broll_folder=broll_dir)
    assert img_dir is not None and vid_dir is not None

    orphan_img = img_dir / "skandaa_electric_scooter_showroom_1234abcd.png"
    orphan_vid = vid_dir / "ev_factory_assembly_line_5678ef90.mp4"
    _write_png(orphan_img)
    _write_mp4(orphan_vid)

    before = list_broll_library_items(broll_folder=broll_dir)
    assert before["counts"]["total"] == 2
    assert before["counts"]["missing_metadata"] == 2

    idx_res = index_existing_broll_library(
        broll_folder=broll_dir,
        company_name="Skandaa",
        business_vertical="Electric Two-Wheeler Sales & Manufacturing",
        allow_vision=False,
    )
    assert idx_res["indexed_images"] == 1
    assert idx_res["indexed_videos"] == 1

    after = list_broll_library_items(broll_folder=broll_dir)
    assert after["counts"]["missing_metadata"] == 0

    # User edits metadata inline to refine when the image should be reused
    upd = update_broll_library_item_metadata(
        file_path=str(orphan_img),
        prompt="Skandaa electric scooter displayed in bright modern showroom",
        spoken_transcript="we are into electric two-wheeler sales and manufacturing",
        tags=["skandaa", "scooter", "showroom", "ev"],
        broll_folder=broll_dir,
    )
    assert upd["updated"] is True

    final_list = list_broll_library_items(broll_folder=broll_dir)
    img_item = next(it for it in final_list["items"] if it["filename"] == orphan_img.name)
    assert "Skandaa electric scooter" in img_item["prompt"]
    assert "two-wheeler" in img_item["spoken_transcript"]
    assert "concept_ev_scooter" in img_item["concept_tags"]
