"""Tests for Face Directory Rename (`Person_Name__Business_Vertical.jpg`), B-Roll Face Linking & Zero Dummy Text."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from app.core.hyperframes_presets_lib import draw_neon_repo_list_rgba
from app.core.render_primitives import EffectRenderContext
from app.schemas.composition import CompositionEvent, EventPosition
from app.services.face_library import (
    FaceDirectoryIndex,
    FaceIdentityEntry,
    compute_face_embedding,
    rename_face_identity,
    resolve_faces_folder,
    save_face_directory,
    sync_faces_folder_from_disk,
    tag_folder_clips_with_faces,
)
from app.services.folder_vault import (
    FolderVaultIndex,
    VaultClipEntry,
    _write_folder_index,
    folder_intel_dir,
    search_vault_folders,
)


def test_face_rename_updates_disk_filename_and_links_broll_by_speaker(tmp_path: Path) -> None:
    working = tmp_path / "BNI_Hyundai_Shoot"
    broll = tmp_path / "Shared_B_Rolls"
    working.mkdir()
    broll.mkdir()

    # Auto-resolved Faces Folder sits cleanly right beside Working Folder!
    faces_dir = resolve_faces_folder(working_folder=working)
    assert faces_dir.parent == tmp_path
    assert faces_dir.name == "Faces_Directory"

    # Create a portrait crop file + register an unlabeled face
    raw_img = np.full((120, 120, 3), (180, 140, 110), dtype=np.uint8)
    cv2.circle(raw_img, (40, 45), 8, (40, 30, 25), -1)
    cv2.circle(raw_img, (80, 45), 8, (40, 30, 25), -1)
    unlabeled_p = faces_dir / "Unlabeled_Face_01.jpg"
    cv2.imwrite(str(unlabeled_p), raw_img)

    # Create two B-roll files (clip A has the speaker's face, clip B does not)
    clip_a = broll / "stage_applause.mp4"
    clip_b = broll / "generic_hall.mp4"
    clip_a.write_bytes(b"fake_mp4_a")
    clip_b.write_bytes(b"fake_mp4_b")

    broll_intel = folder_intel_dir(broll)
    _write_folder_index(
        FolderVaultIndex(
            folder_path=str(broll),
            folder_category="broll",
            intel_dir=str(broll_intel),
            total_clips=2,
            clips=[
                VaultClipEntry(
                    clip_id="bro_a",
                    fingerprint="fp_a",
                    filename=clip_a.name,
                    file_path=str(clip_a),
                    folder_category="broll",
                    usable_as_broll=True,
                    visual_summary="Business presentation moment",
                ),
                VaultClipEntry(
                    clip_id="bro_b",
                    fingerprint="fp_b",
                    filename=clip_b.name,
                    file_path=str(clip_b),
                    folder_category="broll",
                    usable_as_broll=True,
                    visual_summary="Empty conference hall chairs",
                ),
            ],
        ),
        broll_intel,
    )

    emb = compute_face_embedding(raw_img)
    save_face_directory(
        FaceDirectoryIndex(
            faces_folder=str(faces_dir),
            faces=[
                FaceIdentityEntry(
                    face_id="face_kavin",
                    filename=unlabeled_p.name,
                    file_path=str(unlabeled_p),
                    embedding=emb,
                    matched_clip_paths=[str(clip_a)],
                )
            ],
        )
    )

    # Rename via API service -> renames file on disk to `Dr_Kavin_Karthik__Dentist.jpg`!
    renamed = rename_face_identity(
        faces_dir,
        "face_kavin",
        person_name="Dr Kavin Karthik",
        business_vertical="Dentist",
        working_folder=working,
        broll_folder=broll,
    )
    assert renamed.filename == "Dr_Kavin_Karthik__Dentist.jpg"
    assert (faces_dir / "Dr_Kavin_Karthik__Dentist.jpg").is_file()
    assert not unlabeled_p.exists()

    # Re-sync from disk parses Person Name & Business Vertical straight from filename!
    reloaded = sync_faces_folder_from_disk(faces_dir)
    assert reloaded.faces[0].person_name == "Dr Kavin Karthik"
    assert reloaded.faces[0].business_vertical == "Dentist"

    # Searching B-roll while speaker `face_kavin` is on screen links `stage_applause.mp4` automatically!
    tag_folder_clips_with_faces(reloaded, broll_folder=broll)
    hit = search_vault_folders(
        "conference hall",
        broll_folder=broll,
        active_speaker_face_ids={"face_kavin"},
        active_speaker_people=["Dr Kavin Karthik (Dentist)"],
    )
    assert hit is not None
    assert hit.filename == "stage_applause.mp4"
    assert "Dr Kavin Karthik (Dentist)" in hit.detected_people


def test_neon_repo_list_never_renders_dummy_hook_fast_or_blocks_lower_half() -> None:
    """Ensure dummy placeholders ('Hook Fast', 'SUMMARY BELOW') are stripped and card stays compact in upper band."""
    canvas = Image.new("RGBA", (1080, 1920), (0, 0, 0, 0))
    ctx = EffectRenderContext(width=1080, height=1920, fps=30.0, duration_sec=3.0)
    ev = CompositionEvent(
        event_id="evt_list",
        effect_id="neon_repo_list_card",
        track="motion_graphics",
        start_sec=0.0,
        end_sec=3.0,
        position=EventPosition(anchor="top_band", x_norm=0.5, y_norm=0.16),
        parameters={
            "headline": "DRIVING SAFETY",
            "highlight_line": "SUMMARY BELOW",
            "items": ["Hook Fast", "Crisp Cuts", "Glass Captions", "Smart B-Roll", "Clean Audio"],
        },
    )
    draw_neon_repo_list_rgba(canvas, 0.6, 18, ev, ctx)
    alpha = np.asarray(canvas, dtype=np.uint8)[:, :, 3]
    # Compact upper-band card: speaker's face/torso area (below y=42%) must remain 100% unobstructed (alpha == 0)!
    assert int(alpha[int(1920 * 0.45) :, :].max()) == 0
    assert int((alpha[: int(1920 * 0.40), :] > 40).sum()) > 1000
