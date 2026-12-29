"""Tests for automatic external drive-letter remapping and portable project discovery."""

from __future__ import annotations

import json
from pathlib import Path

from fastapi.testclient import TestClient
from sqlalchemy.orm import sessionmaker

from app.core import drive_resolver
from app.core.drive_resolver import (
    PROJECT_MANIFEST_FILENAME,
    DriveMount,
    discover_external_projects,
    reconcile_all_projects_drives,
    reconcile_project_drives,
    resolve_path_across_drives,
    rewrite_drive_in_string,
    rewrite_paths_in_json_obj,
    split_windows_drive,
)
from app.core.storage import StorageManager, register_project_workspace_dir
from app.db.database import build_engine, init_db
from app.db.models import ArtifactVersion, MediaAsset, Project
from app.services.autopilot import load_autopilot_checkpoint, load_preview_manifest
from app.services.brand_profiles import list_brand_profiles, upsert_brand_profile
from app.services.face_library import FaceDirectoryIndex, FaceIdentityEntry, load_face_directory, save_face_directory
from app.services.folder_vault import (
    FolderVaultIndex,
    VaultClipEntry,
    VaultSceneSegment,
    _write_folder_index,
    load_folder_vault_index,
)


def _build_test_session(tmp_path: Path):
    db_file = tmp_path / "drive_test.db"
    eng = build_engine(f"sqlite:///{db_file}")
    init_db(eng)
    return eng, sessionmaker(bind=eng, autoflush=False, autocommit=False, expire_on_commit=False)


def test_split_windows_drive_and_rewrite_preserves_non_paths() -> None:
    assert split_windows_drive(r"H:\tiral\Expo\clip1.mp4") == ("H:", "tiral/Expo/clip1.mp4")
    assert split_windows_drive("h:/tiral/Expo/clip1.mp4") == ("H:", "tiral/Expo/clip1.mp4")
    assert split_windows_drive("/unix/path") is None

    assert rewrite_drive_in_string(r"H:\tiral\Expo\clip.mp4", "H:", "E:") == r"E:\tiral\Expo\clip.mp4"
    assert rewrite_drive_in_string("h:/tiral/Expo/clip.mp4", "H:", "E:") == "E:/tiral/Expo/clip.mp4"
    # Must NEVER corrupt URLs or words ending in 'h:'
    assert rewrite_drive_in_string("https://example.com/path", "H:", "E:") == "https://example.com/path"
    assert rewrite_drive_in_string("HIGH: 100%", "H:", "E:") == "HIGH: 100%"

    obj = {
        "a": r"H:\shoot\clip.mp4",
        "b": ["h:/shoot/sub/proxy.mp4", "https://example.com"],
        "nested": {"path": r"H:\shoot\final.mp4", "score": 9.5},
    }
    rewritten, changed = rewrite_paths_in_json_obj(obj, [("H:", "E:")])
    assert changed is True
    assert rewritten["a"] == r"E:\shoot\clip.mp4"
    assert rewritten["b"][0] == "E:/shoot/sub/proxy.mp4"
    assert rewritten["b"][1] == "https://example.com"
    assert rewritten["nested"]["path"] == r"E:\shoot\final.mp4"


def test_reconcile_project_remaps_all_db_rows_and_json_files_when_drive_letter_changes(tmp_path: Path) -> None:
    eng, SessionCls = _build_test_session(tmp_path)
    try:
        # Simulate external HDD originally created as H:, now mounted at virtual root `drive_E` ("E:")
        drive_e_root = tmp_path / "drive_E"
        ws_e = drive_e_root / "tiral" / "Expo" / "_ai_studio_data" / "trial_4394ba6f"
        for sub in ("raw", "proxies", "synced", "artifacts", "renders", "clip_intel"):
            (ws_e / sub).mkdir(parents=True)

        broll_e = drive_e_root / "tiral" / "broll"
        broll_e.mkdir(parents=True)
        faces_e = drive_e_root / "tiral" / "Faces_Directory"
        faces_e.mkdir(parents=True)

        clip_e = drive_e_root / "tiral" / "Expo" / "CAM01.mp4"
        clip_e.write_bytes(b"video_bytes")
        proxy_e = ws_e / "proxies" / "CAM01_proxy.mp4"
        proxy_e.write_bytes(b"proxy_bytes")
        render_e = ws_e / "renders" / "a_roll_v1.mp4"
        render_e.write_bytes(b"render_bytes")

        # Artifact JSON + checkpoint + preview manifest still contain old `H:\...` paths!
        mc_json = ws_e / "artifacts" / "master_cut_v1.json"
        mc_json.write_text(
            json.dumps(
                {
                    "project_id": "proj_4394ba6fc17f",
                    "clips": [{"source_path": r"H:\tiral\Expo\CAM01.mp4"}],
                    "output_path": r"H:\tiral\Expo\_ai_studio_data\trial_4394ba6f\renders\a_roll_v1.mp4",
                }
            ),
            encoding="utf-8",
        )
        cp_json = ws_e / "autopilot_checkpoint.json"
        cp_json.write_text(
            json.dumps({"status": "interrupted", "final_path": r"H:\tiral\Expo\Final_Edited_Videos\short1.mp4"}),
            encoding="utf-8",
        )
        pm_json = ws_e / "autopilot_preview_manifest.json"
        pm_json.write_text(
            json.dumps(
                {
                    "project_id": "proj_4394ba6fc17f",
                    "items": [
                        {
                            "short_id": "s1",
                            "preview_path": r"H:\tiral\Expo\_ai_studio_data\trial_4394ba6f\renders\a_roll_v1.mp4",
                        }
                    ],
                }
            ),
            encoding="utf-8",
        )

        mounts = [
            DriveMount(
                drive_letter="E:",
                root_path=drive_e_root,
                volume_serial="ABCD-1234",
                volume_label="EXT_SHOOT_HDD",
                drive_type="removable",
            )
        ]

        with SessionCls() as db:
            proj = Project(
                id="proj_4394ba6fc17f",
                name="trial",
                workspace_dir=r"H:\tiral\Expo\_ai_studio_data\trial_4394ba6f",
                broll_folder_path=r"H:\tiral\broll",
                faces_folder_path=r"H:\tiral\Faces_Directory",
            )
            db.add(proj)
            db.flush()
            asset = MediaAsset(
                project_id=proj.id,
                role="raw_video",
                filename="CAM01.mp4",
                original_path=r"H:\tiral\Expo\CAM01.mp4",
                proxy_path=r"H:\tiral\Expo\_ai_studio_data\trial_4394ba6f\proxies\CAM01_proxy.mp4",
            )
            art = ArtifactVersion(
                project_id=proj.id,
                artifact_type="master_cut",
                version=1,
                file_path=r"H:\tiral\Expo\_ai_studio_data\trial_4394ba6f\artifacts\master_cut_v1.json",
                metadata_json=json.dumps(
                    {"a_roll_path": r"H:\tiral\Expo\_ai_studio_data\trial_4394ba6f\renders\a_roll_v1.mp4"}
                ),
            )
            db.add_all([asset, art])
            db.commit()

            result = reconcile_project_drives(db, proj, mounts=mounts)
            assert result["remapped"] is True
            assert result["storage_available"] is True
            assert result["old_drive"] == "H:"
            assert result["new_drive"] == "E:"
            assert result["rewritten_json_files"] == 3

            db.refresh(proj)
            db.refresh(asset)
            db.refresh(art)

            assert Path(proj.workspace_dir).resolve() == ws_e.resolve()
            assert Path(proj.broll_folder_path).resolve() == broll_e.resolve()
            assert Path(proj.faces_folder_path).resolve() == faces_e.resolve()
            assert proj.workspace_volume_serial == "ABCD-1234"
            assert proj.workspace_volume_label == "EXT_SHOOT_HDD"

            assert Path(asset.original_path).resolve() == clip_e.resolve()
            assert Path(asset.proxy_path).resolve() == proxy_e.resolve()
            assert Path(art.file_path).resolve() == mc_json.resolve()

            # Verify JSON files inside workspace were cleanly rewritten to the new drive root
            mc_updated = json.loads(mc_json.read_text(encoding="utf-8"))
            assert Path(mc_updated["clips"][0]["source_path"]).resolve() == clip_e.resolve()
            assert Path(mc_updated["output_path"]).resolve() == render_e.resolve()

            art_meta = json.loads(art.metadata_json)
            assert Path(art_meta["a_roll_path"]).resolve() == render_e.resolve()

            # Verify portable manifest was written inside workspace
            manifest_p = ws_e / PROJECT_MANIFEST_FILENAME
            assert manifest_p.is_file()
            manifest_data = json.loads(manifest_p.read_text(encoding="utf-8"))
            assert manifest_data["project_id"] == "proj_4394ba6fc17f"
            assert manifest_data["volume_serial"] == "ABCD-1234"

            # Verify autopilot checkpoint & preview manifest load cleanly without errors
            st = StorageManager(root=tmp_path / "app_storage")
            cp_loaded = load_autopilot_checkpoint(proj.id, storage=st)
            assert cp_loaded is not None and cp_loaded["status"] == "interrupted"
            pm_loaded = load_preview_manifest(proj.id, storage=st)
            assert pm_loaded is not None and pm_loaded["items"][0]["preview_url"] is not None
    finally:
        register_project_workspace_dir("proj_4394ba6fc17f", None)
        eng.dispose()


def test_volume_serial_breaks_ties_when_two_drives_have_same_folder_structure(tmp_path: Path) -> None:
    drive_f = tmp_path / "drive_F"
    drive_g = tmp_path / "drive_G"
    (drive_f / "Shoots" / "Expo").mkdir(parents=True)
    (drive_g / "Shoots" / "Expo").mkdir(parents=True)

    mounts = [
        DriveMount(drive_letter="F:", root_path=drive_f, volume_serial="1111-1111", drive_type="removable"),
        DriveMount(drive_letter="G:", root_path=drive_g, volume_serial="9999-9999", drive_type="removable"),
    ]

    resolved, remapped, mount = resolve_path_across_drives(
        r"H:\Shoots\Expo",
        expect_dir=True,
        preferred_volume_serial="9999-9999",
        mounts=mounts,
    )
    assert remapped is True
    assert resolved == drive_g / "Shoots" / "Expo"
    assert mount is not None and mount.drive_letter == "G:"


def test_folder_vault_face_library_and_brand_profiles_self_heal_on_drive_change(
    tmp_path: Path, monkeypatch
) -> None:
    drive_f = tmp_path / "drive_F"
    broll_dir = drive_f / "tiral" / "broll"
    intel_dir = broll_dir / "_ai_studio_intel"
    intel_dir.mkdir(parents=True)
    clip_file = broll_dir / "car_shot.mp4"
    clip_file.write_bytes(b"fake_broll")
    thumb_file = intel_dir / "car_shot_thumb.jpg"
    thumb_file.write_bytes(b"thumb")

    # Write a FolderVaultIndex with OLD `H:\` paths inside the new drive F folder
    stale_idx = FolderVaultIndex(
        folder_path=r"H:\tiral\broll",
        folder_category="broll",
        intel_dir=r"H:\tiral\broll\_ai_studio_intel",
        total_clips=1,
        clips=[
            VaultClipEntry(
                clip_id="c1",
                fingerprint="fp1",
                filename="car_shot.mp4",
                file_path=r"H:\tiral\broll\car_shot.mp4",
                folder_category="broll",
                thumbnail_path=r"H:\tiral\broll\_ai_studio_intel\car_shot_thumb.jpg",
                scenes=[VaultSceneSegment(keyframe_path=r"H:\tiral\broll\_ai_studio_intel\car_shot_thumb.jpg")],
            )
        ],
    )
    _write_folder_index(stale_idx, intel_dir)

    # Write a FaceDirectoryIndex with OLD `H:\` paths inside drive F Faces folder
    faces_dir = drive_f / "tiral" / "Faces_Directory"
    faces_dir.mkdir(parents=True)
    face_img = faces_dir / "Raj__Automotive.jpg"
    face_img.write_bytes(b"jpg")
    stale_faces = FaceDirectoryIndex(
        faces_folder=r"H:\tiral\Faces_Directory",
        faces=[
            FaceIdentityEntry(
                face_id="f1",
                filename="Raj__Automotive.jpg",
                file_path=r"H:\tiral\Faces_Directory\Raj__Automotive.jpg",
                person_name="Raj",
                business_vertical="Automotive",
                is_named=True,
                matched_clip_paths=[r"H:\tiral\broll\car_shot.mp4"],
            )
        ],
    )
    (faces_dir / "faces_index.json").write_text(stale_faces.model_dump_json(indent=2), encoding="utf-8")

    mounts = [DriveMount(drive_letter="F:", root_path=drive_f, volume_serial="FACE-5678", drive_type="removable")]
    monkeypatch.setattr(drive_resolver, "list_mounted_drives", lambda: mounts)

    # 1. Folder vault self-heals even when called with the stale `H:\tiral\broll` path!
    healed_vault = load_folder_vault_index(r"H:\tiral\broll")
    assert healed_vault is not None
    assert Path(healed_vault.folder_path).resolve() == broll_dir.resolve()
    assert Path(healed_vault.clips[0].file_path).resolve() == clip_file.resolve()
    assert Path(healed_vault.clips[0].thumbnail_path).resolve() == thumb_file.resolve()

    # 2. Face directory self-heals when called with stale `H:\tiral\Faces_Directory`!
    healed_faces = load_face_directory(r"H:\tiral\Faces_Directory")
    assert Path(healed_faces.faces_folder).resolve() == faces_dir.resolve()
    assert Path(healed_faces.faces[0].file_path).resolve() == face_img.resolve()

    # 3. Brand profiles self-heal `default_broll_folder`!
    app_storage = tmp_path / "app_storage"
    upsert_brand_profile(
        {"name": "Skandaa", "default_broll_folder": r"H:\tiral\broll"},
        storage_root=app_storage,
    )
    brands = list_brand_profiles(storage_root=app_storage)
    assert len(brands) == 1
    assert Path(brands[0].default_broll_folder).resolve() == broll_dir.resolve()


def test_discover_external_projects_detects_existing_projects_on_remounted_or_new_drive(tmp_path: Path) -> None:
    eng, SessionCls = _build_test_session(tmp_path)
    try:
        drive_g = tmp_path / "drive_G"
        # Project A: NOT in SQLite at all, has manifest + artifact on external drive
        ws_a = drive_g / "ClientA" / "Shoot1" / "_ai_studio_data" / "Launch_Reel_11223344"
        (ws_a / "artifacts").mkdir(parents=True)
        (ws_a / "artifacts" / "transcript_v1.json").write_text(
            json.dumps({"audio_path": r"H:\ClientA\Shoot1\take1.mp4"}), encoding="utf-8"
        )
        (ws_a / PROJECT_MANIFEST_FILENAME).write_text(
            json.dumps(
                {
                    "project_id": "proj_11223344aabb",
                    "name": "Launch Reel",
                    "audio_mode": "embedded",
                    "last_drive_letter": "H:",
                    "company_name": "Skandaa",
                }
            ),
            encoding="utf-8",
        )

        # Project B: ALREADY in SQLite under old drive H: and moved to a slightly different subfolder on G:
        ws_b = drive_g / "Archive2026" / "Expo_Renamed" / "_ai_studio_data" / "trial_4394ba6f"
        (ws_b / "artifacts").mkdir(parents=True)

        mounts = [
            DriveMount(
                drive_letter="G:",
                root_path=drive_g,
                volume_serial="7777-8888",
                volume_label="WD_ELEMENTS",
                drive_type="removable",
            )
        ]

        with SessionCls() as db:
            proj_b = Project(
                id="proj_4394ba6fc17f",
                name="trial",
                workspace_dir=r"H:\tiral\Expo\_ai_studio_data\trial_4394ba6f",
            )
            db.add(proj_b)
            db.commit()

            disc = discover_external_projects(db, mounts=mounts, max_depth=3, auto_register=True)
            assert len(disc["reconnected_projects"]) == 1
            assert disc["reconnected_projects"][0]["project_id"] == "proj_4394ba6fc17f"
            assert len(disc["discovered_projects"]) == 1
            assert disc["discovered_projects"][0]["project_id"] == "proj_11223344aabb"
            assert disc["discovered_projects"][0]["restored_artifacts"] == 1

            # Verify both projects exist cleanly in SQLite with updated workspace_dir
            db_a = db.get(Project, "proj_11223344aabb")
            db_b = db.get(Project, "proj_4394ba6fc17f")
            assert db_a is not None and Path(db_a.workspace_dir).resolve() == ws_a.resolve()
            assert db_a.company_name == "Skandaa"
            assert db_b is not None and Path(db_b.workspace_dir).resolve() == ws_b.resolve()
    finally:
        register_project_workspace_dir("proj_4394ba6fc17f", None)
        register_project_workspace_dir("proj_11223344aabb", None)
        eng.dispose()


def test_offline_external_drive_never_crashes_api_and_reports_unavailable(tmp_path: Path, monkeypatch) -> None:
    from app.db.database import get_db
    from app.main import create_app

    eng, SessionCls = _build_test_session(tmp_path)
    monkeypatch.setattr(drive_resolver, "list_mounted_drives", lambda: [])

    with SessionCls() as db:
        proj = Project(
            id="proj_offline99",
            name="Unplugged HDD Shoot",
            workspace_dir=r"Z:\MissingDrive\Expo\_ai_studio_data\Unplugged_offline99",
            workspace_volume_label="MY_PASSPORT",
        )
        db.add(proj)
        db.commit()

    app = create_app()

    def _override_db():
        with SessionCls() as s:
            yield s

    app.dependency_overrides[get_db] = _override_db

    try:
        client = TestClient(app)
        resp = client.get("/api/projects")
        assert resp.status_code == 200
        rows = resp.json()
        assert len(rows) == 1
        assert rows[0]["id"] == "proj_offline99"
        assert rows[0]["storage_available"] is False
        assert rows[0]["storage_free_gb"] is None
        assert rows[0]["workspace_volume_label"] == "MY_PASSPORT"

        # Reconnect endpoint also succeeds cleanly and reports the project as offline
        rec = client.post("/api/projects/reconnect-drives", json={"scan_drives": True})
        assert rec.status_code == 200
        body = rec.json()
        assert len(body["offline_projects"]) == 1
        assert body["offline_projects"][0]["project_id"] == "proj_offline99"
    finally:
        register_project_workspace_dir("proj_offline99", None)
        eng.dispose()
