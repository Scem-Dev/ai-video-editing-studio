"""Tests for adaptive AI proxy compression, rich action/welcome/party vault search, & Story-Breathing B-Roll Pauses."""

from __future__ import annotations

from pathlib import Path

from app.core.ffmpeg_utils import probe_media, run_ffmpeg
from app.routers.autopilot import AutopilotRunRequest
from app.routers.composition import GenerateCompositionRequest
from app.schemas.composition import CompositionDocument, CompositionEvent, EventPosition
from app.schemas.edl import Resolution
from app.schemas.media import StudioOptions
from app.services.folder_vault import (
    FolderVaultIndex,
    VaultClipEntry,
    _write_folder_index,
    folder_intel_dir,
    list_real_story_broll_catalog,
    search_vault_folders,
    search_vault_montage_clips,
)
from app.services.render_engine import _splice_paused_cutaway_inserts
from app.services.video_broll_segregator import compute_adaptive_ai_proxy_profile


def _make_test_mp4(path: Path, dur: float = 2.0, color: str = "0x1f3a60") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    run_ffmpeg(
        [
            "-y",
            "-f",
            "lavfi",
            "-i",
            f"color=c={color}:s=360x640:r=30:d={dur:.2f}",
            "-f",
            "lavfi",
            "-i",
            f"sine=frequency=440:sample_rate=48000:duration={dur:.2f}",
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-b:a",
            "128k",
            str(path),
        ]
    )


def test_adaptive_ai_proxy_profile_compresses_huge_4k_raw_files_tightly() -> None:
    """Short clips get 3fps for fast actions; huge 4K/250MB+ clips compress to 360p/2fps + 260kbps ceiling."""
    short_p = compute_adaptive_ai_proxy_profile(
        duration_sec=8.0, width=1080, height=1920, file_size_bytes=12 * 1024 * 1024
    )
    assert short_p.target_height == 360
    assert short_p.target_fps == 3
    assert short_p.maxrate_kbps <= 360

    huge_4k = compute_adaptive_ai_proxy_profile(
        duration_sec=240.0, width=3840, height=2160, file_size_bytes=900 * 1024 * 1024
    )
    assert huge_4k.target_height == 360
    assert huge_4k.target_fps == 2
    assert huge_4k.maxrate_kbps <= 260
    assert huge_4k.audio_bitrate_kbps <= 32
    assert huge_4k.chunk_sec == 75.0


def test_semantic_welcome_and_party_montage_search_uses_rich_actions_and_audio_events(tmp_path: Path) -> None:
    """Vault search matches entering/welcoming/waving hello and pulls multi-clip real montages for celebrations."""
    broll_dir = tmp_path / "B-Roll_Highlights"
    broll_dir.mkdir(parents=True)
    intel_dir = folder_intel_dir(broll_dir)

    f_welcome = broll_dir / "guests_entering_doorway.mp4"
    f_cake = broll_dir / "birthday_cake_cutting.mp4"
    f_laugh = broll_dir / "friends_laughing_clapping.mp4"
    f_hug = broll_dir / "family_warm_hug.mp4"
    f_talk = broll_dir / "host_interview_mic.mp4"
    for f in (f_welcome, f_cake, f_laugh, f_hug, f_talk):
        f.write_bytes(b"\x00" * 4096)

    idx = FolderVaultIndex(
        folder_path=str(broll_dir),
        folder_category="broll",
        intel_dir=str(intel_dir),
        total_clips=5,
        clips=[
            VaultClipEntry(
                clip_id="c_welcome",
                fingerprint="fp1",
                filename=f_welcome.name,
                file_path=str(f_welcome),
                folder_category="broll",
                duration_sec=4.0,
                triage_bucket="pure_broll_silent",
                usable_as_broll=True,
                visual_summary="Friends entering room and waving hello at camera",
                actions=["entering_room", "welcoming", "waving_hello", "saying_hello"],
                emotions="warm_welcoming",
                objects_and_decor=["doorway", "decorations"],
                audio_events=["greeting_hello", "laughter"],
                story_beats=["guests arriving and welcoming"],
                safe_for_story_pause=True,
                audio_profile="sfx_or_ambient",
                tags=["broll", "welcome"],
            ),
            VaultClipEntry(
                clip_id="c_cake",
                fingerprint="fp2",
                filename=f_cake.name,
                file_path=str(f_cake),
                folder_category="broll",
                duration_sec=3.5,
                triage_bucket="pure_broll_silent",
                usable_as_broll=True,
                visual_summary="Cutting birthday cake with candles and feeding first slice",
                actions=["cake_cutting", "feeding", "smiling"],
                emotions="joyful",
                objects_and_decor=["birthday_cake", "candles", "balloons"],
                audio_events=["clapping", "birthday_song"],
                story_beats=["birthday celebration"],
                safe_for_story_pause=True,
                audio_profile="crowd_applause",
                tags=["broll", "cake"],
            ),
            VaultClipEntry(
                clip_id="c_laugh",
                fingerprint="fp3",
                filename=f_laugh.name,
                file_path=str(f_laugh),
                folder_category="broll",
                duration_sec=3.0,
                triage_bucket="pure_broll_silent",
                usable_as_broll=True,
                visual_summary="Everyone laughing and clapping under fairy lights",
                actions=["laughing", "clapping", "cheering"],
                emotions="joyful",
                objects_and_decor=["balloons", "decorations"],
                audio_events=["laughter", "cheering"],
                story_beats=["party celebration"],
                safe_for_story_pause=True,
                audio_profile="crowd_applause",
                tags=["broll", "party"],
            ),
            VaultClipEntry(
                clip_id="c_hug",
                fingerprint="fp4",
                filename=f_hug.name,
                file_path=str(f_hug),
                folder_category="broll",
                duration_sec=3.0,
                triage_bucket="pure_broll_silent",
                usable_as_broll=True,
                visual_summary="Emotional birthday hug with balloons and gifts",
                actions=["hugging", "smiling"],
                emotions="warm",
                objects_and_decor=["balloons", "gifts"],
                audio_events=["laughter"],
                story_beats=["birthday surprise celebration"],
                safe_for_story_pause=True,
                audio_profile="sfx_or_ambient",
                tags=["broll", "hug"],
            ),
            VaultClipEntry(
                clip_id="c_talk",
                fingerprint="fp5",
                filename=f_talk.name,
                file_path=str(f_talk),
                folder_category="broll",
                duration_sec=10.0,
                triage_bucket="dialogue_clip",
                usable_as_broll=False,
                visual_summary="Host holding microphone speaking",
                tags=["dialogue"],
            ),
        ],
    )
    _write_folder_index(idx, intel_dir)

    # 1. Semantic greeting/welcome match
    welcome_hit = search_vault_folders(
        "guests arriving and greeting with smiles",
        broll_folder=broll_dir,
    )
    assert welcome_hit is not None
    assert welcome_hit.filename == f_welcome.name

    # 2. Multi-clip celebration montage (3 distinct real clips, never the dialogue clip!)
    montage = search_vault_montage_clips(
        "surprise birthday party celebration",
        broll_folder=broll_dir,
        max_clips=3,
    )
    assert len(montage) == 3
    names = {c.filename for c in montage}
    assert f_talk.name not in names
    assert f_cake.name in names

    # 3. Real catalog excludes dialogue clips and exposes rich actions/audio_events
    cat = list_real_story_broll_catalog(broll_folder=broll_dir)
    assert len(cat) == 4
    assert all(c["filename"] != f_talk.name for c in cat)
    w_entry = next(c for c in cat if c["filename"] == f_welcome.name)
    assert "entering_room" in w_entry["actions"]
    assert "greeting_hello" in w_entry["audio_events"]


def test_story_breather_checkbox_defaults_off_everywhere() -> None:
    """User rule #1: Story-Breathing B-Roll Pauses MUST default to OFF in both Autopilot and Normal UI APIs."""
    assert AutopilotRunRequest().enable_story_breather_pauses is False
    assert StudioOptions().enable_story_breather_pauses is False
    assert not GenerateCompositionRequest().enable_story_breather_pauses


def test_splice_paused_story_breather_montage_extends_duration_and_shifts_downstream_events(tmp_path: Path) -> None:
    """Pausing a 3s A-roll at 1.5s for a 2-clip real montage (1s + 1s) yields ~5s video & shifts downstream by +2s."""
    a_roll = tmp_path / "aroll.mp4"
    shot1 = tmp_path / "cake.mp4"
    shot2 = tmp_path / "laugh.mp4"
    _make_test_mp4(a_roll, dur=3.0, color="0x112233")
    _make_test_mp4(shot1, dur=1.5, color="0x883322")
    _make_test_mp4(shot2, dur=1.5, color="0x228844")

    comp = CompositionDocument(
        project_id="proj_story",
        composition_version=1,
        master_cut_version=1,
        storyboard_version=1,
        fps=30,
        resolution=Resolution(width=360, height=640),
        events=[
            CompositionEvent(
                event_id="evt_story_pause",
                effect_id="b_roll_overlay",
                track="b_roll",
                start_sec=1.5,
                end_sec=3.5,
                position=EventPosition(anchor="full_frame", x_norm=0.5, y_norm=0.5),
                parameters={
                    "clip_category": "story_breather",
                    "insert_mode": "cutaway_insert_pause_aroll",
                    "media_path": str(shot1),
                    "resolved_path": str(shot1),
                    "montage_clips": [
                        {
                            "media_path": str(shot1),
                            "source_start_sec": 0.0,
                            "duration_sec": 1.0,
                            "audio_volume_db": -8.0,
                        },
                        {
                            "media_path": str(shot2),
                            "source_start_sec": 0.0,
                            "duration_sec": 1.0,
                            "audio_volume_db": -60.0,
                        },
                    ],
                },
            ),
            CompositionEvent(
                event_id="evt_after_pause",
                effect_id="rough_circle_highlight",
                track="motion_graphics",
                start_sec=2.0,
                end_sec=2.8,
                position=EventPosition(anchor="top_band", x_norm=0.5, y_norm=0.14),
                parameters={"text": "AFTER PAUSE"},
            ),
        ],
    )

    spliced_mp4, shifted_comp, _ = _splice_paused_cutaway_inserts(
        a_roll,
        comp,
        None,
        width=360,
        height=640,
        fps=30.0,
        tmp_dir=tmp_path,
    )
    assert spliced_mp4.is_file()
    info = probe_media(spliced_mp4)
    assert 4.7 <= float(info.duration_sec or 0.0) <= 5.4
    after_ev = next(e for e in shifted_comp.events if e.event_id == "evt_after_pause")
    assert abs(after_ev.start_sec - 4.0) < 0.05
    assert all(e.event_id != "evt_story_pause" for e in shifted_comp.events)
