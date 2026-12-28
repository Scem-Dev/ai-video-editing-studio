"""Phase 2 tests: 3-Folder `_ai_studio_intel/`, pre-triage, B-roll auto-export, and 3-mode audio/pause."""

from __future__ import annotations

import subprocess
from pathlib import Path

from app.ai.mock_provider import MockAIProvider
from app.core.ffmpeg_utils import probe_media, run_ffmpeg
from app.schemas.composition import AudioMixConfig, CompositionDocument, CompositionEvent
from app.schemas.edl import Resolution
from app.schemas.transcript import ClipTranscript, TranscriptDocument, WordTimestamp
from app.services.audio_mixer import BrollAudioOverlay, mix_composition_audio
from app.services.folder_vault import (
    export_working_brolls_to_shared_folder,
    scan_and_index_folder,
    search_vault_folders,
)
from app.services.render_engine import _splice_paused_cutaway_inserts


def _make_clip(path: Path, *, duration: float = 2.0, freq: int | None = 440, color: str = "navy") -> Path:
    cmd = ["-y", "-f", "lavfi", "-i", f"color=c={color}:s=320x240:r=24:d={duration:.2f}"]
    if freq is not None:
        cmd.extend(["-f", "lavfi", "-i", f"sine=frequency={freq}:duration={duration:.2f}"])
        cmd.extend(["-c:v", "libx264", "-preset", "ultrafast", "-c:a", "aac", str(path)])
    else:
        cmd.extend(["-c:v", "libx264", "-preset", "ultrafast", "-an", str(path)])
    run_ffmpeg(cmd)
    return path


def test_three_folder_incremental_intel_pretriage_and_broll_export(tmp_path: Path) -> None:
    working = tmp_path / "working_shoot"
    broll = tmp_path / "shared_broll"
    memes = tmp_path / "comedy_memes"
    working.mkdir()
    broll.mkdir()
    memes.mkdir()

    # Working shoot has 1 dialogue clip (with audio) + 1 silent B-roll clip
    _make_clip(working / "speaker_talk.mp4", duration=2.0, freq=440)
    _make_clip(working / "hyundai_showroom_broll.mp4", duration=2.0, freq=None, color="teal")
    # Comedy meme clip with audio
    _make_clip(memes / "vadivelu_shocked_meme.mp4", duration=1.5, freq=620, color="orange")

    mock_ai = MockAIProvider()
    work_idx = scan_and_index_folder(working, category="working", provider=mock_ai)
    assert (working / "_ai_studio_intel" / "folder_index.json").is_file()
    assert (working / "_ai_studio_intel" / "folder_index.txt").is_file()
    assert work_idx.dialogue_count == 1
    assert work_idx.pure_broll_count == 1
    assert work_idx.newly_analyzed_count == 2

    # Incremental second scan skips already-analyzed clips at 0 cost!
    work_idx_2 = scan_and_index_folder(working, category="working", provider=mock_ai)
    assert work_idx_2.newly_analyzed_count == 0
    assert work_idx_2.cached_skipped_count == 2

    # Auto-export Working B-roll into Shared B-Roll Folder + its own `_ai_studio_intel/`
    exp = export_working_brolls_to_shared_folder(work_idx, broll)
    assert exp["copied_count"] == 1
    assert (broll / "hyundai_showroom_broll.mp4").is_file()
    assert (broll / "_ai_studio_intel" / "folder_index.json").is_file()

    # Scan Comedy Memes Folder -> defaults to `cutaway_insert_pause_aroll` with full 0 dB audio!
    meme_idx = scan_and_index_folder(memes, category="comedy_memes", provider=mock_ai)
    assert meme_idx.comedy_meme_count == 1
    assert meme_idx.clips[0].recommended_insert_mode == "cutaway_insert_pause_aroll"
    assert meme_idx.clips[0].default_volume_db == 0.0

    # Semantic search finds Hyundai B-roll and Comedy Meme accurately
    hit_broll = search_vault_folders("hyundai showroom", broll_folder=broll, comedy_memes_folder=memes)
    assert hit_broll is not None
    assert "hyundai" in hit_broll.filename.lower()

    hit_meme = search_vault_folders(
        "shocked reaction", broll_folder=broll, comedy_memes_folder=memes, prefer_comedy_meme=True
    )
    assert hit_meme is not None
    assert hit_meme.folder_category == "comedy_memes"


def test_mode_a_pause_aroll_splice_and_mode_b_ducked_broll_audio(tmp_path: Path) -> None:
    aroll = _make_clip(tmp_path / "aroll.mp4", duration=3.0, freq=330, color="navy")
    meme = _make_clip(tmp_path / "meme.mp4", duration=1.2, freq=700, color="red")
    sfx_broll = _make_clip(tmp_path / "sfx_broll.mp4", duration=1.5, freq=520, color="green")

    comp = CompositionDocument(
        project_id="proj_m",
        composition_version=1,
        master_cut_version=1,
        fps=24,
        resolution=Resolution(width=320, height=240),
        events=[
            CompositionEvent(
                event_id="evt_meme",
                effect_id="b_roll_overlay",
                track="b_roll",
                start_sec=1.5,
                end_sec=2.7,
                parameters={
                    "media_path": str(meme),
                    "insert_mode": "cutaway_insert_pause_aroll",
                    "source_start_sec": 0.0,
                },
            ),
            CompositionEvent(
                event_id="evt_after",
                effect_id="big_number_pop",
                track="motion_graphics",
                start_sec=2.0,
                end_sec=2.8,
                parameters={"value_text": "10X"},
            ),
        ],
    )
    tr = TranscriptDocument(
        project_id="proj_m",
        clips=[
            ClipTranscript(
                asset_id="stitched",
                duration_sec=3.0,
                words=[
                    WordTimestamp(id="w1", text="Before", start_sec=0.2, end_sec=0.8),
                    WordTimestamp(id="w2", text="After", start_sec=1.8, end_sec=2.4),
                ],
            )
        ],
    )

    spliced, shifted_comp, shifted_tr = _splice_paused_cutaway_inserts(
        aroll, comp, tr, width=320, height=240, fps=24.0, tmp_dir=tmp_path
    )
    assert spliced.is_file()
    # Original 3.0s A-roll + 1.2s paused comedy meme insert = ~4.2s total!
    assert probe_media(spliced).duration_sec >= 3.9
    # Downstream graphic and word timestamps shifted forward by +1.2s!
    assert len(shifted_comp.events) == 1
    assert shifted_comp.events[0].start_sec >= 3.1
    assert shifted_tr is not None
    assert shifted_tr.clips[0].words[1].start_sec >= 2.9

    # Mode B: sidechain-ducked B-roll audio underneath A-roll speech renders cleanly
    out_ducked = tmp_path / "out_ducked.mp4"
    mix_composition_audio(
        aroll,
        AudioMixConfig(),
        out_ducked,
        broll_audio_overlays=[
            BrollAudioOverlay(file_path=sfx_broll, timeline_start_sec=0.5, duration_sec=1.2, gain_db=-16.0)
        ],
    )
    assert out_ducked.is_file()
    assert probe_media(out_ducked).has_audio


def test_long_video_auto_cuts_silent_broll_portion_and_indexes_scenes(tmp_path: Path) -> None:
    """Verify an 18s dialogue video with a 6s silent visual stretch auto-cuts & indexes that B-roll portion."""
    working = tmp_path / "working_long"
    shared_broll = tmp_path / "shared_broll_empty"
    working.mkdir()
    shared_broll.mkdir()

    # Build an 18s video: 0-5s loud tone, 5-11s pure silence (B-roll window), 11-18s loud tone
    long_vid = working / "showroom_walkthrough.mp4"
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "color=c=teal:s=320x240:r=24:d=18.0",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:duration=5.0",
            "-f",
            "lavfi",
            "-i",
            "anullsrc=channel_layout=stereo:sample_rate=44100:d=6.0",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=380:duration=7.0",
            "-filter_complex",
            "[1:a][2:a][3:a]concat=n=3:v=0:a=1[aout]",
            "-map",
            "0:v:0",
            "-map",
            "[aout]",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-shortest",
            str(long_vid),
        ],
        check=True,
        capture_output=True,
    )

    work_idx = scan_and_index_folder(working, category="working", provider=MockAIProvider())
    assert work_idx.total_clips == 1
    assert work_idx.clips[0].triage_bucket == "dialogue_clip"

    exported = export_working_brolls_to_shared_folder(
        work_idx, shared_broll, extract_from_long_videos=True, provider=MockAIProvider()
    )
    assert exported["extracted_cuts_count"] >= 1
    cut_file = shared_broll / exported["extracted_cuts"][0]
    assert cut_file.is_file()
    assert 3.0 <= probe_media(cut_file).duration_sec <= 8.5
    # Verify `<Shared B-Roll Folder>/_ai_studio_intel/folder_index.json` has indexed clip + timestamped scenes!
    broll_idx = scan_and_index_folder(shared_broll, category="broll", provider=MockAIProvider())
    assert broll_idx.total_clips >= 1
    assert len(broll_idx.clips[0].scenes) >= 1


def test_ai_guided_broll_cutter_uses_38_flash_non_lite_filters_junk_and_saves_metadata(tmp_path: Path) -> None:
    """Verify AI B-roll cutter calls non-lite gemini-3.8-flash first, drops low-quality shots, and saves cuts."""
    import json

    from app.ai.base import AIProvider, UploadedMediaHandle

    class _StubVisionAI(AIProvider):
        def __init__(self) -> None:
            self.models_called: list[str | None] = []

        def upload_media(self, file_path: Path, mime_type: str = "image/jpeg") -> UploadedMediaHandle:
            return UploadedMediaHandle(uri=str(file_path), mime_type=mime_type, provider_name="stub")

        def cleanup_media(self, handle: UploadedMediaHandle) -> None:
            return None

        def _complete_json(self, *, system_prompt, user_prompt, json_schema, model=None, media=None) -> str:
            self.models_called.append(model)
            return json.dumps(
                {
                    "cuts": [
                        {
                            "start_sec": 0.5,
                            "end_sec": 4.0,
                            "slug_title": "blurry_floor_junk",
                            "visual_summary": "Blurry camera walking toward floor",
                            "subjects": ["floor"],
                            "tags": ["blur"],
                            "quality_score": 3,
                            "audio_profile": "unusable_chatter",
                            "recommended_insert_mode": "overlay_muted",
                        },
                        {
                            "start_sec": 5.2,
                            "end_sec": 10.2,
                            "slug_title": "hyundai_car_pan",
                            "visual_summary": "Smooth pan across white Hyundai SUV inside showroom",
                            "subjects": ["hyundai suv", "showroom"],
                            "tags": ["hyundai", "car", "showroom", "pan"],
                            "quality_score": 9,
                            "audio_profile": "sfx_or_ambient",
                            "recommended_insert_mode": "overlay_ducked_sfx",
                        },
                    ]
                }
            )

    working = tmp_path / "working_ai"
    shared_broll = tmp_path / "shared_broll_ai"
    working.mkdir()
    shared_broll.mkdir()
    long_vid = _make_clip(working / "event_shoot.mp4", duration=16.0, freq=440, color="navy")

    work_idx = scan_and_index_folder(working, category="working", provider=MockAIProvider())
    stub_ai = _StubVisionAI()
    exported = export_working_brolls_to_shared_folder(
        work_idx, shared_broll, extract_from_long_videos=True, provider=stub_ai
    )
    assert stub_ai.models_called == ["gemini-3.8-flash"]
    assert all("lite" not in (m or "").lower() for m in stub_ai.models_called)
    assert exported["extracted_cuts_count"] == 1
    cut_name = exported["extracted_cuts"][0]
    assert "hyundai_car_pan" in cut_name
    assert "blurry_floor_junk" not in cut_name
    assert (shared_broll / cut_name).is_file()

    # Verify AI metadata & scenes were saved directly into Shared B-Roll vault with zero re-tagging needed!
    hit = search_vault_folders("hyundai suv showroom", broll_folder=shared_broll)
    assert hit is not None
    assert hit.filename == cut_name
    assert hit.recommended_insert_mode == "overlay_ducked_sfx"
    assert len(hit.scenes) >= 1
    assert long_vid.is_file()
