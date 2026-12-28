"""Tests for True Multimodal Chunked Video-AI B-Roll Segregator & deletion-safe Vault memory."""

from __future__ import annotations

from pathlib import Path
from typing import TypeVar

from pydantic import BaseModel

from app.ai import AIProvider, UploadedMediaHandle
from app.core.ffmpeg_utils import run_ffmpeg
from app.services.folder_vault import load_folder_vault_index, search_vault_folders
from app.services.video_broll_segregator import (
    SegregatedChunkResponse,
    SegregatedCutProposal,
    plan_video_segregation_chunks,
    segregate_and_save_brolls_from_video,
)

T = TypeVar("T", bound=BaseModel)


class _FakeVideoSegregatorProvider(AIProvider):
    """Deterministic fake Gemini Video AI provider verifying chunked video upload + filtering."""

    def __init__(self) -> None:
        self.uploaded_videos: list[Path] = []
        self.models_called: list[str] = []

    def upload_media(self, path: Path, mime_type: str | None = None) -> UploadedMediaHandle:
        self.uploaded_videos.append(path)
        return UploadedMediaHandle(provider_name="fake", uri=str(path), mime_type=mime_type or "video/mp4")

    def cleanup_media(self, handle: UploadedMediaHandle) -> None:
        return None

    def _complete_json(self, **kwargs) -> str:
        return "{}"

    def generate_structured(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        response_model: type[T],
        model: str | None = None,
        media: list[UploadedMediaHandle] | None = None,
        max_retries: int = 3,
    ) -> T:
        self.models_called.append(model or "")
        resp = SegregatedChunkResponse(
            cuts=[
                # Good usable B-roll (>=7) -> MUST be cut & saved
                SegregatedCutProposal(
                    start_sec=1.0,
                    end_sec=4.5,
                    segment_type="usable_broll",
                    slug_title="eyeglasses_shelf_pan",
                    visual_summary="Smooth close-up pan across anti-glare eyeglasses display shelf",
                    subjects=["eyeglasses", "display"],
                    tags=["glasses", "optics", "display"],
                    quality_score=9,
                    audio_profile="sfx_or_ambient",
                    recommended_insert_mode="overlay_muted",
                ),
                # Good reaction gold (>=7) -> MUST be cut & saved
                SegregatedCutProposal(
                    start_sec=10.0,
                    end_sec=13.5,
                    segment_type="reaction_gold",
                    slug_title="audience_nodding_smile",
                    visual_summary="Audience members nodding and smiling attentively",
                    subjects=["audience", "crowd"],
                    tags=["audience", "reaction"],
                    quality_score=8,
                    audio_profile="sfx_or_ambient",
                    recommended_insert_mode="overlay_muted",
                ),
                # A-roll dialogue -> MUST be rejected!
                SegregatedCutProposal(
                    start_sec=5.0,
                    end_sec=9.0,
                    segment_type="aroll_dialogue",
                    slug_title="speaker_talking",
                    visual_summary="Speaker talking directly to camera",
                    quality_score=9,
                ),
                # Low-quality junk -> MUST be rejected!
                SegregatedCutProposal(
                    start_sec=14.0,
                    end_sec=17.0,
                    segment_type="discard_junk",
                    slug_title="shaky_floor",
                    visual_summary="Blurry floor pan while walking",
                    quality_score=3,
                ),
            ]
        )
        return response_model.model_validate(resp.model_dump())

    def analyze_video_structured(
        self,
        *,
        video_path: Path,
        system_prompt: str,
        user_prompt: str,
        response_model: type[T],
        model: str | None = None,
        max_retries: int = 3,
    ) -> T:
        return self.generate_structured(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            response_model=response_model,
            model=model,
        )


def test_plan_video_segregation_chunks_handles_long_continuous_recordings() -> None:
    # 5-minute continuous shoot -> overlapping 75s chunks with no tiny trailing stubs
    chunks = plan_video_segregation_chunks(300.0, chunk_sec=75.0, overlap_sec=3.0)
    assert len(chunks) == 4
    assert chunks[0] == (0.0, 75.0)
    assert chunks[1][0] == 72.0  # 3s overlap across chunk boundary
    assert chunks[-1][1] == 300.0
    assert all((e - s) >= 12.0 for s, e in chunks)


def test_segregate_cuts_only_good_broll_and_respects_user_folder_deletions(tmp_path: Path) -> None:
    raw_dir = tmp_path / "working"
    broll_dir = tmp_path / "shared_broll"
    raw_dir.mkdir()
    broll_dir.mkdir()

    # Create a real 18s synthetic raw continuous camera clip
    raw_clip = raw_dir / "shoot_continuous.mp4"
    run_ffmpeg(
        [
            "-y",
            "-f",
            "lavfi",
            "-i",
            "testsrc=duration=18.0:size=360x640:rate=24",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:duration=18.0",
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            str(raw_clip),
        ]
    )

    fake_ai = _FakeVideoSegregatorProvider()
    res = segregate_and_save_brolls_from_video(
        raw_clip,
        broll_dir,
        project_id="proj_seg_test",
        provider=fake_ai,
    )

    # Must watch actual proxy video (not still image) using strictly non-lite model!
    assert len(fake_ai.uploaded_videos) == 1
    assert all("-lite" not in m.lower() for m in fake_ai.models_called)

    # Only the 2 clean cuts (usable_broll + reaction_gold >=7) should be saved (aroll_dialogue & discard_junk rejected)
    assert res["extracted_cuts_count"] == 2
    saved_names = sorted(res["extracted_cuts"])
    assert any("eyeglasses_shelf_pan" in n for n in saved_names)
    assert any("audience_nodding_smile" in n for n in saved_names)
    assert not any("speaker_talking" in n or "shaky_floor" in n for n in saved_names)

    # Both saved files exist physically in Shared B-Roll Folder and are indexed inside _ai_studio_intel
    idx = load_folder_vault_index(broll_dir)
    assert idx is not None and len(idx.clips) == 2

    # User deletes 1 unwanted B-roll clip directly from the Shared B-Roll Folder!
    deleted_file = broll_dir / next(n for n in saved_names if "audience_nodding_smile" in n)
    deleted_file.unlink()
    assert not deleted_file.exists()

    # Re-running segregation MUST skip via fingerprint manifest and NEVER resurrect the deleted clip!
    res2 = segregate_and_save_brolls_from_video(
        raw_clip,
        broll_dir,
        project_id="proj_seg_test",
        provider=fake_ai,
    )
    assert res2["skipped"] is True
    assert res2["reason"] == "already_segregated_cached"
    assert not deleted_file.exists()

    # Semantic search gracefully skips the deleted clip and finds the remaining eyeglasses cut!
    hit_glasses = search_vault_folders("anti glare eyeglasses display", broll_folder=broll_dir)
    assert hit_glasses is not None and "eyeglasses_shelf_pan" in hit_glasses.filename
    hit_deleted = search_vault_folders("audience nodding smiling", broll_folder=broll_dir)
    assert hit_deleted is None
