"""True Multimodal Video-AI B-Roll Segregator for long continuous out-of-camera footage.

Watches lightweight 360p/2fps proxy chunks (75s each, 3s overlap) with audio using non-lite
Gemini Vision (`gemini-3.8-flash` Flex) to
accurately segregate reusable B-roll & reaction highlights from continuous raw recordings,
cut them frame-accurately into the Shared B-Roll Folder, and remember source fingerprints so
any clip the user manually deletes from the folder is NEVER resurrected on future scans.
"""

from __future__ import annotations

import json
import logging
import re
import subprocess
import tempfile
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

logger = logging.getLogger(__name__)

import cv2
import numpy as np
from pydantic import BaseModel, Field

from app.ai import AIProvider, UploadedMediaHandle, get_ai_provider
from app.config import get_settings
from app.core.cost_tracker import api_cost_context
from app.core.ffmpeg_utils import probe_media
from app.core.storage import sanitize_filename

ProgressFn = Callable[[float, str], None]

SEGREGATOR_VERSION = "video_ai_v3"


class AdaptiveAIProxyProfile(BaseModel):
    """Optimal AI-analysis proxy profile chosen from raw clip resolution, size, and duration."""

    target_height: int = 360
    target_fps: int = 3
    crf: int = 30
    maxrate_kbps: int = 320
    audio_bitrate_kbps: int = 40
    chunk_sec: float = 65.0
    reason: str = "standard_360p_3fps"


def compute_adaptive_ai_proxy_profile(
    *,
    duration_sec: float,
    width: int = 1080,
    height: int = 1920,
    file_size_bytes: int = 0,
) -> AdaptiveAIProxyProfile:
    """Pick the cheapest AI-readable resolution, FPS, bitrate & chunk length so huge raw files never waste credits."""
    dur = max(0.5, float(duration_sec or 0.5))
    size_mb = float(file_size_bytes or 0) / (1024.0 * 1024.0)
    max_dim = max(int(width or 0), int(height or 0))
    is_huge = size_mb >= 250.0 or max_dim >= 2160 or dur >= 150.0

    if dur <= 16.0:
        # Short clips: 360p @ 3fps (~200-500 KB) preserves smiles, hugs, waving hello, entrances & fast actions!
        return AdaptiveAIProxyProfile(
            target_height=min(360, max(240, min(width or 360, height or 360))),
            target_fps=3,
            crf=29,
            maxrate_kbps=360,
            audio_bitrate_kbps=48,
            chunk_sec=20.0,
            reason="short_clip_360p_3fps",
        )
    if is_huge:
        # Huge 4K/8K or very long raw videos: cap to 360p @ 2fps + 260kbps ceiling (<1.4 MB/min) to protect AI credits!
        return AdaptiveAIProxyProfile(
            target_height=360,
            target_fps=2,
            crf=31,
            maxrate_kbps=260,
            audio_bitrate_kbps=32,
            chunk_sec=75.0,
            reason=f"huge_raw_360p_2fps ({size_mb:.0f}MB, {max_dim}px)",
        )
    # Standard continuous clips (16s-150s): 360p @ 3fps + 320kbps (~1.6 MB/min)
    return AdaptiveAIProxyProfile(
        target_height=360,
        target_fps=3,
        crf=30,
        maxrate_kbps=320,
        audio_bitrate_kbps=40,
        chunk_sec=65.0,
        reason="medium_clip_360p_3fps",
    )


class SegregatedCutProposal(BaseModel):
    start_sec: float = Field(ge=0.0)
    end_sec: float = Field(gt=0.0)
    segment_type: Literal["usable_broll", "reaction_gold", "aroll_dialogue", "discard_junk"] = "usable_broll"
    slug_title: str = "scene"
    visual_summary: str = ""
    subjects: list[str] = Field(default_factory=list)
    actions: list[str] = Field(default_factory=list)
    emotions: str = "neutral"
    objects_and_decor: list[str] = Field(default_factory=list)
    audio_events: list[str] = Field(default_factory=list)
    action_energy: Literal["calm", "medium", "high_action"] = "medium"
    story_beats: list[str] = Field(default_factory=list)
    safe_for_story_pause: bool = False
    tags: list[str] = Field(default_factory=list)
    quality_score: int = Field(default=7, ge=1, le=10)
    audio_profile: Literal[
        "silent", "sfx_or_ambient", "crowd_applause", "music", "comedy_dialogue", "unusable_chatter"
    ] = "silent"
    recommended_insert_mode: Literal[
        "cutaway_insert_pause_aroll",
        "overlay_ducked_sfx",
        "overlay_muted",
    ] = "overlay_muted"


class ShortClipMultimodalAnalysis(BaseModel):
    """Full video+audio AI understanding for short/medium raw clips (1.5s-15s)."""

    clip_kind: Literal["aroll_dialogue", "usable_broll", "reaction_gold", "discard_junk"] = "usable_broll"
    domain_category: Literal[
        "family_birthday",
        "food_dining",
        "ev_auto_expo",
        "office_business",
        "travel_airport",
        "embassy_government",
        "business_card_or_text",
        "lifestyle_general",
        "unusable",
    ] = "lifestyle_general"
    framing_quality_score: int = Field(default=7, ge=1, le=10)
    is_unusable_broll: bool = False
    unusable_reason: str = ""
    usable_as_broll: bool = True
    safe_for_story_pause: bool = False
    visual_summary: str = ""
    subjects: list[str] = Field(default_factory=list)
    actions: list[str] = Field(default_factory=list)
    emotions: str = "neutral"
    objects_and_decor: list[str] = Field(default_factory=list)
    audio_events: list[str] = Field(default_factory=list)
    action_energy: Literal["calm", "medium", "high_action"] = "medium"
    story_beats: list[str] = Field(default_factory=list)
    tags: list[str] = Field(default_factory=list)
    audio_profile: Literal[
        "silent", "sfx_or_ambient", "crowd_applause", "music", "comedy_dialogue", "unusable_chatter"
    ] = "sfx_or_ambient"
    recommended_insert_mode: Literal[
        "cutaway_insert_pause_aroll",
        "overlay_ducked_sfx",
        "overlay_muted",
    ] = "overlay_muted"
    best_start_sec: float = Field(default=0.0, ge=0.0)
    best_end_sec: float = Field(default=4.0, gt=0.0)


class SegregatedChunkResponse(BaseModel):
    cuts: list[SegregatedCutProposal] = Field(default_factory=list)


class SegregationManifest(BaseModel):
    segregator_version: str = SEGREGATOR_VERSION
    source_filename: str
    source_fingerprint: str
    source_duration_sec: float
    analyzed_at: str = Field(default_factory=lambda: datetime.now(UTC).isoformat())
    total_proposals: int = 0
    exported_filenames: list[str] = Field(default_factory=list)
    model_used: str = ""


def plan_video_segregation_chunks(
    duration_sec: float,
    *,
    chunk_sec: float = 75.0,
    overlap_sec: float = 3.0,
) -> list[tuple[float, float]]:
    """Split a long continuous video into overlapping time-locked chunks (prevents Gemini timestamp drift)."""
    dur = max(0.0, float(duration_sec))
    if dur <= 0.1:
        return []
    if dur <= chunk_sec + 10.0:
        return [(0.0, round(dur, 2))]

    chunks: list[tuple[float, float]] = []
    step = max(20.0, chunk_sec - overlap_sec)
    cur = 0.0
    while cur < dur - 2.0:
        end = min(dur, cur + chunk_sec)
        # Avoid tiny <12s trailing stub chunk: merge into previous chunk
        if dur - end < 12.0:
            end = dur
        chunks.append((round(cur, 2), round(end, 2)))
        if end >= dur - 0.1:
            break
        cur += step
    return chunks


def _build_lightweight_analysis_chunk(
    video_path: Path,
    out_mp4: Path,
    start_sec: float,
    end_sec: float,
    *,
    fps: int = 3,
    height: int = 360,
    crf: int = 30,
    maxrate_kbps: int = 320,
    audio_bitrate_kbps: int = 40,
) -> bool:
    """Create a cost-smart compressed proxy chunk (capped bitrate + mono 16kHz audio) so Gemini sees motion + sound."""
    dur = max(0.8, end_sec - start_sec)
    bufsize_kbps = max(200, int(maxrate_kbps) * 2)
    # Keep proportional orientation (scale down only if larger than target short-side `height`)
    vf = (
        f"scale='if(gte(iw,ih),-2,min(iw,{height}))':'if(gte(iw,ih),min(ih,{height}),-2)',"
        f"fps={max(1, int(fps))},format=yuv420p"
    )
    try:
        proc = subprocess.run(
            [
                "ffmpeg",
                "-nostdin",
                "-hide_banner",
                "-loglevel",
                "error",
                "-y",
                "-ss",
                f"{start_sec:.3f}",
                "-i",
                str(video_path),
                "-t",
                f"{dur:.3f}",
                "-vf",
                vf,
                "-c:v",
                "libx264",
                "-preset",
                "ultrafast",
                "-crf",
                str(int(crf)),
                "-maxrate",
                f"{int(maxrate_kbps)}k",
                "-bufsize",
                f"{bufsize_kbps}k",
                "-c:a",
                "aac",
                "-b:a",
                f"{int(audio_bitrate_kbps)}k",
                "-ac",
                "1",
                "-ar",
                "16000",
                "-movflags",
                "+faststart",
                str(out_mp4),
            ],
            capture_output=True,
            timeout=90,
            check=False,
        )
        return proc.returncode == 0 and out_mp4.is_file() and out_mp4.stat().st_size > 2_048
    except Exception:  # noqa: BLE001
        return False


def _manifest_path(intel_dir: Path, source_fingerprint: str) -> Path:
    mdir = intel_dir / "segregation_manifests"
    mdir.mkdir(parents=True, exist_ok=True)
    return mdir / f"seg_{source_fingerprint}.json"


def load_segregation_manifest(intel_dir: Path, source_fingerprint: str) -> SegregationManifest | None:
    p = _manifest_path(intel_dir, source_fingerprint)
    if not p.is_file():
        return None
    try:
        return SegregationManifest.model_validate_json(p.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return None


def save_segregation_manifest(intel_dir: Path, manifest: SegregationManifest) -> Path:
    p = _manifest_path(intel_dir, manifest.source_fingerprint)
    p.write_text(json.dumps(manifest.model_dump(mode="json"), ensure_ascii=False, indent=2), encoding="utf-8")
    return p


def analyze_short_raw_clip_multimodal(
    video_path: Path,
    *,
    duration_sec: float,
    scratch_parent: Path,
    filename: str | None = None,
    project_id: str | None = None,
    provider: AIProvider | None = None,
) -> ShortClipMultimodalAnalysis | None:
    """Watch a short raw clip (1.5s-16s) as compressed 360p/3fps VIDEO+AUDIO so AI hears laughter/greetings/action."""
    settings = get_settings()
    ai = provider or get_ai_provider()
    is_mock_ai = ai.__class__.__name__ == "MockAIProvider" or (
        provider is None and settings.ai_provider.lower() == "mock"
    )
    if is_mock_ai or not video_path.is_file() or duration_sec < 1.2:
        return None

    try:
        pr = probe_media(video_path)
        w, h = int(pr.width or 1080), int(pr.height or 1920)
        fsize = video_path.stat().st_size
    except Exception:  # noqa: BLE001
        w, h, fsize = 1080, 1920, 0
    prof = compute_adaptive_ai_proxy_profile(
        duration_sec=duration_sec,
        width=w,
        height=h,
        file_size_bytes=fsize,
    )
    # Keep model list tight (primary + at most 1 fallback) so a busy Flex queue never triggers 24x retry loops
    models_to_try = [settings.gemini_model_clip_intel, "gemini-3.8-flash"]
    ordered_models = list(dict.fromkeys(m for m in models_to_try if m and "lite" not in m.lower()))[:2]

    sys_prompt = (
        "You are an expert Documentary, Lifestyle Vlog, Event & Commercial Assistant Editor watching a raw camera clip "
        "WITH ITS AUDIO TRACK.\n"
        "Accurately distinguish:\n"
        "- `aroll_dialogue` (`usable_as_broll: false`): A presenter/speaker talking to camera or holding a mic "
        "delivering a continuous speech/explanation.\n"
        "- `usable_broll` or `reaction_gold` (`usable_as_broll: true`): Real-life visual & emotional moments — EVEN IF "
        "THERE IS LOUD LAUGHTER, CLAPPING, CHEERING, GREETINGS, MUSIC, OR AMBIENT SOUND!\n"
        "Catalog EVERY visible human action, social gesture, emotion, object, decoration, and sound you observe:\n"
        "  * Entrances & greetings: `entering_room`, `doorway_reveal`, `welcoming`, `waving_hello`, `saying_hello`, "
        "`handshake`, `namaste`, `guests_arriving`, `goodbye_wave`\n"
        "  * Emotions & reactions: `smiling`, `laughing`, `surprised_reaction`, `crying`, `emotional_tears`, "
        "`clapping`, `cheering`, `fighting`, `arguing`, `proud_look`, `nodding`\n"
        "  * Human interactions & energy: `hugging`, `feeding`, `cake_cutting`, `playing`, `running`, `dancing`, "
        "`high_five`, `gifting`, `unboxing`, `group_photo`, `cooking`, `driving`, `product_demo`\n"
        "  * Objects & decor: `decorations`, `balloons`, `birthday_cake`, `candles`, `flowers`, `gifts`, "
        "`fairy_lights`, `food`, `vehicle`, `product`, `signage`\n"
        "  * Audio events heard: `laughter`, `clapping`, `cheering`, `greeting_hello`, `birthday_song`, `music`, "
        "`crying`, `shouting`, `sizzle`, `engine_sound`, `ambient`, `silent`\n"
        "Set `safe_for_story_pause: true` when this is an authentic, emotionally vivid, stable real clip (party, hug, "
        "welcome, greeting, cake cutting, laughing, scenic reveal, live product demo) that can pause narration for "
        "2-3.5s so the audience feels the moment.\n"
        "STRICT DOMAIN & UNUSABLE FRAMING CHECK:\n"
        "- Classify exact `domain_category`: `family_birthday` (kids, birthday, cake, balloons, chocolates, home), "
        "`food_dining` (noodles, meal, restaurant, table food), `ev_auto_expo` (scooters, cars, EVs, trade expo), "
        "`office_business` (office workspace, laptop, meeting), `travel_airport` (flight, airport, luggage, trip), "
        "`embassy_government` (embassy, consulate, visa queue, passport), `business_card_or_text` (close-up of a "
        "visiting card / phone number / brochure), `lifestyle_general`, or `unusable`.\n"
        "- Mark `clip_kind: 'discard_junk'`, `usable_as_broll: false`, `is_unusable_broll: true`, and "
        "`framing_quality_score <= 4` with a clear `unusable_reason` whenever:\n"
        "  1) Over 65% of the frame is an EMPTY STAGE, empty wall, empty floor, or ceiling while a person/child only "
        "briefly runs in a corner or edge!\n"
        "  2) It is a close-up of a random vendor's personal visiting/business card with phone numbers.\n"
        "  3) It is blurry, out-of-focus, pocket/shoe/floor camera movement, or visually meaningless."
    )

    scratch_parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(
        prefix="short_vid_",
        dir=str(scratch_parent),
        ignore_cleanup_errors=True,
    ) as tmp_str:
        proxy_mp4 = Path(tmp_str) / "short_proxy.mp4"
        if not _build_lightweight_analysis_chunk(
            video_path,
            proxy_mp4,
            0.0,
            min(duration_sec, 16.0),
            fps=prof.target_fps,
            height=prof.target_height,
            crf=prof.crf,
            maxrate_kbps=prof.maxrate_kbps,
            audio_bitrate_kbps=prof.audio_bitrate_kbps,
        ):
            return None
        handle: UploadedMediaHandle | None = None
        try:
            handle = ai.upload_media(proxy_mp4, mime_type="video/mp4")
            u_prompt = (
                f"Watch and listen to this {duration_sec:.1f}s raw clip ('{filename or video_path.name}'). "
                "Classify whether it is A-roll dialogue or usable B-roll/reaction, and extract exact `actions`, "
                "`emotions`, `objects_and_decor`, `audio_events`, `action_energy`, `story_beats`, `tags`, "
                "`safe_for_story_pause`, and best `best_start_sec`..`best_end_sec` (within 0..duration)."
            )
            from app.core.queue import JobCancelledError, check_not_cancelled

            with api_cost_context(project_id, "broll_segregator"):
                for mdl in ordered_models:
                    check_not_cancelled()
                    try:
                        resp = ai.generate_structured(
                            system_prompt=sys_prompt,
                            user_prompt=u_prompt,
                            response_model=ShortClipMultimodalAnalysis,
                            model=mdl,
                            media=[handle],
                            max_retries=1,
                        )
                        if resp is not None:
                            return resp
                    except JobCancelledError:
                        raise
                    except Exception as exc:  # noqa: BLE001
                        logger.warning(
                            "Short-clip multimodal Flex analysis failed for %s (model=%s), will fall back to Flex contact-sheet batch: %s",
                            filename or video_path.name,
                            mdl,
                            exc,
                        )
                        continue
        finally:
            if handle is not None:
                try:
                    ai.cleanup_media(handle)
                except Exception:  # noqa: BLE001
                    pass
            proxy_mp4.unlink(missing_ok=True)
    return None


def assess_broll_clip_framing_quality(clip_path: Path) -> tuple[bool, str]:
    """Deterministic OpenCV framing & quality gate rejecting empty-floor, off-edge, blurry, or back-occluded B-roll."""
    if not clip_path.is_file():
        return False, "file_missing"
    cap = cv2.VideoCapture(str(clip_path))
    if not cap.isOpened():
        return False, "cannot_open"
    try:
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        sample_fracs = (0.20, 0.50, 0.80)
        empty_center_hits = 0
        blur_hits = 0
        occluded_hits = 0
        valid_samples = 0

        for frac in sample_fracs:
            if total_frames > 3:
                cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, min(total_frames - 1, int(total_frames * frac))))
            ok, frame = cap.read()
            if not ok or frame is None:
                continue
            valid_samples += 1
            small = cv2.resize(frame, (240, 240), interpolation=cv2.INTER_AREA)
            gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)

            # Focus on the central 60% hero zone (y: 20%-80%, x: 20%-80%)
            ch0, ch1 = int(240 * 0.20), int(240 * 0.80)
            cw0, cw1 = int(240 * 0.20), int(240 * 0.80)
            center_gray = gray[ch0:ch1, cw0:cw1]
            center_bgr = small[ch0:ch1, cw0:cw1]

            lap_var = float(cv2.Laplacian(center_gray, cv2.CV_64F).var())
            if lap_var < 18.0:
                blur_hits += 1

            # Edge density in center vs full frame (catches empty floor/stage with a child cropped on the far edge!)
            edges = cv2.Canny(gray, 55, 140)
            center_edge_density = float(np.count_nonzero(edges[ch0:ch1, cw0:cw1])) / float(center_gray.size)
            center_std = float(center_gray.std())
            if center_edge_density < 0.018 and center_std < 26.0:
                empty_center_hits += 1

            # Large uniform color blob blocking center (e.g. back of pink dupatta/shirt blocking camera)
            hsv = cv2.cvtColor(center_bgr, cv2.COLOR_BGR2HSV)
            sat = hsv[:, :, 1]
            hue = hsv[:, :, 0]
            # Check if >65% of center pixels share a very narrow color band AND low texture
            if center_edge_density < 0.032 and float(np.median(sat)) > 45.0:
                dominant_hue = float(np.median(hue))
                hue_f = hue.astype(np.float32)
                hue_diff = np.minimum(np.abs(hue_f - dominant_hue), 180.0 - np.abs(hue_f - dominant_hue))
                same_blob_ratio = float(np.mean((hue_diff < 14.0) & (sat > 35)))
                if same_blob_ratio > 0.62:
                    occluded_hits += 1

        if valid_samples == 0:
            return False, "no_readable_frames"
        if empty_center_hits >= max(2, (valid_samples + 1) // 2):
            return False, "empty_center_floor_or_wall"
        if occluded_hits >= max(2, (valid_samples + 1) // 2):
            return False, "center_occluded_back_or_cloth"
        if blur_hits >= valid_samples:
            return False, "severely_blurry"
        return True, "clean_framing"
    finally:
        cap.release()


def segregate_video_brolls_with_ai(
    video_path: Path,
    *,
    duration_sec: float,
    scratch_parent: Path,
    filename: str | None = None,
    project_id: str | None = None,
    provider: AIProvider | None = None,
    min_quality: int = 8,
    max_cuts: int = 12,
    on_progress: ProgressFn | None = None,
) -> tuple[list[SegregatedCutProposal], str]:
    """Watch a continuous raw clip in adaptive compressed proxy chunks with Gemini Video+Audio AI."""
    settings = get_settings()
    ai = provider or get_ai_provider()
    is_mock_ai = ai.__class__.__name__ == "MockAIProvider" or (
        provider is None and settings.ai_provider.lower() == "mock"
    )
    if is_mock_ai or not video_path.is_file() or duration_sec < 12.0:
        return [], "skipped_mock_or_short"

    try:
        pr = probe_media(video_path)
        src_w, src_h = int(pr.width or 1080), int(pr.height or 1920)
        src_bytes = video_path.stat().st_size
    except Exception:  # noqa: BLE001
        src_w, src_h, src_bytes = 1080, 1920, 0
    prof = compute_adaptive_ai_proxy_profile(
        duration_sec=duration_sec,
        width=src_w,
        height=src_h,
        file_size_bytes=src_bytes,
    )

    chunks = plan_video_segregation_chunks(duration_sec, chunk_sec=prof.chunk_sec, overlap_sec=3.0)
    if not chunks:
        return [], ""

    # Keep model list tight (primary + at most 1 fallback) so a busy Flex queue never triggers 24x retry loops
    models_to_try = [settings.gemini_model_clip_intel, "gemini-3.8-flash"]
    ordered_models = list(dict.fromkeys(m for m in models_to_try if m and "lite" not in m.lower()))[:2]

    sys_prompt = (
        "You are an expert Documentary, Lifestyle Vlog, Event & Commercial B-Roll Editor watching a raw camera video "
        "WITH ITS AUDIO TRACK.\n"
        "Your job is to segregate EVERY clean, emotionally rich, reusable **B-roll & reaction highlight interval**.\n"
        "CLASSIFICATION RULES (STRICT):\n"
        "1. `usable_broll` (KEEP if quality_score >= 7): People entering a room/venue, doorway reveals, welcoming "
        "gestures (namaste/handshake/garland/greeting), waving or saying hello to camera/someone, cake cutting, "
        "feeding food/cake, hugging, kids playing, running, dancing, high-action energy, decorations/balloons/lights, "
        "food/gifts/specific objects, product demos, showroom/venue pans, driving/scenic shots — EVEN IF THERE IS "
        "LOUD LAUGHTER, CLAPPING, CHEERING, GREETINGS, OR MUSIC!\n"
        "2. `reaction_gold` (KEEP if quality_score >= 7): Genuine smiles, bursting into laughter, surprised reactions, "
        "emotional crying/tears, clapping, cheering, arguing/fighting/tension, warm candid glances (NOT a presenter "
        "delivering a scripted monologue into a mic).\n"
        "3. `aroll_dialogue` (DO NOT INCLUDE as B-roll): A main speaker/presenter holding a microphone or delivering "
        "a continuous scripted speech/interview monologue.\n"
        "4. `discard_junk` (DO NOT INCLUDE): Shaky camera walks, floor/ceiling/pocket shots, blurry focus hunting, "
        "empty stages/floors/walls where a child or person only flashes at the corner or runs away off-screen, "
        "back-of-head or person's back/clothing/dupatta blocking the lens, or awkward dead air.\n"
        "FRAMING & SUBJECT OCCUPANCY RULE (CRITICAL):\n"
        "- ONLY keep cuts where the main subject/action stays CLEARLY VISIBLE inside the central 70% of the frame "
        "for at least 75% of the cut. NEVER extract clips where most of the frame is an empty floor/wall/stage "
        "or where a person is cropped off the edge or facing completely away from camera.\n"
        "DEEP MULTIMODAL METADATA (MANDATORY ON EVERY CUT):\n"
        "- `actions`: concrete verbs (`entering_room`, `welcoming`, `waving_hello`, `saying_hello`, `hugging`, "
        "`feeding`, `cake_cutting`, `playing`, `running`, `dancing`, `laughing`, `smiling`, `crying`, `fighting`, "
        "`clapping`, `cheering`, `gifting`, `product_demo`, etc.)\n"
        "- `emotions`: exact feelings (`joyful`, `warm_welcoming`, `surprised`, `tearful`, `excited`, `tense`)\n"
        "- `objects_and_decor`: specific items (`birthday_cake`, `balloons`, `decorations`, `flowers`, `gifts`, "
        "`candles`, `doorway`, `vehicle`, `food`, etc.)\n"
        "- `audio_events`: exact sounds HEARD (`laughter`, `clapping`, `cheering`, `greeting_hello`, `music`, "
        "`crying`, `shouting`, `ambient`, `silent`)\n"
        "- `action_energy`: `calm`, `medium`, or `high_action`\n"
        "- `story_beats`: 2-4 storytelling moments where this clip fits best (e.g. `guests arriving and welcoming`, "
        "`birthday cake celebration`, `emotional family hug`)\n"
        "- `safe_for_story_pause`: `true` if this real clip is strong enough to briefly pause A-roll narration "
        "(2.0-3.5s) so viewers feel the emotion/action/nat-sound!\n"
        "TIMING PRECISION:\n"
        "- Return `start_sec` and `end_sec` relative to THIS chunk (`0.0` to `chunk_duration_sec`), trimmed cleanly "
        "INSIDE the stable portion of each shot (skip camera-shake edges!). Length: **2.2s to 9.5s**.\n"
        "- Return `{\"cuts\": []}` if this chunk is purely A-roll talking or shaky junk."
    )

    scratch_parent.mkdir(parents=True, exist_ok=True)
    all_raw_cuts: list[SegregatedCutProposal] = []
    used_model = ""

    with tempfile.TemporaryDirectory(
        prefix="seg_vid_",
        dir=str(scratch_parent),
        ignore_cleanup_errors=True,
    ) as tmp_str:
        tmp_dir = Path(tmp_str)
        total_chunks = len(chunks)
        for idx, (c_start, c_end) in enumerate(chunks):
            c_dur = round(c_end - c_start, 2)
            if on_progress:
                on_progress(
                    round(0.08 + 0.72 * (idx / float(max(1, total_chunks))), 3),
                    f"AI watching chunk {idx + 1}/{total_chunks} ({c_start:.0f}s–{c_end:.0f}s) of "
                    f"{filename or video_path.name}...",
                )
            chunk_mp4 = tmp_dir / f"chunk_{idx:03d}.mp4"
            if not _build_lightweight_analysis_chunk(
                video_path,
                chunk_mp4,
                c_start,
                c_end,
                fps=prof.target_fps,
                height=prof.target_height,
                crf=prof.crf,
                maxrate_kbps=prof.maxrate_kbps,
                audio_bitrate_kbps=prof.audio_bitrate_kbps,
            ):
                continue

            handle: UploadedMediaHandle | None = None
            try:
                handle = ai.upload_media(chunk_mp4, mime_type="video/mp4")
                user_prompt = (
                    f"Watch this {c_dur:.1f}-second video chunk (taken from {c_start:.1f}s–{c_end:.1f}s of "
                    f"'{filename or video_path.name}'). Identify ONLY clean, stable `usable_broll` or "
                    "`reaction_gold` intervals (2.5s–9.5s, quality_score >= 7). Return timestamps relative to "
                    f"0.0s..{c_dur:.1f}s. Return empty `cuts: []` if this chunk is purely A-roll talking or shaky junk."
                )
                resp: SegregatedChunkResponse | None = None
                with api_cost_context(project_id, "broll_segregator"):
                    for mdl in ordered_models:
                        try:
                            resp = ai.generate_structured(
                                system_prompt=sys_prompt,
                                user_prompt=user_prompt,
                                response_model=SegregatedChunkResponse,
                                model=mdl,
                                media=[handle],
                                max_retries=2,
                            )
                            if resp is not None:
                                used_model = mdl
                                break
                        except Exception:  # noqa: BLE001
                            continue

                if resp and resp.cuts:
                    for item in resp.cuts:
                        if item.segment_type not in ("usable_broll", "reaction_gold"):
                            continue
                        if item.quality_score < min_quality:
                            continue
                        # Map chunk-local timestamps back to exact full-video timeline!
                        abs_s = max(c_start, min(c_end - 2.2, c_start + float(item.start_sec)))
                        abs_e = max(abs_s + 2.2, min(c_end, c_start + float(item.end_sec)))
                        if abs_e - abs_s > 10.0:
                            abs_e = abs_s + 9.0
                        if abs_e - abs_s < 2.2:
                            continue
                        clean_slug = re.sub(r"[^a-z0-9]+", "_", item.slug_title.lower()).strip("_")[:28] or "broll"
                        all_raw_cuts.append(
                            item.model_copy(
                                update={
                                    "start_sec": round(abs_s, 2),
                                    "end_sec": round(abs_e, 2),
                                    "slug_title": clean_slug,
                                }
                            )
                        )
            finally:
                if handle is not None:
                    try:
                        ai.cleanup_media(handle)
                    except Exception:  # noqa: BLE001
                        pass
                chunk_mp4.unlink(missing_ok=True)

    # Deduplicate overlapping proposals (e.g. from 3s chunk seams), keeping highest quality_score
    accepted: list[SegregatedCutProposal] = []
    for cand in sorted(all_raw_cuts, key=lambda c: (c.quality_score, c.end_sec - c.start_sec), reverse=True):
        if any(not (cand.end_sec <= prev.start_sec + 0.3 or cand.start_sec >= prev.end_sec - 0.3) for prev in accepted):
            continue
        accepted.append(cand)
        if len(accepted) >= max_cuts:
            break
    accepted.sort(key=lambda c: c.start_sec)
    return accepted, used_model


def segregate_and_save_brolls_from_video(
    video_path: Path,
    shared_broll_folder: str | Path,
    *,
    project_id: str | None = None,
    faces_folder: str | Path | None = None,
    force_refresh: bool = False,
    min_quality: int = 8,
    max_cuts: int = 12,
    provider: AIProvider | None = None,
    on_progress: ProgressFn | None = None,
) -> dict[str, Any]:
    """End-to-end auto-segregator: watch raw clip -> cut clean B-roll MP4s -> index inside Shared B-Roll Folder.

    Deletion-safe: stores source fingerprint manifest in `<broll_folder>/_ai_studio_intel/segregation_manifests/`
    so if the user deletes an unwanted B-roll clip directly from the folder, it is NEVER recreated on re-scan.
    """
    from app.services.clip_intelligence import analyze_single_clip_intelligence, clip_folder_for_asset
    from app.services.folder_vault import (
        FolderVaultIndex,
        VaultClipEntry,
        VaultSceneSegment,
        _classify_orientation,
        _cut_broll_subclip_ffmpeg,
        _file_fingerprint,
        _write_folder_index,
        detect_broll_windows_in_long_video,
        folder_intel_dir,
        load_folder_vault_index,
    )

    src = Path(video_path).resolve()
    if not src.is_file():
        return {"skipped": True, "reason": "source_missing", "extracted_cuts_count": 0, "extracted_cuts": []}

    target_dir = Path(shared_broll_folder).resolve()
    target_dir.mkdir(parents=True, exist_ok=True)
    target_intel = folder_intel_dir(target_dir)

    src_fp = _file_fingerprint(src)
    prev_manifest = load_segregation_manifest(target_intel, src_fp)
    if prev_manifest and not force_refresh:
        return {
            "skipped": True,
            "reason": "already_segregated_cached",
            "extracted_cuts_count": 0,
            "extracted_cuts": [],
            "previously_exported": prev_manifest.exported_filenames,
        }

    try:
        pr_src = probe_media(src)
        dur = float(pr_src.duration_sec or 0.0)
        src_w = int(pr_src.width or 1080)
        src_h = int(pr_src.height or 1920)
        src_has_aud = bool(pr_src.has_audio)
    except Exception:  # noqa: BLE001
        return {"skipped": True, "reason": "probe_failed", "extracted_cuts_count": 0, "extracted_cuts": []}

    if dur < 15.0:
        return {"skipped": True, "reason": "clip_too_short", "extracted_cuts_count": 0, "extracted_cuts": []}

    proposals, model_used = segregate_video_brolls_with_ai(
        src,
        duration_sec=dur,
        scratch_parent=target_intel,
        filename=src.name,
        project_id=project_id,
        provider=provider,
        min_quality=min_quality,
        max_cuts=max_cuts,
        on_progress=on_progress,
    )

    # Graceful offline/mock fallback if AI was explicitly skipped/offline
    if not proposals and model_used == "skipped_mock_or_short":
        silent_wins = detect_broll_windows_in_long_video(src, duration_sec=dur)
        proposals = [
            SegregatedCutProposal(
                start_sec=s,
                end_sec=e,
                segment_type="usable_broll",
                slug_title="scene",
                visual_summary=f"Visual B-roll segment ({s:.1f}s–{e:.1f}s) from {src.name}",
                tags=["broll", "auto_cut"],
                quality_score=7,
                audio_profile="silent",
                recommended_insert_mode="overlay_muted",
            )
            for s, e in silent_wins[:max_cuts]
        ]

    # Prune any clips the user already deleted directly from the Shared B-Roll Folder!
    existing = load_folder_vault_index(target_dir)
    existing_clips = [c for c in (existing.clips if existing else []) if Path(c.file_path).is_file()]
    existing_names = {c.filename.lower() for c in existing_clips}

    stem = sanitize_filename(src.stem)
    extracted_cuts: list[str] = []
    total_props = max(1, len(proposals))

    for p_idx, prop in enumerate(proposals):
        if on_progress:
            on_progress(
                round(0.80 + 0.18 * (p_idx / float(total_props)), 3),
                f"Cutting B-roll highlight {p_idx + 1}/{len(proposals)}: {prop.slug_title} "
                f"({prop.start_sec:.1f}s–{prop.end_sec:.1f}s)...",
            )
        cut_name = (
            f"{stem}_broll_{prop.slug_title}_{int(round(prop.start_sec)):04d}s_{int(round(prop.end_sec)):04d}s.mp4"
        )
        dest_cut = target_dir / cut_name
        if cut_name.lower() in existing_names and dest_cut.is_file():
            continue
        if not _cut_broll_subclip_ffmpeg(src, dest_cut, prop.start_sec, prop.end_sec):
            continue

        framing_ok, framing_reason = assess_broll_clip_framing_quality(dest_cut)
        if not framing_ok:
            dest_cut.unlink(missing_ok=True)
            continue

        extracted_cuts.append(cut_name)
        existing_names.add(cut_name.lower())

        fp_hash = _file_fingerprint(dest_cut)
        cut_clip_id = f"bro_{fp_hash[:10]}"
        try:
            pr_cut = probe_media(dest_cut)
            c_dur = max(0.5, float(pr_cut.duration_sec or (prop.end_sec - prop.start_sec)))
            c_w = int(pr_cut.width or src_w)
            c_h = int(pr_cut.height or src_h)
            c_has_aud = bool(pr_cut.has_audio)
        except Exception:  # noqa: BLE001
            c_dur = max(0.5, prop.end_sec - prop.start_sec)
            c_w, c_h, c_has_aud = src_w, src_h, src_has_aud

        thumb_p: str | None = None
        sheet_p: str | None = None
        cut_scenes: list[VaultSceneSegment] = []
        try:
            ci_cut = analyze_single_clip_intelligence(
                project_id=project_id or f"folder_{target_dir.name}",
                asset_id=cut_clip_id,
                filename=dest_cut.name,
                video_path=dest_cut,
                intel_root=target_intel,
                force_refresh=False,
                provider=provider,
                run_ai_vision=False,
            )
            if ci_cut.scenes:
                thumb_p = ci_cut.scenes[0].keyframe_path
                for sc in ci_cut.scenes:
                    cut_scenes.append(
                        VaultSceneSegment(
                            start_sec=round(float(sc.start_sec), 2),
                            end_sec=round(float(sc.end_sec), 2),
                            visual_summary=prop.visual_summary or sc.visual_summary,
                            subjects=list(prop.subjects or sc.subjects_in_frame),
                            lighting=sc.lighting_summary or "balanced",
                            motion_level=sc.shot_type or "steady",
                            keyframe_path=sc.keyframe_path,
                        )
                    )
            cf = clip_folder_for_asset(target_intel, cut_clip_id, dest_cut.name)
            cs_f = cf / "keyframes" / "contact_sheet.jpg"
            if cs_f.is_file():
                sheet_p = str(cs_f)
        except Exception:  # noqa: BLE001
            pass

        eff_vol = (
            0.0
            if prop.recommended_insert_mode == "cutaway_insert_pause_aroll"
            else (-16.0 if prop.recommended_insert_mode == "overlay_ducked_sfx" else -60.0)
        )
        existing_clips.append(
            VaultClipEntry(
                clip_id=cut_clip_id,
                fingerprint=fp_hash,
                filename=dest_cut.name,
                file_path=str(dest_cut),
                folder_category="broll",
                duration_sec=round(c_dur, 3),
                width=c_w,
                height=c_h,
                orientation=_classify_orientation(c_w, c_h),
                has_audio=c_has_aud,
                mean_volume_db=-55.0 if prop.recommended_insert_mode == "overlay_muted" else -24.0,
                speech_ratio=0.0,
                triage_bucket="pure_broll_silent",
                audio_profile=prop.audio_profile,
                recommended_insert_mode=prop.recommended_insert_mode,
                default_volume_db=eff_vol,
                usable_as_broll=True,
                visual_summary=prop.visual_summary or f"AI-segregated B-roll ({prop.slug_title}) from {src.name}",
                subjects=list(prop.subjects),
                emotions=prop.emotions or ("expressive" if prop.segment_type == "reaction_gold" else "neutral"),
                actions=list(prop.actions),
                objects_and_decor=list(prop.objects_and_decor),
                audio_events=list(prop.audio_events),
                action_energy=prop.action_energy,
                story_beats=list(prop.story_beats),
                safe_for_story_pause=bool(
                    prop.safe_for_story_pause
                    or (prop.segment_type == "reaction_gold" and prop.quality_score >= 8)
                ),
                tags=list(
                    dict.fromkeys(
                        [
                            "broll",
                            prop.segment_type,
                            prop.slug_title,
                            *prop.actions,
                            *prop.objects_and_decor,
                            *prop.audio_events,
                            *prop.tags,
                        ]
                    )
                )[:24],
                best_start_sec=0.0,
                best_end_sec=round(min(c_dur, 6.0), 3),
                thumbnail_path=thumb_p,
                contact_sheet_path=sheet_p,
                scenes=cut_scenes,
                source_parent_file=src.name,
            )
        )

    # Save deletion-safe manifest so user-deleted clips are NEVER recreated on future scans!
    save_segregation_manifest(
        target_intel,
        SegregationManifest(
            source_filename=src.name,
            source_fingerprint=src_fp,
            source_duration_sec=round(dur, 2),
            total_proposals=len(proposals),
            exported_filenames=extracted_cuts,
            model_used=model_used,
        ),
    )

    updated = FolderVaultIndex(
        folder_path=str(target_dir),
        folder_category="broll",
        intel_dir=str(target_intel),
        total_clips=len(existing_clips),
        newly_analyzed_count=len(extracted_cuts),
        cached_skipped_count=max(0, len(existing_clips) - len(extracted_cuts)),
        dialogue_count=sum(1 for e in existing_clips if e.triage_bucket == "dialogue_clip"),
        pure_broll_count=sum(1 for e in existing_clips if e.triage_bucket == "pure_broll_silent"),
        comedy_meme_count=sum(1 for e in existing_clips if e.triage_bucket == "comedy_meme"),
        clips=existing_clips,
    )
    _write_folder_index(updated, target_intel)

    # Optionally tag known faces on the newly cut B-roll clips (zero API cost!)
    if extracted_cuts and faces_folder and Path(faces_folder).is_dir():
        try:
            from app.services.face_library import scan_and_catalog_faces

            scan_and_catalog_faces(
                faces_folder=faces_folder,
                broll_folder=target_dir,
            )
        except Exception:  # noqa: BLE001
            pass

    if on_progress:
        on_progress(
            1.0,
            f"AI Video Segregator saved {len(extracted_cuts)} B-roll highlight(s) from "
            f"{src.name} into {target_dir.name}",
        )
    return {
        "skipped": False,
        "source_filename": src.name,
        "broll_folder": str(target_dir),
        "model_used": model_used,
        "extracted_cuts_count": len(extracted_cuts),
        "extracted_cuts": extracted_cuts,
        "shared_broll_total": len(existing_clips),
    }
