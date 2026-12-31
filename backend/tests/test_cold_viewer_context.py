"""Regression tests for all 5 Cold-Viewer Clarity & Context-Bridging features + Gemini 3.8 Flash TTS."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

from app.config import get_settings
from app.core.cost_tracker import compute_call_cost_usd
from app.core.ffmpeg_utils import probe_media, run_ffmpeg
from app.core.render_primitives import EffectRenderContext
from app.schemas.composition import CompositionEvent, EventPosition
from app.schemas.script import ScriptSegment, TakeOption
from app.schemas.shorts import PlannedShortVideo, ShortsPlanDocument
from app.schemas.transcript import ClipTranscript, TranscriptDocument, TranslatedSegmentSpan, WordTimestamp
from app.services.effect_registry import get_effect_registry
from app.services.shorts_planner import _clamp_shorts_plan
from app.services.voice_bridge_service import (
    normalize_uploaded_mic_bridge,
    prepend_voiceover_bridge_to_aroll,
    resolve_bcp47_language,
    synthesize_voiceover_bridge,
)


def _sample_transcript() -> TranscriptDocument:
    words = [
        WordTimestamp(id="w1", text="No", start_sec=0.2, end_sec=0.4),
        WordTimestamp(id="w2", text="water,", start_sec=0.5, end_sec=0.9),
        WordTimestamp(id="w3", text="no", start_sec=1.0, end_sec=1.2),
        WordTimestamp(id="w4", text="washroom.", start_sec=1.3, end_sec=1.8),
        WordTimestamp(id="w5", text="32-lakh", start_sec=2.0, end_sec=2.6),
        WordTimestamp(id="w6", text="cars", start_sec=2.7, end_sec=3.1),
        WordTimestamp(id="w7", text="outside.", start_sec=3.2, end_sec=3.8),
    ]
    return TranscriptDocument(
        project_id="proj_test_cv",
        clips=[
            ClipTranscript(
                asset_id="a1",
                filename="embassy.mp4",
                duration_sec=40.0,
                language="Tamil",
                english_translation="No water, no washroom. 32-lakh cars outside.",
                translated_segments=[
                    TranslatedSegmentSpan(
                        start_sec=0.2,
                        end_sec=3.8,
                        text="தண்ணி இல்ல. வாஷ்ரூம் இல்ல.",
                        english_text="No water, no washroom. 32-lakh cars outside.",
                    )
                ],
                words=words,
            )
        ],
    )


def test_cold_viewer_clarity_audit_upgrades_vague_short_filters_fragment_and_tags_series() -> None:
    """Shorts opening with vague context must auto-upgrade to context_banner_only & thin fragments drop."""
    tr = _sample_transcript()

    def _make_short(sid: str, title: str, start: float, end: float, en_txt: str, **extra) -> PlannedShortVideo:
        return PlannedShortVideo(
            short_id=sid,
            title=title,
            duration_tier="1_min",
            tier_max_sec=60,
            hook_line=en_txt,
            opening_setup=en_txt,
            estimated_duration_sec=end - start,
            segments=[
                ScriptSegment(
                    segment_id=f"seg_{sid}",
                    order=0,
                    take_group_id=f"tg_{sid}",
                    selected_take_id=f"tk_{sid}",
                    point_label="Hook",
                    text=en_txt,
                    english_translation=en_txt,
                    takes=[
                        TakeOption(
                            take_id=f"tk_{sid}",
                            asset_id="a1",
                            start_sec=start,
                            end_sec=end,
                            rank=1,
                            quality_score=0.9,
                        )
                    ],
                    included=True,
                )
            ],
            **extra,
        )

    plan = ShortsPlanDocument(
        project_id="proj_test_cv",
        transcript_version=1,
        shorts=[
            # 1. Vague opening ("No water, no washroom...") falsely labeled native_clear -> MUST upgrade!
            _make_short(
                "short_01",
                "32-Lakh Cars, Zero Washrooms at Chinese Embassy",
                0.2,
                30.0,
                "No water, no washroom. 32-lakh cars outside.",
                context_strategy="native_clear",
                cold_viewer_clarity_score=9.0,
            ),
            # 2. Clear native Short
            _make_short(
                "short_02",
                "Worst Experience at Chinese Embassy at 6 AM",
                0.2,
                35.0,
                "It is 6 AM at the Chinese Embassy in Delhi and look at this queue.",
                context_strategy="native_clear",
                cold_viewer_clarity_score=9.2,
            ),
            # 3. Third 1-min Short so series labels Part 1..3 auto-assign
            _make_short(
                "short_03",
                "Informal Token 125 at 1:30 AM",
                5.0,
                36.0,
                "There are no tokens, people assign tokens themselves.",
                context_strategy="voiceover_bridge_plus_banner",
                cold_viewer_clarity_score=5.5,
                opening_context_location="CHINESE EMBASSY, DELHI",
                opening_context_headline="1:30 AM China Visa Self-Made Token System",
                voiceover_bridge_script_spoken="டெல்லி சைனீஸ் எம்பஸில அதிகாலை 1:30 மணிக்கு என்ன நடக்குது பாருங்க!",
            ),
            # 4. Ultra-thin (<18s) unfixable fragment with low clarity (<5.0) & no headline -> MUST drop!
            _make_short(
                "short_04",
                "",
                10.0,
                18.0,
                "So nobody sits on that side.",
                context_strategy="native_clear",
                cold_viewer_clarity_score=3.5,
                opening_context_headline="",
            ),
        ],
    )

    clamped = _clamp_shorts_plan(plan, tr, total_speech_sec=120.0)
    titles = [s.title for s in clamped.shorts]
    assert "" not in titles
    assert len(clamped.shorts) == 3

    vague_sh = next(s for s in clamped.shorts if "32-Lakh" in s.title)
    assert vague_sh.context_strategy == "context_banner_only"
    assert vague_sh.opening_context_headline != ""
    assert vague_sh.cold_viewer_clarity_score <= 7.0

    # Series labels auto-assigned cleanly across 3+ 1-min Shorts
    assert all(s.series_label.startswith("Part ") for s in clamped.shorts)


def test_cold_viewer_context_banner_plugin_discovered_and_renders_cleanly() -> None:
    """Zero-Touch `cold_viewer_context_banner` plugin must auto-discover and render face-safely in portrait."""
    registry = get_effect_registry()
    item = registry.get("cold_viewer_context_banner")
    assert item is not None, "cold_viewer_context_banner was not discovered in effects_registry!"

    mod = registry.load_python_renderer("cold_viewer_context_banner")
    assert mod is not None and hasattr(mod, "draw_overlay_rgba")

    frame_bgr = np.full((1280, 720, 3), 30, dtype=np.uint8)
    ctx = EffectRenderContext(width=720, height=1280, fps=30, duration_sec=40.0, current_frame_bgr=frame_bgr)
    ev = CompositionEvent(
        event_id="evt_ctx",
        effect_id="cold_viewer_context_banner",
        track="motion_graphics",
        start_sec=0.0,
        end_sec=5.0,
        position=EventPosition(anchor="top_band", x_norm=0.5, y_norm=0.11),
        parameters={
            "location_tag": "CHINESE EMBASSY, DELHI · 6 AM",
            "headline": "200+ Indian CEOs Sleeping on the Road for a China Visa",
            "series_label": "PART 2",
            "accent_color": "#f59e0b",
        },
        justification="cold viewer context",
    )
    canvas = Image.new("RGBA", (720, 1280), (0, 0, 0, 0))
    mod.draw_overlay_rgba(canvas, 0.45, 40, ev, ctx)
    bbox = canvas.getbbox()
    assert bbox is not None
    assert bbox[0] >= 10 and bbox[2] <= 710
    assert bbox[1] >= 15 and bbox[3] <= 420  # Strictly in upper face-safe zone!


def test_gemini_38_flash_tts_pricing_language_and_bridge_stitcher(tmp_path: Path, monkeypatch) -> None:
    """Verify Tamil language detection, ~₹0.07 TTS cost pricing, mic normalization, and A-roll prepend + timestamp shift."""
    # 1. Language detection
    assert resolve_bcp47_language("Tamil") == "ta-IN"
    assert resolve_bcp47_language("", "டெல்லி சைனீஸ் எம்பஸில") == "ta-IN"
    assert resolve_bcp47_language("Hindi") == "hi-IN"

    # 2. Cost efficiency check: 3s Tamil voiceover (~20 input tokens, ~75 audio output tokens) < $0.002 (< ₹0.20!)
    usd = compute_call_cost_usd("gemini-3.8-flash-tts", input_tokens=20, output_tokens=75, service_tier="standard")
    assert 0.0 < usd < 0.002, f"Unexpected 3s TTS cost: ${usd}"

    # 3. Synthesize mock 3s TTS bridge + prepend onto real synthetic A-roll MP4 and verify timestamp shift!
    monkeypatch.setenv("AI_PROVIDER", "mock")
    get_settings.cache_clear()

    tts_wav = tmp_path / "bridge_tts.wav"
    tts_res = synthesize_voiceover_bridge(
        script_text="டெல்லி சைனீஸ் எம்பஸில அதிகாலை 2 மணிக்கு என்ன நடக்குது பாருங்க!",
        output_wav=tts_wav,
        language_code="ta-IN",
        storage_root=tmp_path,
    )
    assert Path(tts_res["audio_path"]).is_file()
    assert tts_res["duration_sec"] >= 2.0

    # Also test browser mic normalization
    mic_norm = tmp_path / "mic_norm.wav"
    _, mic_dur = normalize_uploaded_mic_bridge(tts_wav, mic_norm)
    assert mic_norm.is_file() and mic_dur >= 2.0

    # Create a 3s A-roll MP4 and prepend the 3s bridge onto it
    aroll = tmp_path / "a_roll_v1.mp4"
    run_ffmpeg(
        [
            "-y",
            "-f",
            "lavfi",
            "-i",
            "color=c=navy:s=360x640:r=30:d=3",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:sample_rate=48000:duration=3,volume=0.2",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            str(aroll),
        ]
    )
    tr = _sample_transcript()
    orig_first_start = tr.clips[0].words[0].start_sec

    out_mp4, shifted_tr, added_sec = prepend_voiceover_bridge_to_aroll(
        a_roll_mp4=aroll,
        stitched_transcript=tr,
        bridge_wav_path=tts_wav,
        bridge_script_spoken="டெல்லி சைனீஸ் எம்பஸில பாருங்க",
        bridge_script_en="Look at what happens at the Chinese Embassy in Delhi",
    )
    assert out_mp4.is_file()
    assert added_sec >= 2.0
    final_dur = probe_media(out_mp4).duration_sec
    assert final_dur >= 3.0 + added_sec - 0.35

    # Original word w1 must be shifted forward cleanly by `+added_sec` and bridge words prepended!
    w1_shifted = next(w for w in shifted_tr.clips[0].words if w.id == "w1")
    assert abs(w1_shifted.start_sec - (orig_first_start + added_sec)) <= 0.05
    assert shifted_tr.clips[0].words[0].id == "bridge_w001"
    assert shifted_tr.clips[0].translated_segments[0].english_text.startswith("Look at what happens")
