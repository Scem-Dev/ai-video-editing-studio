"""Regression tests for the 5-part Studio Quality Upgrade:
1. Zero default-text leaks & fragment/duplicate-word cleanup across all skills
2. Active ColorHunt palette unification across Amethyst, Lightbox & Eclipse
3. Dramatic Skill Morph hero vector sizing, amplified motion, & niche-icon guards
4. Reading-speed & sentence-aware skill durations (Autopilot + Step-by-Step)
5. Strict B-roll domain-lock & unusable-clip flagging + library counts
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image

from app.core.amethyst_styles import (
    _amethyst_lilac_bgr,
    render_am_exploded_glass_stack,
    render_am_violet_stage,
)
from app.core.color_palettes import StudioColorPalette, active_studio_palette_context
from app.core.eclipse_styles import _ec_dark_palette_bgr, render_ec_3d_polyhedron
from app.core.lightbox_styles import _lightbox_spotlight_bgr, render_lb_chrome_stopwatch
from app.core.overlay_effects_lib import render_overlay_by_style
from app.core.render_primitives import EffectRenderContext
from app.core.skill_morph_engine import (
    assign_composition_morph_profiles,
    compute_vector_motion_transform,
)
from app.schemas.composition import CompositionDocument, CompositionEvent
from app.schemas.edl import Resolution
from app.services.broll_library_manager import list_broll_library_items
from app.services.effect_registry import get_effect_registry
from app.services.folder_vault import (
    FolderVaultIndex,
    VaultClipEntry,
    _write_folder_index,
    detect_unusable_broll_from_metadata,
    folder_intel_dir,
    infer_clip_domain_category,
    search_vault_folders,
)
from app.services.skill_diversity_engine import (
    build_params_for_diverse_skill,
    enforce_readable_skill_durations,
    is_coherent_graphic_phrase,
)
from app.services.vector_vault import match_vector_for_context

_TEST_PALETTE = StudioColorPalette(
    id="test_sunset_navy",
    name="Sunset Navy",
    category="dark",
    themes=("editorial",),
    surface_dark_hex="#0F1E36",
    primary_hex="#F97316",
    secondary_hex="#38BDF8",
    accent_hex="#FACC15",
    highlight_hex="#FB923C",
    surface_light_hex="#F8FAFC",
)


def _mock_event(params: dict) -> SimpleNamespace:
    return SimpleNamespace(
        parameters=params,
        position=SimpleNamespace(x_norm=0.5, y_norm=0.32),
    )


def test_default_text_leaks_and_fragments_eliminated() -> None:
    # Fragments and boilerplate leaks must be rejected
    for bad in [
        "IT",
        "DIDNT",
        "HAVING",
        "STANDING IN THE",
        "THE SITUATION OF",
        "BRAND",
        "FOCUS",
        "AI ASSISTANT",
        "NOT A MINUTE BEFORE",
        "AI Studio Auto-Stitched",
    ]:
        assert not is_coherent_graphic_phrase(bad), f"Expected fragment/boilerplate rejected: {bad!r}"

    # Real editorial phrases must pass
    assert is_coherent_graphic_phrase("PROPER PROCEDURE")
    assert is_coherent_graphic_phrase("45 MINUTES WAITING")

    # Duplicate hero_word/stage_word/bottom_line must not repeat ("PROPER / PROCEDURE / Procedure")
    reg = get_effect_registry()
    p_dup = build_params_for_diverse_skill(
        "am_violet_stage",
        reg,
        headline="PROPER PROCEDURE",
        kicker="PROPER PROCEDURE",
        subtitle="PROPER PROCEDURE",
        items=[],
    )
    assert p_dup.get("stage_word") or p_dup.get("headline")
    assert str(p_dup.get("stage_word") or "").upper() != "FOCUS"
    assert str(p_dup.get("stage_word") or "").upper() != "BRAND"

    p_ec = build_params_for_diverse_skill(
        "ec_3d_polyhedron",
        reg,
        headline="PROPER PROCEDURE",
        kicker="PROPER",
        subtitle="PROPER PROCEDURE",
        items=[],
    )
    assert p_ec.get("big_line")
    assert str(p_ec.get("small_line") or "").lower() != str(p_ec.get("big_line") or "").lower()

    # Empty params on Amethyst / Lightbox / Eclipse / Claude UI / 3D overlays render cleanly with active palette
    with active_studio_palette_context(_TEST_PALETTE):
        base = np.full((720, 405, 3), 24, dtype=np.uint8)
        ctx = EffectRenderContext(width=405, height=720, fps=30.0, duration_sec=10.0)
        for fn, params in [
            (render_am_violet_stage, {}),
            (render_am_exploded_glass_stack, {}),
            (render_lb_chrome_stopwatch, {"subtext": "Embassy doors open"}),
            (render_ec_3d_polyhedron, {"small_line": "PROPER", "big_line": "PROCEDURE"}),
        ]:
            out = fn(base.copy(), 0.45, 15, _mock_event(params), ctx)
            assert out.shape == base.shape

        canvas = Image.new("RGBA", (405, 720), (0, 0, 0, 0))
        render_overlay_by_style("claude_ui", canvas, 0.5, 15, _mock_event({"text": "Wait 45 minutes"}), ctx)
        render_overlay_by_style("couch_wall", canvas, 0.5, 15, _mock_event({"headline": "Visa Queue"}), ctx)
        assert canvas.size == (405, 720)


def test_colorhunt_palette_unifies_amethyst_lightbox_and_eclipse() -> None:
    with active_studio_palette_context(_TEST_PALETTE):
        # Amethyst must NOT default to bright pastel lavender (#EFE3F8 => mean ~236) when a dark palette is active
        am_bg = _amethyst_lilac_bgr(200, 360)
        assert float(am_bg.mean()) < 120.0

        # Lightbox must NOT flash blinding studio white (#F2F2F2 => mean ~240) when a dark palette is active
        lb_bg = _lightbox_spotlight_bgr(200, 360)
        assert float(lb_bg.mean()) < 130.0

        # Eclipse must use rich palette dark tone rather than pure #000000
        ec_bg = _ec_dark_palette_bgr(200, 360)
        assert float(ec_bg.mean()) > 8.0
        assert float(ec_bg.mean()) < 110.0


def test_skill_morph_drama_and_niche_icon_guard() -> None:
    # Amplified motion transform produces visible displacement/scale drama on entry
    dx, dy, sc, rot, alpha = compute_vector_motion_transform("bounce_drop", 0.04, 2, 120)
    assert abs(dy) > 30.0 or abs(rot) > 2.0
    assert 0.0 <= alpha <= 1.0

    # Assign morph attaches dramatic parameters and valid vector_id on composition events
    doc = CompositionDocument(
        composition_version=1,
        master_cut_version=1,
        project_id="proj_test",
        source_video_path="dummy.mp4",
        resolution=Resolution(width=720, height=1280),
        fps=30.0,
        duration_sec=20.0,
        events=[
            CompositionEvent(
                event_id="ev_poly",
                effect_id="ec_3d_polyhedron",
                track="motion_graphics",
                start_sec=2.0,
                end_sec=5.0,
                parameters={"small_line": "WAITING", "big_line": "QUEUE"},
            )
        ],
    )
    doc = assign_composition_morph_profiles(doc, genre="business_tech_explainer")
    morph = doc.events[0].parameters.get("_morph") or {}
    assert morph.get("vector_id")
    assert morph.get("vector_motion")

    # Niche icons (laptop_code, shopping_cart, birthday_cake) must NEVER match unrelated embassy frustration
    matched = match_vector_for_context(
        "Standing in line outside the embassy for 45 minutes feeling frustrated",
    )
    if matched is not None:
        assert matched.get("id") not in {
            "laptop_code",
            "shopping_cart",
            "shopping_bag",
            "birthday_cake",
            "ev_scooter",
            "electric_car",
        }


def test_reading_speed_and_sentence_aware_skill_durations() -> None:
    stitched_transcript = SimpleNamespace(
        clips=[
            SimpleNamespace(
                translated_segments=[
                    SimpleNamespace(start_sec=10.0, end_sec=14.8),
                    SimpleNamespace(start_sec=15.0, end_sec=18.0),
                ]
            )
        ]
    )
    events = [
        CompositionEvent(
            event_id="ev_1",
            effect_id="claude_ui",
            track="motion_graphics",
            start_sec=10.2,
            end_sec=11.6,  # Way too fast (1.4s) for 8 words!
            parameters={"text": "Stand outside the embassy for forty five minutes"},
        ),
        CompositionEvent(
            event_id="ev_2",
            effect_id="am_ribbon_banner",
            track="motion_graphics",
            start_sec=15.2,
            end_sec=16.5,
            parameters={"hero_word": "SECURITY", "bottom_line": "CHECK"},
        ),
    ]
    adjusted = enforce_readable_skill_durations(
        events,
        total_duration_sec=30.0,
        stitched_transcript=stitched_transcript,
    )
    first = adjusted[0]
    second = adjusted[1]
    # First card must expand to comfortable reading speed AND cover near the sentence end (~14.8s), without colliding!
    assert (first.end_sec - first.start_sec) >= 4.0
    assert first.end_sec <= second.start_sec - 0.14


def test_broll_strict_domain_lock_and_unusable_library_detection(tmp_path: Path) -> None:
    broll_dir = tmp_path / "Amar_Broll"
    broll_dir.mkdir(parents=True)

    # Create dummy clip files on disk
    f_kitkat = broll_dir / "daughter_kitkat_birthday.mp4"
    f_noodles = broll_dir / "hongs_kitchen_noodles.mp4"
    f_card = broll_dir / "arpit_pamnani_visiting_card.mp4"
    f_empty_stage = broll_dir / "kid_corner_empty_stage.mp4"
    f_embassy = broll_dir / "embassy_queue_outside.mp4"
    for f in (f_kitkat, f_noodles, f_card, f_empty_stage, f_embassy):
        f.write_bytes(b"\x00\x00\x00\x18ftypmp42")

    clips = [
        VaultClipEntry(
            clip_id="c1",
            fingerprint="fp1",
            filename=f_kitkat.name,
            file_path=str(f_kitkat),
            folder_category="broll",
            duration_sec=5.0,
            usable_as_broll=True,
            triage_bucket="pure_broll_silent",
            visual_summary="Young daughter opening door holding KitKat chocolate at birthday party in Delhi",
            subjects=["daughter", "child"],
            actions=["opening", "smiling"],
            tags=["birthday", "kitkat", "door", "delhi", "people"],
            domain_category="family_birthday",
            framing_quality_score=8,
        ),
        VaultClipEntry(
            clip_id="c2",
            fingerprint="fp2",
            filename=f_noodles.name,
            file_path=str(f_noodles),
            folder_category="broll",
            duration_sec=4.5,
            usable_as_broll=True,
            triage_bucket="pure_broll_silent",
            visual_summary="Eating noodles from Hong's Kitchen box on table inside room in Delhi",
            subjects=["noodles", "food"],
            tags=["food", "noodles", "hong", "kitchen", "table", "delhi", "waiting"],
            domain_category="food_dining",
            framing_quality_score=8,
        ),
        VaultClipEntry(
            clip_id="c3",
            fingerprint="fp3",
            filename=f_card.name,
            file_path=str(f_card),
            folder_category="broll",
            duration_sec=3.0,
            usable_as_broll=True,
            triage_bucket="pure_broll_silent",
            visual_summary="Close up of Arpit Pamnani Sanjay International visiting card with phone numbers",
            subjects=["visiting card"],
            tags=["card", "office", "delhi", "procedure"],
            domain_category="business_card_or_text",
            framing_quality_score=4,
            is_unusable_broll=True,
            unusable_reason="Close-up visiting card with phone numbers",
        ),
        VaultClipEntry(
            clip_id="c4",
            fingerprint="fp4",
            filename=f_empty_stage.name,
            file_path=str(f_empty_stage),
            folder_category="broll",
            duration_sec=6.0,
            usable_as_broll=True,
            triage_bucket="pure_broll_silent",
            visual_summary="Child running away in the corner of the frame while mostly empty stage fills screen",
            subjects=["stage"],
            tags=["stage", "empty", "running", "embassy", "queue", "visa"],
            domain_category="unusable",
            framing_quality_score=2,
            is_unusable_broll=True,
            unusable_reason="Empty stage fills frame; subject barely visible in corner",
        ),
        VaultClipEntry(
            clip_id="c5",
            fingerprint="fp5",
            filename=f_embassy.name,
            file_path=str(f_embassy),
            folder_category="broll",
            duration_sec=5.5,
            usable_as_broll=True,
            triage_bucket="pure_broll_silent",
            visual_summary="People standing in visa queue outside embassy gate holding passports",
            subjects=["embassy", "passport", "queue"],
            tags=["embassy", "visa", "queue", "passport", "consulate"],
            domain_category="embassy_government",
            framing_quality_score=9,
        ),
    ]
    intel = folder_intel_dir(broll_dir)
    _write_folder_index(
        FolderVaultIndex(
            folder_path=str(broll_dir),
            folder_category="broll",
            intel_dir=str(intel),
            total_clips=len(clips),
            pure_broll_count=len(clips),
            clips=clips,
        ),
        intel,
    )

    # 1. Embassy query MUST match ONLY embassy clip (never birthday KitKat, noodles, visiting card, or empty stage!)
    hit_embassy = search_vault_folders(
        "embassy doors open standing in visa queue passport waiting in Delhi",
        broll_folder=broll_dir,
    )
    assert hit_embassy is not None
    assert hit_embassy.clip_id == "c5"

    # Even if c5 is excluded, embassy query MUST return None rather than leaking birthday/noodles/card/empty-stage!
    hit_embassy_no_c5 = search_vault_folders(
        "embassy doors open standing in visa queue waiting card table office Delhi",
        broll_folder=broll_dir,
        exclude_paths={str(f_embassy)},
    )
    assert hit_embassy_no_c5 is None

    # 2. Birthday query MUST still find the birthday KitKat clip!
    hit_bday = search_vault_folders(
        "daughter birthday celebration kitkat chocolate party",
        broll_folder=broll_dir,
    )
    assert hit_bday is not None
    assert hit_bday.clip_id == "c1"

    # 3. Food query MUST still find the noodles clip!
    hit_food = search_vault_folders(
        "eating noodles dinner hong kitchen restaurant food",
        broll_folder=broll_dir,
    )
    assert hit_food is not None
    assert hit_food.clip_id == "c2"

    # 4. Unusable detector catches empty stage & visiting card even on legacy cached metadata
    legacy_empty = VaultClipEntry(
        clip_id="leg1",
        fingerprint="fpl1",
        filename="stage.mp4",
        file_path=str(f_empty_stage),
        folder_category="broll",
        visual_summary="Mostly empty stage with toddler running in the corner of the frame",
    )
    is_bad, why = detect_unusable_broll_from_metadata(legacy_empty)
    assert is_bad and why
    assert infer_clip_domain_category({"kitkat", "birthday", "cake"}) == "family_birthday"
    assert infer_clip_domain_category({"noodles", "kitchen", "food"}) == "food_dining"

    # 5. B-Roll Library Manager exposes counts.unusable + domain_category + is_unusable_broll for UI deletion
    lib = list_broll_library_items(broll_folder=broll_dir)
    assert lib["counts"]["vault_brolls"] == 5
    assert lib["counts"]["unusable"] == 2
    by_name = {it["filename"]: it for it in lib["items"]}
    assert by_name[f_card.name]["is_unusable_broll"] is True
    assert by_name[f_empty_stage.name]["is_unusable_broll"] is True
    assert by_name[f_kitkat.name]["domain_category"] == "family_birthday"
    assert by_name[f_embassy.name]["is_unusable_broll"] is False
    # Ensure JSON serializable
    json.dumps(lib)
