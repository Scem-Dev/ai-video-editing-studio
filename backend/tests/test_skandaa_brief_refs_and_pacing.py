"""Regression tests for Project Brief DB fields, local vehicle+logo references, flow domain fix, & speaker breathing."""

from __future__ import annotations

from pathlib import Path

from PIL import Image

from app.db.database import build_engine, init_db
from app.db.models import Project
from app.schemas.composition import CompositionEvent, EventPosition
from app.services.brand_reference_engine import (
    BRAND_REFERENCES_INDEX,
    BRAND_REFERENCES_SUBDIR,
    research_and_cache_brand_reference,
    scan_and_index_local_brand_references,
)
from app.services.creative_director import (
    enforce_speaker_visibility_breathing,
    infer_contextual_flow_nodes,
)
from app.services.effect_registry import EffectRegistry


def _write_img(path: Path, color: tuple[int, int, int]) -> None:
    Image.new("RGB", (640, 420), color).save(path)


def test_local_vehicle_and_logo_references_scanned_and_bundled_for_custom_brand(tmp_path: Path) -> None:
    """Private/custom brands like 'Skandaa' with local vehicle + logo images must resolve BOTH photo + logo!"""
    work_dir = tmp_path / "Skandaa Shoot"
    ref_dir = work_dir / BRAND_REFERENCES_SUBDIR
    ref_dir.mkdir(parents=True)

    scooter_jpg = ref_dir / "skandaa_scooter_front.jpg"
    logo_png = ref_dir / "skandaa_logo.png"
    _write_img(scooter_jpg, (30, 60, 120))
    _write_img(logo_png, (240, 180, 30))

    summary = scan_and_index_local_brand_references(
        working_folder=work_dir,
        company_name="Skandaa",
        business_vertical="Electric Two-Wheeler Sales & Manufacturing",
        allow_vision=False,
    )
    assert summary["total_images"] == 2
    assert summary["newly_analyzed"] == 2
    assert (ref_dir / BRAND_REFERENCES_INDEX).is_file()

    # Second scan skips already-indexed files (₹0!)
    summary2 = scan_and_index_local_brand_references(
        working_folder=work_dir,
        company_name="Skandaa",
        business_vertical="Electric Two-Wheeler Sales & Manufacturing",
        allow_vision=False,
    )
    assert summary2["newly_analyzed"] == 0

    hit = research_and_cache_brand_reference(
        "electric two-wheeler showroom and manufacturing line",
        company_name="Skandaa",
        working_folder=work_dir,
        allow_web_research=False,
    )
    assert hit is not None
    assert hit.image_path == scooter_jpg
    assert hit.logo_image_path == logo_png


def test_infer_contextual_flow_nodes_never_hallucinates_car_system_on_hey_friends() -> None:
    """Reproduces Video 1 #04 & Video 3 #03 where 'Hey friends...' falsely triggered CAR SYSTEM flow!"""
    hl, nodes = infer_contextual_flow_nodes("Hey friends, this is my first video edited completely by AI.")
    assert hl == "AI EDITING WORKFLOW"
    assert "CAR SYSTEM" not in nodes
    assert "VOICE MIC" not in nodes

    hl_ev, nodes_ev = infer_contextual_flow_nodes("We are into electric two-wheeler sales and manufacturing.")
    assert hl_ev == "EV PRODUCTION FLOW"
    assert "CAR SYSTEM" not in nodes_ev

    # Automotive voice AC demo still works cleanly when car/AC context is genuinely present!
    hl_ac, nodes_ac = infer_contextual_flow_nodes("Hey VinFast, turn on AC in this electric car.")
    assert hl_ac == "SMART VOICE AC FLOW"
    assert nodes_ac == ["VOICE MIC", "AI ENGINE", "CLIMATE SYS", "AC TURNED ON"]


def test_enforce_speaker_visibility_breathing_keeps_speaker_on_frame_one_and_breaks_card_walls() -> None:
    reg = EffectRegistry()
    events = [
        # Opening full-screen slate at 0.15s -> must convert to top pill so speaker is visible on frame 1!
        CompositionEvent(
            event_id="ev_open",
            effect_id="ae_kinetic_title_slate",
            track="motion_graphics",
            start_sec=0.15,
            end_sec=3.0,
            position=EventPosition(anchor="full_frame", x_norm=0.5, y_norm=0.5),
            parameters={"kicker": "INTRO", "headline": "EDITED BY AI"},
        ),
        # Properly spaced B-roll at 10-13s -> stays intact
        CompositionEvent(
            event_id="ev_broll",
            effect_id="b_roll_overlay",
            track="b_roll",
            start_sec=10.0,
            end_sec=13.0,
            position=EventPosition(anchor="full_frame", x_norm=0.5, y_norm=0.5),
            parameters={"search_keywords": "electric scooter"},
        ),
        # Back-to-back full-screen AE card immediately after B-roll (13.3s, gap=0.3s < 1.8s) -> converts to top pill!
        CompositionEvent(
            event_id="ev_back2back",
            effect_id="ae_editorial_quote_card",
            track="motion_graphics",
            start_sec=13.3,
            end_sec=16.0,
            position=EventPosition(anchor="full_frame", x_norm=0.5, y_norm=0.5),
            parameters={"kicker": "OUR BRAND", "headline": "SKANDAA EV"},
        ),
        # Well-spaced full-screen AE card at 20-23s (gap=7s >= 1.8s) -> stays full-screen!
        CompositionEvent(
            event_id="ev_spaced",
            effect_id="ae_step_timeline_card",
            track="motion_graphics",
            start_sec=20.0,
            end_sec=23.0,
            position=EventPosition(anchor="full_frame", x_norm=0.5, y_norm=0.5),
            parameters={"headline": "3 ROADBLOCKS", "items": ["NO TIME", "NO BUDGET", "BURNOUT"]},
        ),
    ]
    paced = enforce_speaker_visibility_breathing(events, reg)
    by_id = {e.event_id: e for e in paced}
    assert by_id["ev_open"].position.anchor == "top_band"
    assert by_id["ev_broll"].effect_id == "b_roll_overlay"
    assert by_id["ev_back2back"].position.anchor == "top_band"
    assert by_id["ev_spaced"].effect_id == "ae_step_timeline_card"


def test_project_brief_columns_persist_in_sqlite(tmp_path: Path) -> None:
    from sqlalchemy.orm import sessionmaker

    db_file = tmp_path / "brief_test.db"
    eng = build_engine(f"sqlite:///{db_file.as_posix()}")
    init_db(eng)
    Sess = sessionmaker(bind=eng)
    with Sess() as db:
        p = Project(
            name="Skandaa Reel",
            company_name="Skandaa",
            speaker_name="Arun",
            business_vertical="Electric Two-Wheeler Sales & Manufacturing",
            social_handle="@skandaa_ev",
            key_terms="Skandaa, EV Scooter, Coimbatore",
        )
        db.add(p)
        db.commit()
        pid = p.id
    with Sess() as db:
        loaded = db.get(Project, pid)
        assert loaded is not None
        assert loaded.company_name == "Skandaa"
        assert loaded.speaker_name == "Arun"
        assert loaded.social_handle == "@skandaa_ev"
        assert "Skandaa" in (loaded.key_terms or "")
    eng.dispose()
