"""Tests for Adaptive GPU Creative Engine, VRAM Stage Scheduler, Hybrid Local LLM, Aesthetic DNA, & Trend Skill Forge."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient
from PIL import Image

from app.ai.mock_provider import MockAIProvider
from app.ai.ollama_provider import OllamaAIProvider, _strip_reasoning_tags
from app.core.hardware_profile import compute_hardware_profile, select_best_local_models
from app.core.render_primitives import EffectRenderContext
from app.core.vram_scheduler import VramStageScheduler
from app.main import create_app
from app.schemas.composition import CompositionDocument, CompositionEvent, EventPosition
from app.schemas.edl import Resolution
from app.services.effect_registry import EffectRegistry
from app.services.hybrid_creative_copilot import (
    load_aesthetic_dna_history,
    record_aesthetic_dna_usage,
    refine_composition_with_local_gpu_llm,
    select_fresh_aesthetic_dna,
)
from app.services.trend_skill_forge import (
    auto_forge_instagram_trend_skills,
    get_trend_forge_overview,
    verify_forged_plugin,
)


def test_hardware_profile_4tier_scaling_and_vram_model_selection() -> None:
    # Tier 0: CPU-only laptop
    cpu = compute_hardware_profile(
        cpu_count=4,
        total_ram_gb=8.0,
        nvidia_gpu=(None, None),
        nvenc_ok=False,
        cuda_ok=False,
        ollama_status=(False, False, []),
        onnx_caps=(("CPUExecutionProvider",), False, "grabcut"),
    )
    assert cpu.gpu_tier == "cpu_only"
    assert cpu.vram_mode == "cpu"
    assert cpu.creative_engine_mode == "cloud_only"
    assert cpu.supports_3d_shaders is False

    # Tier 1: 8 GB GPU laptop (like RTX 3070 Ti with qwen3.5:9b + gemma4:12b + gemma4:e4b)
    gpu8 = compute_hardware_profile(
        cpu_count=20,
        total_ram_gb=16.0,
        nvidia_gpu=("NVIDIA GeForce RTX 3070 Ti Laptop GPU", 8.0),
        nvenc_ok=True,
        cuda_ok=True,
        ollama_status=(True, True, ["gemma4:12b", "gemma4:e4b", "qwen3.5:9b"]),
        onnx_caps=(("CUDAExecutionProvider", "CPUExecutionProvider"), True, "onnx_cuda"),
    )
    assert gpu8.gpu_tier == "gpu_8gb"
    assert gpu8.vram_mode == "staged"
    assert gpu8.active_local_llm == "qwen3.5:9b"  # Fits cleanly inside 8 GB VRAM without RAM spill!
    assert gpu8.active_local_vision_llm == "gemma4:e4b"
    assert gpu8.matting_backend == "onnx_cuda"
    assert gpu8.supports_3d_shaders is True
    assert gpu8.supports_local_generative is False
    assert gpu8.creative_engine_mode == "hybrid_local_gpu"

    # Tier 2: 16 GB GPU desktop (prefers 12B-14B model & resident VRAM!)
    gpu16 = compute_hardware_profile(
        cpu_count=16,
        total_ram_gb=32.0,
        nvidia_gpu=("NVIDIA GeForce RTX 4080", 16.0),
        nvenc_ok=True,
        cuda_ok=True,
        ollama_status=(True, True, ["gemma4:12b", "qwen3:14b", "qwen3.5:9b"]),
        onnx_caps=(("CUDAExecutionProvider", "CPUExecutionProvider"), True, "onnx_cuda"),
    )
    assert gpu16.gpu_tier == "gpu_16gb"
    assert gpu16.vram_mode == "resident"
    assert gpu16.active_local_llm == "qwen3:14b"
    assert gpu16.supports_local_generative is True
    assert gpu16.local_llm_context_len == 16384

    # Tier 3: 24 GB+ Workstation (unlocks 32B models & workstation_max!)
    gpu24 = compute_hardware_profile(
        cpu_count=24,
        total_ram_gb=64.0,
        nvidia_gpu=("NVIDIA GeForce RTX 4090", 24.0),
        nvenc_ok=True,
        cuda_ok=True,
        ollama_status=(True, True, ["qwen3:32b", "qwen2.5vl:7b", "qwen3.5:9b"]),
        onnx_caps=(("CUDAExecutionProvider", "CPUExecutionProvider"), True, "onnx_cuda"),
    )
    assert gpu24.gpu_tier == "gpu_24gb_plus"
    assert gpu24.vram_mode == "resident"
    assert gpu24.active_local_llm == "qwen3:32b"
    assert gpu24.active_local_vision_llm == "qwen2.5vl:7b"
    assert gpu24.creative_engine_mode == "workstation_max"
    assert gpu24.local_llm_context_len == 32768

    rec, act, vis = select_best_local_models(8.0, ["gemma4:12b", "qwen3.5:9b", "gemma4:e4b"])
    assert rec == "qwen3.5:9b"
    assert act == "qwen3.5:9b"
    assert vis == "gemma4:e4b"


def test_vram_stage_scheduler_evicts_in_staged_mode_and_keeps_warm_in_resident_mode() -> None:
    sched = VramStageScheduler()
    released: list[str] = []
    evicted_models: list[str] = []

    sched.register_release_hook("whisper", lambda: released.append("whisper"))
    sched._evict_ollama_vram = lambda model_name=None: evicted_models.append(model_name or str(sched._state.active_ollama_model))  # type: ignore[method-assign]

    # Staged mode (8 GB GPU): switching stages evicts previous GPU occupant
    sched.acquire_stage("whisper", vram_mode="staged")
    sched.acquire_stage("local_llm", vram_mode="staged")
    assert released == ["whisper"]

    sched.mark_ollama_model_loaded("qwen3.5:9b")
    sched.acquire_stage("render", vram_mode="staged")
    assert evicted_models == ["qwen3.5:9b"]
    assert sched.snapshot()["evictions_count"] == 2

    # Resident mode (16-24 GB+ GPU): zero evictions between stages
    evicted_models.clear()
    sched.acquire_stage("local_llm", vram_mode="resident")
    sched.mark_ollama_model_loaded("qwen3:32b")
    sched.acquire_stage("render", vram_mode="resident")
    assert evicted_models == []
    assert sched.ollama_keep_alive_for_host(vram_mode="resident") == "15m"
    assert sched.ollama_keep_alive_for_host(vram_mode="staged") == "90s"


def test_aesthetic_dna_anti_repetition_rotates_dramatically_across_videos(tmp_path: Path) -> None:
    chosen_ids: list[str] = []
    for i in range(5):
        dna, banned = select_fresh_aesthetic_dna(
            project_id=f"proj_{i}",
            genre="business_tech_explainer",
            video_title=f"Reel #{i}",
            storage_root=tmp_path,
        )
        if chosen_ids:
            # Never repeat the immediately preceding video's Aesthetic DNA!
            assert dna.dna_id != chosen_ids[-1]
            assert chosen_ids[-1] in banned
        chosen_ids.append(dna.dna_id)
        record_aesthetic_dna_usage(dna, project_id=f"proj_{i}", video_title=f"Reel #{i}", storage_root=tmp_path)

    # First 5 videos should all get distinct aesthetic worlds
    assert len(set(chosen_ids)) == 5
    hist = load_aesthetic_dna_history(storage_root=tmp_path, limit=10)
    assert len(hist) == 5


def test_nextgen_gpu_effects_discover_and_render_nonempty_frames() -> None:
    reg = EffectRegistry()
    for eid in ("liquid_glass_morph", "kinetic_depth_prism", "reel_kinetic_collage"):
        entry = reg.get(eid)
        assert entry is not None, f"Missing new GPU trend effect: {eid}"
        assert entry.remotion_component_path is not None and entry.remotion_component_path.is_file()
        assert entry.python_renderer_path is not None and entry.python_renderer_path.is_file()

        ok, checks = verify_forged_plugin(entry.directory, eid, reg)
        assert ok, f"Verification failed for {eid}: {checks}"


def test_trend_skill_forge_generates_verifies_and_rolls_back_bad_plugins(tmp_path: Path) -> None:
    # Copy minimal isolated effects_registry dir so test never pollutes repo's effects_registry/
    iso_reg_dir = tmp_path / "effects_registry"
    iso_reg_dir.mkdir()
    reg = EffectRegistry(registry_dir=iso_reg_dir)

    res = auto_forge_instagram_trend_skills(
        niche="tech",
        count=2,
        sync_remotion=False,
        registry=reg,
        storage_root=tmp_path,
        use_local_llm=False,
        provider=MockAIProvider(),
    )
    assert len(res["forged"]) == 2
    assert len(res["rejected"]) == 0
    for item in res["forged"]:
        eid = item["effect_id"]
        assert eid.startswith("trend_")
        assert reg.get(eid) is not None
        assert (iso_reg_dir / eid / "manifest.json").is_file()
        assert (iso_reg_dir / eid / "Component.tsx").is_file()
        assert (iso_reg_dir / eid / "renderer.py").is_file()
        assert "schema_ok" in item["verification_checks"]

    overview = get_trend_forge_overview(registry=reg, storage_root=tmp_path)
    assert len(overview["trend_skills"]) == 2

    # Verify rollback guard catches a broken plugin cleanly
    bad_dir = iso_reg_dir / "trend_broken_test"
    bad_dir.mkdir()
    (bad_dir / "manifest.json").write_text("{not valid json", encoding="utf-8")
    (bad_dir / "Component.tsx").write_text("", encoding="utf-8")
    (bad_dir / "renderer.py").write_text("", encoding="utf-8")
    ok, errs = verify_forged_plugin(bad_dir, "trend_broken_test", reg)
    assert ok is False
    assert errs
    shutil.rmtree(bad_dir, ignore_errors=True)


def test_ollama_provider_strip_think_and_hybrid_polish_schema_guard(monkeypatch) -> None:
    assert _strip_reasoning_tags("<think>reasoning here</think>\n{\"ok\": true}") == '{"ok": true}'

    reg = EffectRegistry()
    dna, _ = select_fresh_aesthetic_dna(project_id="proj_polish", genre="business_tech_explainer")
    comp = CompositionDocument(
        project_id="proj_polish",
        master_cut_version=1,
        composition_version=1,
        fps=30,
        resolution=Resolution(width=1080, height=1920),
        events=[
            CompositionEvent(
                event_id="ev_1",
                effect_id="liquid_glass_morph",
                track="motion_graphics",
                start_sec=0.5,
                end_sec=3.0,
                position=EventPosition(anchor="top_band", x_norm=0.5, y_norm=0.22, scale=1.0, rotation_deg=0.0),
                parameters={
                    "headline": "A very long verbose headline that should be tightened",
                    "badge_text": "NOTE",
                    "accent_color": "#ffffff",
                },
            )
        ],
    )

    class _FakeOllama(OllamaAIProvider):
        def __init__(self) -> None:
            self.default_model = "qwen3.5:9b"
            self.vision_model = "gemma4:e4b"

        def _complete_json(self, **_kwargs) -> str:
            return json.dumps(
                {
                    "style_note": "Tightened headline for Reels pace and matched Liquid Glass cyan accent.",
                    "patches": [
                        {
                            "event_id": "ev_1",
                            "headline": "CRISP HOOK NOW",
                            "accent_color": "#38bdf8",
                        }
                    ],
                }
            )

    from app.ai import ollama_provider
    from app.config import get_settings

    settings = get_settings()
    monkeypatch.setattr(settings, "ai_provider", "gemini")
    monkeypatch.setattr(ollama_provider, "get_local_llm_provider", lambda **_kw: _FakeOllama())

    polished, meta = refine_composition_with_local_gpu_llm(
        comp,
        dna=dna,
        registry=reg,
        total_duration_sec=10.0,
        video_title="Demo",
    )
    assert meta["ran"] is True
    assert meta["patches_applied"] == 1
    assert polished.events[0].parameters["headline"] == "CRISP HOOK NOW"
    assert polished.events[0].parameters["accent_color"] == "#38bdf8"


def test_health_auto_setup_and_trends_catalog_endpoints() -> None:
    client = TestClient(create_app())

    r_health = client.get("/api/health")
    assert r_health.status_code == 200
    hw = r_health.json()["hardware"]
    assert hw["gpu_tier"] in ("cpu_only", "gpu_8gb", "gpu_16gb", "gpu_24gb_plus")
    assert hw["vram_mode"] in ("cpu", "staged", "resident")
    assert "vram_scheduler" in r_health.json()

    r_setup = client.post("/api/health/auto-setup", json={"start_ollama": False})
    assert r_setup.status_code == 200
    body = r_setup.json()
    assert "hardware" in body and "actions_taken" in body

    r_cat = client.get("/api/skills/trends/catalog")
    assert r_cat.status_code == 200
    cat = r_cat.json()
    assert cat["total_effects"] >= 160
    assert len(cat["curated_trend_seeds"]) >= 5

    r_llm = client.get("/api/health/local-llm/status")
    assert r_llm.status_code == 200
    llm_body = r_llm.json()
    assert "state" in llm_body and "plan" in llm_body


def test_compact_tier1_tier2_deck_curation_and_local_schema_self_repair(monkeypatch) -> None:
    from types import SimpleNamespace
    from app.ai import ollama_provider
    from app.config import get_settings
    from app.services.hybrid_creative_copilot import (
        curate_creative_tier2_deck_with_local_llm,
        format_compact_tier1_catalog,
        repair_composition_validation_errors_locally,
    )

    reg = EffectRegistry()
    # 1. Compact Tier-1 preserves every registered effect while shrinking chars by >65%
    verbose_len = len(json.dumps([i.model_dump(mode="json") for i in reg.get_tier1_index()], indent=2))
    compact_lines = format_compact_tier1_catalog(reg)
    compact_len = len(json.dumps(compact_lines, separators=(",", ":")))
    assert len(compact_lines) == len(reg.list_effects())
    assert compact_len < verbose_len * 0.35

    # 2. Local Pass 1 (Deck Curator) scopes 174 effects -> <=26 while preserving Storyboard + adding wildcards
    dna, _ = select_fresh_aesthetic_dna(project_id="proj_deck", genre="business_tech_explainer")
    fake_sb = SimpleNamespace(
        beats=[
            SimpleNamespace(
                planned_effects=[
                    SimpleNamespace(effect_id="kpi_stat_card"),
                    SimpleNamespace(effect_id="timeline_roadmap"),
                ]
            )
        ]
    )

    class _FakeCuratorOllama(OllamaAIProvider):
        def __init__(self) -> None:
            self.default_model = "qwen3.5:9b"
            self.vision_model = "gemma4:e4b"

        def _complete_json(self, **kwargs) -> str:
            title = str((kwargs.get("json_schema") or {}).get("title") or "")
            if "DeckCurator" in title:
                return json.dumps({"wildcard_effect_ids": ["3d_card_tilt", "crt_glitch_scan"], "rationale": "fresh"})
            # Pass 3: Schema self-repair
            return json.dumps(
                {
                    "repaired_events": [
                        {"event_id": "ev_bad", "start_sec": 1.0, "end_sec": 3.0, "parameters": {"headline": "FIXED"}}
                    ]
                }
            )

    settings = get_settings()
    monkeypatch.setattr(settings, "ai_provider", "gemini")
    monkeypatch.setattr(ollama_provider, "get_local_llm_provider", lambda **_kw: _FakeCuratorOllama())

    all_ids = [m.id for m in reg.list_effects()]
    deck, meta = curate_creative_tier2_deck_with_local_llm(
        registry=reg,
        storyboard=fake_sb,
        dna=dna,
        candidate_pool_ids=all_ids,
        diverse_non_matting_deck=all_ids[:15],
        learned_and_trend_ids=[],
        matting_clean=False,
        behind_subject_ids=[],
        max_tier2_effects=24,
    )
    assert len(deck) <= 24
    assert "kpi_stat_card" in deck and "timeline_roadmap" in deck
    assert meta["ran"] is True
    assert "3d_card_tilt" in deck and "crt_glitch_scan" in deck

    # 3. Local Pass 3 ($0 Schema Self-Repair) fixes a too-short invalid event locally!
    bad_comp = CompositionDocument(
        project_id="proj_fix",
        master_cut_version=1,
        composition_version=1,
        fps=30,
        resolution=Resolution(width=1080, height=1920),
        events=[
            CompositionEvent(
                event_id="ev_bad",
                effect_id="liquid_glass_morph",
                track="motion_graphics",
                start_sec=1.0,
                end_sec=1.2,  # violates min_duration_sec=0.8
                position=EventPosition(anchor="top_band", x_norm=0.5, y_norm=0.22, scale=1.0, rotation_deg=0.0),
                parameters={"headline": "SHORT"},
            )
        ],
    )
    errs = reg.validate_composition(bad_comp, total_duration_sec=10.0)
    assert errs
    repaired, rep_meta = repair_composition_validation_errors_locally(
        bad_comp,
        reg_errors=errs,
        registry=reg,
        total_duration_sec=10.0,
    )
    assert repaired is not None
    assert rep_meta["fixed"] is True
    assert reg.validate_composition(repaired, total_duration_sec=10.0) == []


def test_local_llm_install_plan_adapts_to_vram_ram_and_free_disk() -> None:
    from app.core.local_llm_installer import compute_local_llm_install_plan

    # 24 GB GPU without local model yet + plenty of disk -> chooses qwen3:32b
    p24 = compute_hardware_profile(
        cpu_count=24,
        total_ram_gb=64.0,
        nvidia_gpu=("NVIDIA GeForce RTX 4090", 24.0),
        nvenc_ok=True,
        cuda_ok=True,
        ollama_status=(False, False, []),
    )
    plan24 = compute_local_llm_install_plan(p24, free_disk_gb=80.0, models_drive="C:")
    assert plan24.eligible is True
    assert plan24.needs_ollama_install is True
    assert plan24.needs_model_pull is True
    assert plan24.target_model == "qwen3:32b"

    # 24 GB GPU with only 26 GB free disk -> safely steps down to qwen3:14b instead of filling disk!
    plan24_tight = compute_local_llm_install_plan(p24, free_disk_gb=26.0, models_drive="C:")
    assert plan24_tight.eligible is True
    assert plan24_tight.target_model == "qwen3:14b"

    # 8 GB GPU that ALREADY has qwen3.5:9b installed -> 0 bytes download!
    p8_ready = compute_hardware_profile(
        cpu_count=20,
        total_ram_gb=16.0,
        nvidia_gpu=("NVIDIA GeForce RTX 3070 Ti Laptop GPU", 8.0),
        nvenc_ok=True,
        cuda_ok=True,
        ollama_status=(True, True, ["qwen3.5:9b"]),
    )
    plan8_ready = compute_local_llm_install_plan(p8_ready, free_disk_gb=40.0, models_drive="C:")
    assert plan8_ready.eligible is True
    assert plan8_ready.already_ready is True
    assert plan8_ready.needs_model_pull is False
    assert plan8_ready.estimated_download_gb == 0.0

    # Insufficient disk space -> gracefully declines install
    p8_empty = compute_hardware_profile(
        cpu_count=16,
        total_ram_gb=16.0,
        nvidia_gpu=("NVIDIA GeForce RTX 3070 Ti", 8.0),
        nvenc_ok=True,
        cuda_ok=True,
        ollama_status=(True, True, []),
    )
    plan_low_disk = compute_local_llm_install_plan(p8_empty, free_disk_gb=4.0, models_drive="C:")
    assert plan_low_disk.eligible is False
    assert "Insufficient free disk space" in plan_low_disk.reason

    # Low-RAM CPU-only host -> gracefully skips
    p_tiny = compute_hardware_profile(
        cpu_count=4,
        total_ram_gb=6.0,
        nvidia_gpu=(None, None),
        nvenc_ok=False,
        cuda_ok=False,
        ollama_status=(False, False, []),
    )
    plan_tiny = compute_local_llm_install_plan(p_tiny, free_disk_gb=100.0, models_drive="C:")
    assert plan_tiny.eligible is False
