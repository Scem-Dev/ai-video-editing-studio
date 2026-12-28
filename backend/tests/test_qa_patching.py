"""Phase 6 tests: QA Critic multimodal evaluation, RFC 6902 patching, rollback safety & bounded iteration guard."""

from __future__ import annotations

from pathlib import Path

from app.ai.mock_provider import MockAIProvider
from app.schemas.composition import AudioMixConfig, CompositionDocument, CompositionEvent, EventPosition
from app.schemas.qa_report import JSONPatchOp, QAPatchProposal
from app.services.effect_registry import EffectRegistry
from app.services.qa_critic import apply_qa_patches, evaluate_rendered_video


def _sample_composition() -> CompositionDocument:
    return CompositionDocument(
        project_id="proj_qa",
        composition_version=1,
        master_cut_version=1,
        audio_mix=AudioMixConfig(music_track_id="minimal_pulse_bed", music_base_db=-19.0),
        events=[
            CompositionEvent(
                event_id="evt_1",
                effect_id="glass_widgets",
                track="motion_graphics",
                start_sec=0.5,
                end_sec=2.5,
                position=EventPosition(anchor="right_third", x_norm=0.62, y_norm=0.42),
                parameters={"label": "SPEED", "value": "10x"},
            )
        ],
    )


def test_rfc6902_patch_applier_selectively_applies_and_rejects_invalid_patches():
    registry = EffectRegistry()
    comp = _sample_composition()

    patches = [
        QAPatchProposal(
            patch_id="p_good",
            issue_id="i1",
            reason="Move widget cleanly into right negative space",
            operations=[JSONPatchOp(op="replace", path="/events/0/position/x_norm", value=0.86)],
        ),
        QAPatchProposal(
            patch_id="p_bad_effect",
            issue_id="i2",
            reason="Attempts to swap to non-existent effect (must be safely rejected)",
            operations=[JSONPatchOp(op="replace", path="/events/0/effect_id", value="does_not_exist_fx")],
        ),
        QAPatchProposal(
            patch_id="p_audio",
            issue_id="i3",
            reason="Lower music bed by 5 dB",
            operations=[JSONPatchOp(op="replace", path="/audio_mix/music_base_db", value=-24.0)],
        ),
    ]

    # Selective mode: apply p_good + p_bad_effect (skip p_audio)
    patched, applied, rejected = apply_qa_patches(
        comp,
        patches,
        registry=registry,
        selected_patch_ids=["p_good", "p_bad_effect"],
        total_duration_sec=5.0,
    )

    assert applied == ["p_good"]
    assert len(rejected) == 1 and "p_bad_effect" in rejected[0]
    assert patched.composition_version == 2
    assert patched.parent_version == 1
    assert patched.events[0].position.x_norm == 0.86
    assert patched.events[0].effect_id == "glass_widgets"  # bad patch rolled back cleanly
    assert patched.audio_mix.music_base_db == -19.0  # unselected patch untouched
    # Original v1 composition remains strictly immutable
    assert comp.events[0].position.x_norm == 0.62


def test_mock_qa_critic_refines_on_v1_and_approves_on_v2(tmp_path: Path):
    dummy_mp4 = tmp_path / "final_v1.mp4"
    dummy_mp4.write_bytes(b"mock")
    registry = EffectRegistry()
    comp_v1 = _sample_composition()

    rep1 = evaluate_rendered_video(
        rendered_video_path=dummy_mp4,
        composition=comp_v1,
        iteration=1,
        provider=MockAIProvider(),
    )
    assert rep1.approved_as_is is False
    assert len(rep1.patches) >= 1

    comp_v2, applied, rejected = apply_qa_patches(comp_v1, rep1.patches, registry=registry, total_duration_sec=5.0)
    assert len(applied) == len(rep1.patches)
    assert rejected == []

    rep2 = evaluate_rendered_video(
        rendered_video_path=dummy_mp4,
        composition=comp_v2,
        iteration=2,
        provider=MockAIProvider(),
    )
    assert rep2.approved_as_is is True
    assert rep2.scores.overall >= 9.0
    assert rep2.patches == []
