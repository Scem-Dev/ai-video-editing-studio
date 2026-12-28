"""Pydantic v2 schema contracts for all pipeline stages."""

from app.schemas.composition import (
    AudioMixConfig,
    CompositionDocument,
    CompositionEvent,
    EventPosition,
    SFXEvent,
)
from app.schemas.edl import AudioMasteringSettings, EDLClip, MasterCutEDL, Resolution
from app.schemas.effect_manifest import (
    EffectCatalogIndexItem,
    EffectConstraints,
    EffectManifest,
    EffectPreviewMetadata,
    EffectVisualRequirements,
)
from app.schemas.media import (
    ArtifactVersionOut,
    AudioSyncRequest,
    AudioSyncResult,
    JobOut,
    MediaAssetOut,
    ProjectCreate,
    ProjectOut,
    ProjectUpdate,
)
from app.schemas.qa_report import JSONPatchOp, QACritiqueReport, QAIssue, QAPatchProposal, RubricScores
from app.schemas.script import ApprovedScriptDocument, ScriptProposalDocument, ScriptSegment, TakeOption
from app.schemas.shorts import PlannedShortVideo, ShortsPlanDocument
from app.schemas.storyboard import PlannedEffectSpec, StoryboardBeat, StoryboardDocument
from app.schemas.transcript import ClipTranscript, SilenceSpan, TranscriptDocument, WordTimestamp
from app.schemas.visual_analysis import FrameVisualTelemetry, SafeZoneScore, VisualAnalysisDocument

__all__ = [
    "ApprovedScriptDocument",
    "ArtifactVersionOut",
    "AudioMasteringSettings",
    "AudioMixConfig",
    "AudioSyncRequest",
    "AudioSyncResult",
    "ClipTranscript",
    "CompositionDocument",
    "CompositionEvent",
    "EDLClip",
    "EffectCatalogIndexItem",
    "EffectConstraints",
    "EffectManifest",
    "EffectPreviewMetadata",
    "EffectVisualRequirements",
    "EventPosition",
    "FrameVisualTelemetry",
    "JSONPatchOp",
    "JobOut",
    "MasterCutEDL",
    "MediaAssetOut",
    "PlannedEffectSpec",
    "PlannedShortVideo",
    "ProjectCreate",
    "ProjectOut",
    "ProjectUpdate",
    "QACritiqueReport",
    "QAIssue",
    "QAPatchProposal",
    "Resolution",
    "RubricScores",
    "SFXEvent",
    "SafeZoneScore",
    "ScriptProposalDocument",
    "ScriptSegment",
    "ShortsPlanDocument",
    "SilenceSpan",
    "StoryboardBeat",
    "StoryboardDocument",
    "TakeOption",
    "TranscriptDocument",
    "VisualAnalysisDocument",
    "WordTimestamp",
]
