"""SQLAlchemy ORM models for projects, media assets, versioned artifacts, and background jobs."""

from __future__ import annotations

import uuid
from datetime import UTC, datetime

from sqlalchemy import Boolean, DateTime, Float, ForeignKey, Integer, String, Text, UniqueConstraint
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.db.database import Base


def _utcnow() -> datetime:
    return datetime.now(UTC)


def _new_id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:12]}"


class Project(Base):
    __tablename__ = "projects"

    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=lambda: _new_id("proj"))
    name: Mapped[str] = mapped_column(String(200), nullable=False)
    audio_mode: Mapped[str] = mapped_column(String(32), nullable=False, default="embedded")
    style_profile: Mapped[str] = mapped_column(String(32), nullable=False, default="auto")
    subtitles_enabled: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)
    subtitle_mode: Mapped[str] = mapped_column(String(32), nullable=False, default="english_clause")
    editing_intensity: Mapped[str] = mapped_column(String(32), nullable=False, default="medium")
    visual_style_mode: Mapped[str] = mapped_column(String(32), nullable=False, default="ai_all_combined")
    color_palette_id: Mapped[str] = mapped_column(String(48), nullable=False, default="auto")
    workspace_dir: Mapped[str | None] = mapped_column(Text, nullable=True)
    workspace_volume_serial: Mapped[str | None] = mapped_column(String(64), nullable=True)
    workspace_volume_label: Mapped[str | None] = mapped_column(String(160), nullable=True)
    broll_folder_path: Mapped[str | None] = mapped_column(Text, nullable=True)
    comedy_memes_folder_path: Mapped[str | None] = mapped_column(Text, nullable=True)
    faces_folder_path: Mapped[str | None] = mapped_column(Text, nullable=True)
    brand_profile_id: Mapped[str | None] = mapped_column(String(64), nullable=True)
    company_name: Mapped[str | None] = mapped_column(String(160), nullable=True)
    speaker_name: Mapped[str | None] = mapped_column(String(160), nullable=True)
    business_vertical: Mapped[str | None] = mapped_column(String(200), nullable=True)
    social_handle: Mapped[str | None] = mapped_column(String(120), nullable=True)
    key_terms: Mapped[str | None] = mapped_column(Text, nullable=True)
    audio_enhance_preset: Mapped[str] = mapped_column(String(32), nullable=False, default="agency_broadcast")
    allow_paid_ai_broll: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)
    pause_trim_sec: Mapped[float] = mapped_column(Float, nullable=False, default=0.55)
    active_master_cut_version: Mapped[int | None] = mapped_column(Integer, nullable=True)
    active_short_id: Mapped[str | None] = mapped_column(String(64), nullable=True)
    selected_short_ids_json: Mapped[str | None] = mapped_column(Text, nullable=True)
    studio_options_json: Mapped[str | None] = mapped_column(Text, nullable=True)
    current_stage: Mapped[int] = mapped_column(Integer, nullable=False, default=1)
    status: Mapped[str] = mapped_column(String(32), nullable=False, default="created")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow, onupdate=_utcnow)

    assets: Mapped[list[MediaAsset]] = relationship(
        back_populates="project", cascade="all, delete-orphan", order_by="MediaAsset.order_index"
    )
    artifacts: Mapped[list[ArtifactVersion]] = relationship(back_populates="project", cascade="all, delete-orphan")
    jobs: Mapped[list[Job]] = relationship(back_populates="project", cascade="all, delete-orphan")


class MediaAsset(Base):
    __tablename__ = "media_assets"

    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=lambda: _new_id("asset"))
    project_id: Mapped[str] = mapped_column(ForeignKey("projects.id", ondelete="CASCADE"), index=True)
    role: Mapped[str] = mapped_column(String(32), nullable=False)  # raw_video | external_audio
    filename: Mapped[str] = mapped_column(String(255), nullable=False)
    original_path: Mapped[str] = mapped_column(Text, nullable=False)
    proxy_path: Mapped[str | None] = mapped_column(Text, nullable=True)
    synced_path: Mapped[str | None] = mapped_column(Text, nullable=True)
    duration_sec: Mapped[float | None] = mapped_column(Float, nullable=True)
    width: Mapped[int | None] = mapped_column(Integer, nullable=True)
    height: Mapped[int | None] = mapped_column(Integer, nullable=True)
    fps: Mapped[float | None] = mapped_column(Float, nullable=True)
    sample_rate: Mapped[int | None] = mapped_column(Integer, nullable=True)
    channels: Mapped[int | None] = mapped_column(Integer, nullable=True)
    has_audio: Mapped[bool] = mapped_column(Boolean, default=False)
    sync_offset_ms: Mapped[float | None] = mapped_column(Float, nullable=True)
    sync_confidence: Mapped[float | None] = mapped_column(Float, nullable=True)
    order_index: Mapped[int] = mapped_column(Integer, default=0)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)

    project: Mapped[Project] = relationship(back_populates="assets")


class ArtifactVersion(Base):
    __tablename__ = "artifact_versions"
    __table_args__ = (UniqueConstraint("project_id", "artifact_type", "version", name="uq_project_artifact_version"),)

    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=lambda: _new_id("art"))
    project_id: Mapped[str] = mapped_column(ForeignKey("projects.id", ondelete="CASCADE"), index=True)
    artifact_type: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    version: Mapped[int] = mapped_column(Integer, nullable=False)
    file_path: Mapped[str] = mapped_column(Text, nullable=False)
    parent_version: Mapped[int | None] = mapped_column(Integer, nullable=True)
    metadata_json: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)

    project: Mapped[Project] = relationship(back_populates="artifacts")


class Job(Base):
    __tablename__ = "jobs"

    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=lambda: _new_id("job"))
    project_id: Mapped[str] = mapped_column(ForeignKey("projects.id", ondelete="CASCADE"), index=True)
    job_type: Mapped[str] = mapped_column(String(64), nullable=False)
    status: Mapped[str] = mapped_column(String(32), nullable=False, default="queued")
    progress: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    message: Mapped[str] = mapped_column(Text, nullable=False, default="Queued")
    result_json: Mapped[str | None] = mapped_column(Text, nullable=True)
    error: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow, onupdate=_utcnow)

    project: Mapped[Project] = relationship(back_populates="jobs")
