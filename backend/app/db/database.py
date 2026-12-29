"""SQLAlchemy 2.0 SQLite engine and session lifecycle."""

from __future__ import annotations

from collections.abc import Generator

from sqlalchemy import create_engine, event
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker

from app.config import get_settings


class Base(DeclarativeBase):
    pass


def build_engine(database_url: str | None = None):
    url = database_url or get_settings().resolved_database_url
    connect_args = {"check_same_thread": False} if url.startswith("sqlite") else {}
    engine = create_engine(url, connect_args=connect_args, future=True)

    if url.startswith("sqlite"):

        @event.listens_for(engine, "connect")
        def _set_sqlite_pragma(dbapi_connection, _connection_record):
            cursor = dbapi_connection.cursor()
            cursor.execute("PRAGMA foreign_keys=ON")
            cursor.execute("PRAGMA journal_mode=WAL")
            cursor.close()

    return engine


engine = build_engine()
SessionLocal = sessionmaker(bind=engine, autoflush=False, autocommit=False, expire_on_commit=False)


def init_db(target_engine=None) -> None:
    from sqlalchemy import text

    from app.db import models  # noqa: F401

    eng = target_engine or engine
    Base.metadata.create_all(bind=eng)
    # Safe additive migration for existing SQLite databases
    with eng.begin() as conn:
        cols = {row[1] for row in conn.execute(text("PRAGMA table_info(projects)")).fetchall()}
        if "style_profile" not in cols:
            conn.execute(text("ALTER TABLE projects ADD COLUMN style_profile VARCHAR(32) NOT NULL DEFAULT 'auto'"))
        if "active_master_cut_version" not in cols:
            conn.execute(text("ALTER TABLE projects ADD COLUMN active_master_cut_version INTEGER"))
        if "active_short_id" not in cols:
            conn.execute(text("ALTER TABLE projects ADD COLUMN active_short_id VARCHAR(64)"))
        if "selected_short_ids_json" not in cols:
            conn.execute(text("ALTER TABLE projects ADD COLUMN selected_short_ids_json TEXT"))
        if "subtitles_enabled" not in cols:
            conn.execute(text("ALTER TABLE projects ADD COLUMN subtitles_enabled BOOLEAN NOT NULL DEFAULT 1"))
        if "subtitle_mode" not in cols:
            conn.execute(
                text("ALTER TABLE projects ADD COLUMN subtitle_mode VARCHAR(32) NOT NULL DEFAULT 'english_clause'")
            )
        if "editing_intensity" not in cols:
            conn.execute(
                text("ALTER TABLE projects ADD COLUMN editing_intensity VARCHAR(32) NOT NULL DEFAULT 'medium'")
            )
        if "visual_style_mode" not in cols:
            conn.execute(
                text("ALTER TABLE projects ADD COLUMN visual_style_mode VARCHAR(32) NOT NULL DEFAULT 'ai_all_combined'")
            )
        if "color_palette_id" not in cols:
            conn.execute(text("ALTER TABLE projects ADD COLUMN color_palette_id VARCHAR(48) NOT NULL DEFAULT 'auto'"))
        if "workspace_dir" not in cols:
            conn.execute(text("ALTER TABLE projects ADD COLUMN workspace_dir TEXT"))
        if "workspace_volume_serial" not in cols:
            conn.execute(text("ALTER TABLE projects ADD COLUMN workspace_volume_serial VARCHAR(64)"))
        if "workspace_volume_label" not in cols:
            conn.execute(text("ALTER TABLE projects ADD COLUMN workspace_volume_label VARCHAR(160)"))
        if "broll_folder_path" not in cols:
            conn.execute(text("ALTER TABLE projects ADD COLUMN broll_folder_path TEXT"))
        if "comedy_memes_folder_path" not in cols:
            conn.execute(text("ALTER TABLE projects ADD COLUMN comedy_memes_folder_path TEXT"))
        if "faces_folder_path" not in cols:
            conn.execute(text("ALTER TABLE projects ADD COLUMN faces_folder_path TEXT"))
        if "brand_profile_id" not in cols:
            conn.execute(text("ALTER TABLE projects ADD COLUMN brand_profile_id VARCHAR(64)"))
        if "audio_enhance_preset" not in cols:
            conn.execute(
                text(
                    "ALTER TABLE projects ADD COLUMN audio_enhance_preset VARCHAR(32) NOT NULL DEFAULT 'stage_mic_hall'"
                )
            )
        if "allow_paid_ai_broll" not in cols:
            conn.execute(text("ALTER TABLE projects ADD COLUMN allow_paid_ai_broll BOOLEAN NOT NULL DEFAULT 0"))
        if "pause_trim_sec" not in cols:
            conn.execute(text("ALTER TABLE projects ADD COLUMN pause_trim_sec FLOAT NOT NULL DEFAULT 0.55"))
        if "company_name" not in cols:
            conn.execute(text("ALTER TABLE projects ADD COLUMN company_name VARCHAR(160)"))
        if "speaker_name" not in cols:
            conn.execute(text("ALTER TABLE projects ADD COLUMN speaker_name VARCHAR(160)"))
        if "business_vertical" not in cols:
            conn.execute(text("ALTER TABLE projects ADD COLUMN business_vertical VARCHAR(200)"))
        if "social_handle" not in cols:
            conn.execute(text("ALTER TABLE projects ADD COLUMN social_handle VARCHAR(120)"))
        if "key_terms" not in cols:
            conn.execute(text("ALTER TABLE projects ADD COLUMN key_terms TEXT"))
        if "studio_options_json" not in cols:
            conn.execute(text("ALTER TABLE projects ADD COLUMN studio_options_json TEXT"))


def get_db() -> Generator[Session, None, None]:
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
