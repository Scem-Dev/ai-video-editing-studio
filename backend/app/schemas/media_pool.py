"""Pydantic v2 schema for immutable `media_pool_v{n}.json` indexing user B-roll & cutaway assets."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class IndexedMediaItem(BaseModel):
    asset_id: str
    role: Literal["user_b_roll", "cutaway_library"]
    filename: str
    file_path: str
    media_type: Literal["video", "image"] = "video"
    orientation: Literal["portrait", "landscape", "square"] = "portrait"
    duration_sec: float = Field(default=3.0, ge=0.0)
    description: str = Field(default="")
    mood: str = Field(default="neutral")
    tags: list[str] = Field(default_factory=list)
    best_start_sec: float = Field(default=0.0, ge=0.0)
    best_end_sec: float = Field(default=3.0, ge=0.0)


class MediaPoolDocument(BaseModel):
    schema_version: str = "1.0"
    project_id: str
    items: list[IndexedMediaItem] = Field(default_factory=list)
