"""Pydantic schemas for API request/response payloads.

Two types of schemas per entity:
    - ``*Read``  : returned to the client (mirrors ORM)
    - ``*Create``: input from the client / pipeline (subset of fields)
"""

from __future__ import annotations

from datetime import datetime
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from segrag.db.models import ImageStatus, QueryType


# ---------------------------------------------------------------------------
# Image
# ---------------------------------------------------------------------------
class ImageCreate(BaseModel):
    image_id: str
    file_name: str
    image_path: str
    thumbnail_path: str | None = None
    width: int = 0
    height: int = 0
    file_hash: str
    source: str | None = None
    user_tags: list[str] = Field(default_factory=list)


class ImageRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    image_id: str
    file_name: str
    image_path: str
    thumbnail_path: str | None
    width: int
    height: int
    file_hash: str
    source: str | None
    user_tags: list[str]
    global_caption: str | None
    semantic_attributes: dict[str, Any] = Field(default_factory=dict)
    model_version: str | None
    status: ImageStatus
    error_message: str | None
    created_at: datetime
    updated_at: datetime


class ImageSummary(BaseModel):
    """Compact view used in gallery listings."""

    model_config = ConfigDict(from_attributes=True)

    image_id: str
    file_name: str
    thumbnail_path: str | None
    global_caption: str | None
    status: ImageStatus
    region_count: int = 0


# ---------------------------------------------------------------------------
# Region
# ---------------------------------------------------------------------------
class RegionCreate(BaseModel):
    region_id: str
    image_id: str
    mask_path: str | None = None
    crop_path: str
    bbox: list[int] = Field(min_length=4, max_length=4)
    area_ratio: float = 0.0
    confidence: float | None = None
    category: str | None = None
    caption: str | None = None
    tags: list[str] = Field(default_factory=list)
    visual_attributes: dict[str, Any] = Field(default_factory=dict)
    position: str | None = None
    model_version: str | None = None


class RegionRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    region_id: str
    image_id: str
    mask_path: str | None
    crop_path: str
    bbox: list[int]
    area_ratio: float
    confidence: float | None
    category: str | None
    caption: str | None
    tags: list[str]
    visual_attributes: dict[str, Any]
    position: str | None
    model_version: str | None
    created_at: datetime


# ---------------------------------------------------------------------------
# QueryLog
# ---------------------------------------------------------------------------
class QueryLogCreate(BaseModel):
    query_id: str
    query_text: str
    query_type: QueryType
    strategy: str | None = None
    retrieved_items: list[dict[str, Any]] = Field(default_factory=list)
    answer: str | None = None
    latency_ms: int = 0
    feedback: dict[str, Any] | None = None


class QueryLogRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    query_id: str
    query_text: str
    query_type: QueryType
    strategy: str | None
    retrieved_items: list[dict[str, Any]]
    answer: str | None
    latency_ms: int
    feedback: dict[str, Any] | None
    created_at: datetime
