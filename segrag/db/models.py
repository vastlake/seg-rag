"""SQLAlchemy ORM models.

Three core tables matching SegRAG_Code_Requirements_CN.md §6:
    - Image     (§6.1)
    - Region    (§6.2)
    - QueryLog  (§6.4)

Vector index metadata (§6.3) lives in Chroma, not in SQLite, so it does
not need its own ORM table.
"""

from __future__ import annotations

import enum
from datetime import datetime, timezone

from sqlalchemy import (
    JSON,
    DateTime,
    Enum,
    Float,
    ForeignKey,
    Integer,
    String,
    Text,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


class Base(DeclarativeBase):
    pass


# ---------------------------------------------------------------------------
# Enums
# ---------------------------------------------------------------------------
class ImageStatus(str, enum.Enum):
    pending = "pending"
    processing = "processing"
    done = "done"
    failed = "failed"


class QueryType(str, enum.Enum):
    search = "search"
    qa = "qa"


# ---------------------------------------------------------------------------
# Image
# ---------------------------------------------------------------------------
class Image(Base):
    __tablename__ = "images"

    image_id: Mapped[str] = mapped_column(String(64), primary_key=True)

    # File metadata
    file_name: Mapped[str] = mapped_column(String(512))
    image_path: Mapped[str] = mapped_column(String(1024))
    thumbnail_path: Mapped[str | None] = mapped_column(String(1024), nullable=True)
    width: Mapped[int] = mapped_column(Integer, default=0)
    height: Mapped[int] = mapped_column(Integer, default=0)
    file_hash: Mapped[str] = mapped_column(String(128), index=True)

    # Provenance
    source: Mapped[str | None] = mapped_column(String(255), nullable=True, index=True)
    user_tags: Mapped[list[str]] = mapped_column(JSON, default=list)

    # Semantic
    global_caption: Mapped[str | None] = mapped_column(Text, nullable=True)
    semantic_attributes: Mapped[dict] = mapped_column(JSON, default=dict)
    model_version: Mapped[str | None] = mapped_column(String(255), nullable=True)

    # Lifecycle
    status: Mapped[ImageStatus] = mapped_column(
        Enum(ImageStatus, native_enum=False),
        default=ImageStatus.pending,
        index=True,
    )
    error_message: Mapped[str | None] = mapped_column(Text, nullable=True)

    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utcnow, onupdate=utcnow
    )

    regions: Mapped[list[Region]] = relationship(
        back_populates="image",
        cascade="all, delete-orphan",
        lazy="selectin",
    )

    def __repr__(self) -> str:
        return f"<Image {self.image_id} status={self.status.value}>"


# ---------------------------------------------------------------------------
# Region
# ---------------------------------------------------------------------------
class Region(Base):
    __tablename__ = "regions"

    region_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    image_id: Mapped[str] = mapped_column(
        String(64),
        ForeignKey("images.image_id", ondelete="CASCADE"),
        index=True,
    )

    # File artifacts
    mask_path: Mapped[str | None] = mapped_column(String(1024), nullable=True)
    crop_path: Mapped[str] = mapped_column(String(1024))

    # Geometry
    bbox: Mapped[list[int]] = mapped_column(JSON)  # [x, y, w, h]
    area_ratio: Mapped[float] = mapped_column(Float, default=0.0)
    confidence: Mapped[float | None] = mapped_column(Float, nullable=True)

    # Semantic
    category: Mapped[str | None] = mapped_column(String(255), nullable=True)
    caption: Mapped[str | None] = mapped_column(Text, nullable=True)
    tags: Mapped[list[str]] = mapped_column(JSON, default=list)
    visual_attributes: Mapped[dict] = mapped_column(JSON, default=dict)
    position: Mapped[str | None] = mapped_column(String(64), nullable=True)

    # Provenance
    model_version: Mapped[str | None] = mapped_column(String(255), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)

    image: Mapped[Image] = relationship(back_populates="regions")

    def __repr__(self) -> str:
        return f"<Region {self.region_id} image={self.image_id}>"


# ---------------------------------------------------------------------------
# QueryLog
# ---------------------------------------------------------------------------
class QueryLog(Base):
    __tablename__ = "query_logs"

    query_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    query_text: Mapped[str] = mapped_column(Text)
    query_type: Mapped[QueryType] = mapped_column(
        Enum(QueryType, native_enum=False),
        index=True,
    )
    strategy: Mapped[str | None] = mapped_column(String(64), nullable=True)
    retrieved_items: Mapped[list[dict]] = mapped_column(JSON, default=list)
    answer: Mapped[str | None] = mapped_column(Text, nullable=True)
    latency_ms: Mapped[int] = mapped_column(Integer, default=0)
    feedback: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utcnow, index=True
    )

    def __repr__(self) -> str:
        return f"<QueryLog {self.query_id} type={self.query_type.value}>"
