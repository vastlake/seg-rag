"""Repository layer wrapping SQLAlchemy queries.

Each repository owns one entity. Pipelines / API handlers should depend on
these instead of raw SQLAlchemy, so query logic stays in one place.
"""

from __future__ import annotations

from collections.abc import Sequence

from sqlalchemy import delete, func, select
from sqlalchemy.ext.asyncio import AsyncSession

from segrag.db.models import Image, ImageStatus, QueryLog, Region
from segrag.db.schemas import (
    ImageCreate,
    QueryLogCreate,
    RegionCreate,
)


# ---------------------------------------------------------------------------
# Images
# ---------------------------------------------------------------------------
class ImageRepository:
    def __init__(self, session: AsyncSession):
        self.session = session

    async def create(self, payload: ImageCreate) -> Image:
        image = Image(**payload.model_dump())
        self.session.add(image)
        await self.session.flush()
        return image

    async def get(self, image_id: str) -> Image | None:
        return await self.session.get(Image, image_id)

    async def get_by_hash(self, file_hash: str) -> Image | None:
        stmt = select(Image).where(Image.file_hash == file_hash)
        return (await self.session.execute(stmt)).scalar_one_or_none()

    async def list(
        self,
        *,
        status: ImageStatus | None = None,
        source: str | None = None,
        limit: int = 100,
        offset: int = 0,
    ) -> Sequence[Image]:
        stmt = select(Image).order_by(Image.created_at.desc()).limit(limit).offset(offset)
        if status is not None:
            stmt = stmt.where(Image.status == status)
        if source is not None:
            stmt = stmt.where(Image.source == source)
        result = await self.session.execute(stmt)
        return result.scalars().all()

    async def count(self, *, status: ImageStatus | None = None) -> int:
        stmt = select(func.count()).select_from(Image)
        if status is not None:
            stmt = stmt.where(Image.status == status)
        return int((await self.session.execute(stmt)).scalar_one())

    async def update_status(
        self,
        image_id: str,
        status: ImageStatus,
        *,
        error: str | None = None,
    ) -> Image | None:
        image = await self.get(image_id)
        if image is None:
            return None
        image.status = status
        image.error_message = error
        await self.session.flush()
        return image

    async def update_caption(
        self,
        image_id: str,
        caption: str,
        model_version: str | None = None,
        semantic_attributes: dict | None = None,
    ) -> Image | None:
        image = await self.get(image_id)
        if image is None:
            return None
        image.global_caption = caption
        if model_version is not None:
            image.model_version = model_version
        if semantic_attributes is not None:
            image.semantic_attributes = semantic_attributes
        await self.session.flush()
        return image

    async def delete(self, image_id: str) -> bool:
        image = await self.get(image_id)
        if image is None:
            return False
        await self.session.delete(image)
        await self.session.flush()
        return True


# ---------------------------------------------------------------------------
# Regions
# ---------------------------------------------------------------------------
class RegionRepository:
    def __init__(self, session: AsyncSession):
        self.session = session

    async def create(self, payload: RegionCreate) -> Region:
        region = Region(**payload.model_dump())
        self.session.add(region)
        await self.session.flush()
        return region

    async def bulk_create(self, payloads: list[RegionCreate]) -> list[Region]:
        regions = [Region(**p.model_dump()) for p in payloads]
        self.session.add_all(regions)
        await self.session.flush()
        return regions

    async def get(self, region_id: str) -> Region | None:
        return await self.session.get(Region, region_id)

    async def list_for_image(self, image_id: str) -> Sequence[Region]:
        stmt = (
            select(Region)
            .where(Region.image_id == image_id)
            .order_by(Region.created_at.asc())
        )
        return (await self.session.execute(stmt)).scalars().all()

    async def count_for_image(self, image_id: str) -> int:
        stmt = select(func.count()).select_from(Region).where(Region.image_id == image_id)
        return int((await self.session.execute(stmt)).scalar_one())

    async def delete_for_image(self, image_id: str) -> int:
        stmt = delete(Region).where(Region.image_id == image_id)
        result = await self.session.execute(stmt)
        await self.session.flush()
        return int(result.rowcount or 0)


# ---------------------------------------------------------------------------
# QueryLog
# ---------------------------------------------------------------------------
class QueryLogRepository:
    def __init__(self, session: AsyncSession):
        self.session = session

    async def create(self, payload: QueryLogCreate) -> QueryLog:
        entry = QueryLog(**payload.model_dump())
        self.session.add(entry)
        await self.session.flush()
        return entry

    async def get(self, query_id: str) -> QueryLog | None:
        return await self.session.get(QueryLog, query_id)

    async def list_recent(self, limit: int = 50) -> Sequence[QueryLog]:
        stmt = select(QueryLog).order_by(QueryLog.created_at.desc()).limit(limit)
        return (await self.session.execute(stmt)).scalars().all()
