"""Phase 1 tests: ORM models, schemas, repositories, lifecycle."""

from __future__ import annotations

import pytest
from sqlalchemy.exc import IntegrityError

from segrag.core.ids import new_id
from segrag.db import (
    ImageCreate,
    ImageRepository,
    ImageStatus,
    QueryLogCreate,
    QueryLogRepository,
    QueryType,
    RegionCreate,
    RegionRepository,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _make_image_payload(**overrides) -> ImageCreate:
    img_id = overrides.pop("image_id", new_id("image"))
    base = dict(
        image_id=img_id,
        file_name="demo.jpg",
        image_path=f"data/images/{img_id}.jpg",
        thumbnail_path=f"data/thumbnails/{img_id}.jpg",
        width=1024,
        height=768,
        file_hash="hash123",
        source="course_material",
        user_tags=["demo"],
    )
    base.update(overrides)
    return ImageCreate(**base)


def _make_region_payload(image_id: str, **overrides) -> RegionCreate:
    reg_id = overrides.pop("region_id", new_id("region"))
    base = dict(
        region_id=reg_id,
        image_id=image_id,
        mask_path=f"data/masks/{reg_id}.png",
        crop_path=f"data/crops/{reg_id}.jpg",
        bbox=[10, 20, 100, 80],
        area_ratio=0.05,
        confidence=0.9,
        category="object",
        caption="a small region",
        tags=["demo"],
        position="center",
    )
    base.update(overrides)
    return RegionCreate(**base)


# ---------------------------------------------------------------------------
# Image repository
# ---------------------------------------------------------------------------
async def test_image_create_and_get(db_session) -> None:
    repo = ImageRepository(db_session)
    payload = _make_image_payload()

    created = await repo.create(payload)
    assert created.image_id == payload.image_id
    assert created.status == ImageStatus.pending

    fetched = await repo.get(payload.image_id)
    assert fetched is not None
    assert fetched.file_hash == "hash123"
    assert fetched.user_tags == ["demo"]


async def test_image_get_by_hash(db_session) -> None:
    repo = ImageRepository(db_session)
    payload = _make_image_payload(file_hash="unique_hash")
    await repo.create(payload)

    found = await repo.get_by_hash("unique_hash")
    assert found is not None
    assert found.image_id == payload.image_id

    missing = await repo.get_by_hash("does_not_exist")
    assert missing is None


async def test_image_status_transitions(db_session) -> None:
    repo = ImageRepository(db_session)
    payload = _make_image_payload()
    await repo.create(payload)

    updated = await repo.update_status(payload.image_id, ImageStatus.processing)
    assert updated is not None
    assert updated.status == ImageStatus.processing
    assert updated.error_message is None

    failed = await repo.update_status(payload.image_id, ImageStatus.failed, error="boom")
    assert failed is not None
    assert failed.status == ImageStatus.failed
    assert failed.error_message == "boom"


async def test_image_caption_update(db_session) -> None:
    repo = ImageRepository(db_session)
    payload = _make_image_payload()
    await repo.create(payload)

    updated = await repo.update_caption(payload.image_id, "a sky", model_version="mock-v1")
    assert updated is not None
    assert updated.global_caption == "a sky"
    assert updated.model_version == "mock-v1"


async def test_image_list_filters(db_session) -> None:
    repo = ImageRepository(db_session)
    await repo.create(_make_image_payload(source="course"))
    await repo.create(_make_image_payload(source="course"))
    await repo.create(_make_image_payload(source="design"))

    all_imgs = await repo.list()
    assert len(all_imgs) == 3
    course_imgs = await repo.list(source="course")
    assert len(course_imgs) == 2

    assert await repo.count() == 3
    assert await repo.count(status=ImageStatus.pending) == 3


async def test_image_duplicate_id_rejected(db_session) -> None:
    repo = ImageRepository(db_session)
    payload = _make_image_payload(image_id="img_dup")
    await repo.create(payload)
    await db_session.commit()

    with pytest.raises(IntegrityError):
        await repo.create(_make_image_payload(image_id="img_dup", file_hash="other"))
        await db_session.commit()
    await db_session.rollback()


# ---------------------------------------------------------------------------
# Region repository
# ---------------------------------------------------------------------------
async def test_region_bulk_create_and_list(db_session) -> None:
    img_repo = ImageRepository(db_session)
    region_repo = RegionRepository(db_session)
    image = await img_repo.create(_make_image_payload())

    payloads = [_make_region_payload(image.image_id) for _ in range(3)]
    regions = await region_repo.bulk_create(payloads)
    assert len(regions) == 3

    listed = await region_repo.list_for_image(image.image_id)
    assert len(listed) == 3
    assert {r.region_id for r in listed} == {p.region_id for p in payloads}

    assert await region_repo.count_for_image(image.image_id) == 3


async def test_region_cascade_delete_when_image_removed(db_session) -> None:
    img_repo = ImageRepository(db_session)
    region_repo = RegionRepository(db_session)
    image = await img_repo.create(_make_image_payload())
    await region_repo.bulk_create(
        [_make_region_payload(image.image_id) for _ in range(2)]
    )

    deleted = await img_repo.delete(image.image_id)
    assert deleted is True
    assert await region_repo.count_for_image(image.image_id) == 0


async def test_region_explicit_delete_for_image(db_session) -> None:
    img_repo = ImageRepository(db_session)
    region_repo = RegionRepository(db_session)
    image = await img_repo.create(_make_image_payload())
    await region_repo.bulk_create(
        [_make_region_payload(image.image_id) for _ in range(4)]
    )

    n = await region_repo.delete_for_image(image.image_id)
    assert n == 4
    assert await region_repo.count_for_image(image.image_id) == 0


# ---------------------------------------------------------------------------
# QueryLog repository
# ---------------------------------------------------------------------------
async def test_query_log_create_and_list(db_session) -> None:
    repo = QueryLogRepository(db_session)
    payload = QueryLogCreate(
        query_id=new_id("query"),
        query_text="蓝色科技风背景",
        query_type=QueryType.search,
        strategy="hybrid_region",
        retrieved_items=[{"image_id": "img_x", "score": 0.9}],
        latency_ms=128,
    )
    created = await repo.create(payload)
    assert created.query_text == "蓝色科技风背景"
    assert created.query_type == QueryType.search
    assert created.retrieved_items[0]["score"] == 0.9

    recent = await repo.list_recent()
    assert len(recent) == 1
