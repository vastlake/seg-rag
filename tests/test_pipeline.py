"""Integration test: full ingestion pipeline with mock adapters."""

from __future__ import annotations

import os
from pathlib import Path

import pytest_asyncio
from PIL import Image


def _make_test_image(path: Path, w=300, h=200) -> Path:
    img = Image.new("RGB", (w, h), color=(120, 80, 200))
    img.save(str(path), "JPEG")
    return path


@pytest_asyncio.fixture
async def pipeline_env(tmp_path):
    """Isolated DB + data dirs for pipeline tests."""
    from segrag.core.config import reset_settings_cache
    from segrag.db import drop_all, init_db, init_engine, reset_engine

    data_dir = tmp_path / "data"
    prev = os.environ.get("SEGRAG_DATA_DIR")
    os.environ["SEGRAG_DATA_DIR"] = str(data_dir)
    reset_settings_cache()

    from segrag.core.config import get_settings
    settings = get_settings()
    settings.paths.ensure()
    await reset_engine()
    init_engine(settings.database_url)
    await init_db()

    yield tmp_path

    await drop_all()
    await reset_engine()
    if prev is None:
        os.environ.pop("SEGRAG_DATA_DIR", None)
    else:
        os.environ["SEGRAG_DATA_DIR"] = prev
    reset_settings_cache()


async def test_ingest_creates_image_and_regions(tmp_path, pipeline_env):
    from segrag.db import ImageRepository, RegionRepository, session_scope
    from segrag.ingestion.pipeline import ingest_file

    src = _make_test_image(tmp_path / "sample.jpg")
    result = await ingest_file(src, source="test", user_tags=["demo"])

    assert result.error is None, result.error
    assert result.status.value == "done"
    assert not result.is_duplicate

    async with session_scope() as session:
        img = await ImageRepository(session).get(result.image_id)
        assert img is not None
        assert img.global_caption is not None

        regions = await RegionRepository(session).list_for_image(result.image_id)
        assert len(regions) >= 3
        for r in regions:
            assert Path(r.crop_path).exists()


async def test_ingest_dedup(tmp_path, pipeline_env):
    from segrag.ingestion.pipeline import ingest_file

    src = _make_test_image(tmp_path / "dup.jpg")
    r1 = await ingest_file(src, source="test")
    r2 = await ingest_file(src, source="test")

    assert r1.image_id == r2.image_id
    assert r2.is_duplicate is True


async def test_ingest_bad_file_returns_failed(tmp_path, pipeline_env):
    from segrag.ingestion.pipeline import ingest_file

    fake = tmp_path / "fake.jpg"
    fake.write_bytes(b"not an image")
    result = await ingest_file(fake, source="test")
    assert result.status.value == "failed"
    assert result.error is not None
