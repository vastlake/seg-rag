"""Tests for HybridRetriever: search, RRF fusion, strategy switching, metadata boost."""

from __future__ import annotations

import os
from pathlib import Path
from types import SimpleNamespace

import pytest
import pytest_asyncio
from PIL import Image

from segrag.retrieval.hybrid_retriever import _apply_metadata_boost
from segrag.retrieval.query_parser import parse_query


def test_metadata_boost_is_bounded_and_multiplicative():
    region = SimpleNamespace(
        caption="red icon at the bottom",
        tags=[],
        visual_attributes={},
        position="bottom",
        area_ratio=0.1,
    )
    score = _apply_metadata_boost(0.5, region, parse_query("red bottom icon"), 0.1)
    assert score == pytest.approx(0.625)


def _make_test_image(path: Path, w=300, h=200) -> Path:
    img = Image.new("RGB", (w, h), color=(80, 120, 200))
    img.save(str(path), "JPEG")
    return path


@pytest_asyncio.fixture
async def retriever_env(tmp_path: Path):
    """Isolated DB + Chroma + data dirs, seeded with one ingested image."""
    from segrag.core.config import reset_settings_cache
    from segrag.db import drop_all, get_session_factory, init_db, init_engine, reset_engine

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

    # Seed one image via full mock pipeline
    from segrag.ingestion.pipeline import ingest_file
    src = _make_test_image(tmp_path / "sample.jpg")
    result = await ingest_file(src, source="test", user_tags=["demo", "blue"])
    assert result.error is None, result.error
    assert result.status.value == "done"

    # Build retriever manually
    from segrag import factories
    vs = factories.build_vector_store(settings)
    te = factories.build_text_embedder(settings)
    ie = factories.build_image_embedder(settings)
    factory = get_session_factory()

    from segrag.retrieval.hybrid_retriever import HybridRetriever
    retriever = HybridRetriever(
        vs, te, ie, factory,
        weights=dict(settings.retrieval.weights),
        top_k_image=settings.retrieval.top_k_image,
        top_k_region=settings.retrieval.top_k_region,
    )

    yield {
        "retriever": retriever,
        "image_id": result.image_id,
        "settings": settings,
    }

    await drop_all()
    await reset_engine()
    if prev is None:
        os.environ.pop("SEGRAG_DATA_DIR", None)
    else:
        os.environ["SEGRAG_DATA_DIR"] = prev
    reset_settings_cache()


# ----- Basic search -----
async def test_search_hybrid_returns_results(retriever_env):
    retriever = retriever_env["retriever"]
    results = await retriever.search("blue", top_k=10, strategy="hybrid_region")
    assert len(results) > 0
    for r in results:
        assert r.image_id.startswith("img_")
        assert isinstance(r.score, float)
        assert 0.0 <= r.score <= 1.0


async def test_search_result_fields_complete(retriever_env):
    retriever = retriever_env["retriever"]
    results = await retriever.search("blue", top_k=5, strategy="hybrid_region")
    # At least one result should be a region-level hit
    assert len(results) > 0
    region_results = [r for r in results if r.region_id is not None]
    if region_results:
        r = region_results[0]
        assert r.region_id.startswith("reg_")
        assert r.crop_url is not None
        assert r.bbox is not None
        assert len(r.bbox) == 4
        assert r.caption is not None
        assert len(r.reason) > 0


async def test_search_strategy_image_only(retriever_env):
    retriever = retriever_env["retriever"]
    results = await retriever.search("blue", top_k=10, strategy="image_only")
    # image_only should return image-level results (region_id is None)
    for r in results:
        assert r.region_id is None


async def test_search_strategy_region_only(retriever_env):
    retriever = retriever_env["retriever"]
    results = await retriever.search("blue", top_k=10, strategy="region_only")
    # region_only results should all have region_id (unless no regions match)
    if results:
        region_count = sum(1 for r in results if r.region_id is not None)
        image_count = sum(1 for r in results if r.region_id is None)
        assert region_count >= image_count


async def test_search_top_k_respects_limit(retriever_env):
    retriever = retriever_env["retriever"]
    results = await retriever.search("blue", top_k=3, strategy="hybrid_region")
    assert len(results) <= 3


async def test_search_deterministic(retriever_env):
    """Same query → same results (mock embedders are deterministic)."""
    retriever = retriever_env["retriever"]
    r1 = await retriever.search("blue", top_k=5, strategy="hybrid_region")
    r2 = await retriever.search("blue", top_k=5, strategy="hybrid_region")
    assert len(r1) == len(r2)
    for a, b in zip(r1, r2, strict=True):
        assert a.image_id == b.image_id
        assert a.region_id == b.region_id
        assert a.score == b.score
