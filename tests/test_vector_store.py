"""Tests for ChromaVectorStore."""

from __future__ import annotations

from pathlib import Path

import numpy as np


def test_chroma_upsert_query_delete(tmp_path: Path):
    from segrag.indexing.chroma_store import ChromaVectorStore

    store = ChromaVectorStore(persist_directory=tmp_path / "chroma")

    dim = 384
    ids = ["a", "b", "c"]
    vecs = np.random.default_rng(42).standard_normal((3, dim)).astype(np.float32)
    # Normalize
    vecs = vecs / np.linalg.norm(vecs, axis=1, keepdims=True)
    metas = [{"image_id": "img_1", "region_id": i} for i in ids]
    docs = ["a text", "b text", "c text"]

    store.upsert("region_text", ids, vecs, metas, docs)

    hits = store.query("region_text", vecs[0], top_k=3)
    assert len(hits) > 0
    assert hits[0].id == "a"  # self-match should be top
    assert 0.0 <= hits[0].score <= 1.0

    store.delete("region_text", ["a"])
    hits2 = store.query("region_text", vecs[0], top_k=3)
    assert all(h.id != "a" for h in hits2)


def test_chroma_upsert_empty(tmp_path):
    from segrag.indexing.chroma_store import ChromaVectorStore

    store = ChromaVectorStore(persist_directory=tmp_path / "chroma")
    # Should not raise
    store.upsert("image_text", [], np.zeros((0, 384)), [], [])
    assert store.count("image_text") == 0


def test_chroma_all_collections(tmp_path):
    from segrag.indexing.chroma_store import COLLECTIONS, ChromaVectorStore

    store = ChromaVectorStore(persist_directory=tmp_path / "chroma")
    for col in COLLECTIONS:
        assert store.count(col) == 0
