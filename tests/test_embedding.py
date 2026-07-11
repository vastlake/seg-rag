"""Tests for MockTextEmbedder and MockImageEmbedder: dim, normalization, determinism."""

from __future__ import annotations

import numpy as np
import pytest

from segrag.embedding.mock_embedder import MOCK_DIM, MockImageEmbedder, MockTextEmbedder
from segrag.embedding.text_embedder import _l2_normalize_rows


def test_l2_normalize_rows_produces_unit_vectors_and_keeps_zero_rows_finite():
    vectors = np.array([[3.0, 4.0], [0.0, 0.0]], dtype=np.float32)
    normalized = _l2_normalize_rows(vectors)
    assert np.linalg.norm(normalized[0]) == pytest.approx(1.0)
    assert np.all(np.isfinite(normalized))
    assert np.all(normalized[1] == 0.0)


# ----- MockTextEmbedder -----
def test_text_embedder_output_dim():
    te = MockTextEmbedder()
    vecs = te.embed_texts(["hello"])
    assert vecs.shape == (1, MOCK_DIM)  # (1, 384)
    assert vecs.dtype == np.float32


def test_text_embedder_multiple_inputs():
    te = MockTextEmbedder()
    vecs = te.embed_texts(["a", "b", "c"])
    assert vecs.shape == (3, MOCK_DIM)
    # Different texts → different vectors
    assert not np.allclose(vecs[0], vecs[1])


def test_text_embedder_normalized():
    """Output vectors must be unit vectors (L2 norm ≈ 1.0)."""
    te = MockTextEmbedder()
    vecs = te.embed_texts(["hello world", "test"])
    for i in range(len(vecs)):
        norm = float(np.linalg.norm(vecs[i]))
        assert norm == pytest.approx(1.0, abs=1e-5)


def test_text_embedder_deterministic():
    """Same text → exact same vector (SHA-256 deterministic)."""
    te = MockTextEmbedder()
    v1 = te.embed_texts(["hello"])[0]
    v2 = te.embed_texts(["hello"])[0]
    assert np.array_equal(v1, v2)


def test_text_embedder_empty_input():
    te = MockTextEmbedder()
    vecs = te.embed_texts([])
    assert vecs.shape == (0, MOCK_DIM)
    assert vecs.dtype == np.float32


# ----- MockImageEmbedder -----
def test_image_embedder_output_dim():
    ie = MockImageEmbedder()
    vecs = ie.embed_images(["/fake/path.jpg"])
    assert vecs.shape == (1, MOCK_DIM)
    assert vecs.dtype == np.float32


def test_image_embedder_normalized():
    ie = MockImageEmbedder()
    vecs = ie.embed_images(["/a.jpg", "/b.jpg"])
    for i in range(len(vecs)):
        norm = float(np.linalg.norm(vecs[i]))
        assert norm == pytest.approx(1.0, abs=1e-5)


def test_image_embedder_deterministic():
    """Same path → same vector."""
    ie = MockImageEmbedder()
    v1 = ie.embed_images(["/same/path.jpg"])[0]
    v2 = ie.embed_images(["/same/path.jpg"])[0]
    assert np.array_equal(v1, v2)


def test_image_embedder_empty_input():
    ie = MockImageEmbedder()
    vecs = ie.embed_images([])
    assert vecs.shape == (0, MOCK_DIM)
