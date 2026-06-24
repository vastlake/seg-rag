"""Tests for retrieval scoring (RRF, weighted fusion) and metrics."""

from __future__ import annotations

from segrag.evaluation.metrics import compute_metrics, ndcg_at_k, recall_at_k, reciprocal_rank
from segrag.retrieval.scoring import rrf_fusion


# ----- RRF -----
def test_rrf_single_list():
    lst = [("a", 0.9), ("b", 0.8), ("c", 0.7)]
    fused = rrf_fusion([lst])
    ids = [r.id for r in fused]
    assert ids == ["a", "b", "c"]


def test_rrf_two_lists_merge():
    l1 = [("a", 0.9), ("b", 0.8)]
    l2 = [("b", 0.95), ("c", 0.7)]
    fused = rrf_fusion([l1, l2])
    # b appears in both lists and should score high
    ids = [r.id for r in fused]
    assert "b" in ids[:2]


def test_rrf_empty():
    assert rrf_fusion([]) == []


# ----- Metrics -----
def test_recall_at_k_perfect():
    assert recall_at_k(["a", "b", "c"], {"a", "b"}, k=5) == pytest.approx(1.0)


def test_recall_at_k_partial():
    r = recall_at_k(["a", "x", "y"], {"a", "b"}, k=3)
    assert r == pytest.approx(0.5)


def test_recall_at_k_empty_relevant():
    assert recall_at_k(["a"], set(), k=5) == 0.0


def test_mrr():
    assert reciprocal_rank(["x", "y", "a"], {"a"}) == pytest.approx(1 / 3)
    assert reciprocal_rank(["a", "b"], {"a"}) == pytest.approx(1.0)
    assert reciprocal_rank(["x"], {"a"}) == 0.0


def test_ndcg():
    assert ndcg_at_k(["a"], {"a"}, k=10) == pytest.approx(1.0)
    assert ndcg_at_k(["x"], {"a"}, k=10) == pytest.approx(0.0)


def test_compute_metrics_basic():
    qr = [
        {
            "retrieved_image_ids": ["img1", "img2"],
            "retrieved_region_ids": ["reg1"],
            "relevant_image_ids": ["img1"],
            "relevant_region_ids": ["reg1"],
            "latency_ms": 50,
        }
    ]
    result = compute_metrics("test_strategy", qr)
    assert result.recall_at_1 == pytest.approx(1.0)
    assert result.region_localization_rate == pytest.approx(1.0)
    assert result.n_queries == 1


import pytest
