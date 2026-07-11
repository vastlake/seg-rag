"""Tests for retrieval scoring (RRF, weighted fusion) and metrics."""

from __future__ import annotations

import pytest

from segrag.evaluation.metrics import compute_metrics, ndcg_at_k, recall_at_k, reciprocal_rank
from segrag.retrieval.scoring import rrf_fusion, rrf_score_to_unit_interval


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


def test_rrf_unit_score_reaches_one_for_first_in_every_active_channel():
    fused = rrf_fusion([[('a', 0.1)], [('a', 0.9)]], weights=[0.35, 0.55], k=60)
    assert rrf_score_to_unit_interval(fused[0].score, k=60) == pytest.approx(1.0)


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


def test_region_localization_excludes_queries_without_region_labels():
    qr = [
        {"retrieved_image_ids": ["img1"], "retrieved_region_ids": [], "relevant_image_ids": ["img1"], "relevant_region_ids": [], "latency_ms": 10},
        {"retrieved_image_ids": ["img2"], "retrieved_region_ids": ["reg2"], "relevant_image_ids": ["img2"], "relevant_region_ids": ["reg2"], "latency_ms": 10},
    ]
    assert compute_metrics("test", qr).region_localization_rate == pytest.approx(1.0)
