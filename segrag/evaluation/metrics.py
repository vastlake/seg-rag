"""Evaluation metrics: Recall@K, MRR, nDCG@K, region localization rate."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any


@dataclass
class EvalResult:
    strategy: str
    recall_at_1: float = 0.0
    recall_at_5: float = 0.0
    recall_at_10: float = 0.0
    mrr: float = 0.0
    ndcg_at_10: float = 0.0
    region_localization_rate: float = 0.0
    avg_latency_ms: float = 0.0
    n_queries: int = 0
    details: list[dict[str, Any]] = field(default_factory=list)


def recall_at_k(retrieved_ids: list[str], relevant_ids: set[str], k: int) -> float:
    if not relevant_ids:
        return 0.0
    hits = sum(1 for r in retrieved_ids[:k] if r in relevant_ids)
    return hits / len(relevant_ids)


def reciprocal_rank(retrieved_ids: list[str], relevant_ids: set[str]) -> float:
    for i, r in enumerate(retrieved_ids, start=1):
        if r in relevant_ids:
            return 1.0 / i
    return 0.0


def ndcg_at_k(retrieved_ids: list[str], relevant_ids: set[str], k: int) -> float:
    def dcg(ids: list[str], k_: int) -> float:
        s = 0.0
        for i, r in enumerate(ids[:k_], start=1):
            if r in relevant_ids:
                s += 1.0 / math.log2(i + 1)
        return s

    actual = dcg(retrieved_ids, k)
    ideal_hits = min(len(relevant_ids), k)
    ideal = sum(1.0 / math.log2(i + 1) for i in range(1, ideal_hits + 1))
    return actual / ideal if ideal > 0 else 0.0


def compute_metrics(
    strategy: str,
    query_results: list[dict[str, Any]],
) -> EvalResult:
    """
    query_results: list of dicts with keys:
        - retrieved_image_ids: list[str]
        - retrieved_region_ids: list[str]
        - relevant_image_ids: list[str]
        - relevant_region_ids: list[str]
        - latency_ms: int
    """
    r1s, r5s, r10s, mrrs, ndcgs, locs, lats = [], [], [], [], [], [], []

    for qr in query_results:
        img_ids = qr.get("retrieved_image_ids", [])
        reg_ids = qr.get("retrieved_region_ids", [])
        rel_imgs = set(qr.get("relevant_image_ids", []))
        rel_regs = set(qr.get("relevant_region_ids", []))

        # ``run_strategy`` maps region results to their owning image IDs.
        # Deduplicate defensively before computing image-level metrics.
        img_ids = list(dict.fromkeys(img_ids))
        r1s.append(recall_at_k(img_ids, rel_imgs, 1))
        r5s.append(recall_at_k(img_ids, rel_imgs, 5))
        r10s.append(recall_at_k(img_ids, rel_imgs, 10))
        mrrs.append(reciprocal_rank(img_ids, rel_imgs))
        ndcgs.append(ndcg_at_k(img_ids, rel_imgs, 10))

        # Region localization: at least one relevant region in top-10
        # Region localization is meaningful only for queries with region
        # relevance labels; general image-only queries are not misses.
        if rel_regs:
            locs.append(1.0 if any(r in rel_regs for r in reg_ids[:10]) else 0.0)
        lats.append(qr.get("latency_ms", 0))

    n = len(query_results)
    if n == 0:
        return EvalResult(strategy=strategy, n_queries=0)

    return EvalResult(
        strategy=strategy,
        recall_at_1=sum(r1s) / n,
        recall_at_5=sum(r5s) / n,
        recall_at_10=sum(r10s) / n,
        mrr=sum(mrrs) / n,
        ndcg_at_10=sum(ndcgs) / n,
        region_localization_rate=sum(locs) / len(locs) if locs else 0.0,
        avg_latency_ms=sum(lats) / n,
        n_queries=n,
        details=query_results,
    )
