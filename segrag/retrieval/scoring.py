"""RRF fusion and strategy-specific scoring."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class RankedItem:
    id: str                        # image_id or region_id
    score: float
    source_scores: dict[str, float] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)


def rrf_fusion(
    ranked_lists: list[list[tuple[str, float]]],
    *,
    k: int = 60,
    weights: list[float] | None = None,
) -> list[RankedItem]:
    """Reciprocal Rank Fusion across multiple ranked lists.

    Each list element is ``(id, score)``. Returns a merged list sorted by
    descending fused score.
    """
    if k < 0:
        raise ValueError("k must be non-negative")
    if not ranked_lists:
        return []
    if weights is None:
        weights = [1.0] * len(ranked_lists)

    scores: dict[str, float] = {}
    for lst, w in zip(ranked_lists, weights, strict=False):
        for rank, (id_, _score) in enumerate(lst, start=1):
            scores[id_] = scores.get(id_, 0.0) + w / (k + rank)

    total_w = sum(weights) if weights else 1.0
    result = [
        RankedItem(id=id_, score=s / total_w)
        for id_, s in sorted(scores.items(), key=lambda x: -x[1])
    ]
    return result


def rrf_score_to_unit_interval(score: float, *, k: int) -> float:
    """Scale normalized RRF to its theoretical ``[0, 1]`` range.

    ``rrf_fusion`` divides by the total active channel weight. An item ranked
    first in every active channel therefore has a maximum score of
    ``1 / (k + 1)``. This helper exposes an interpretable score to consumers.
    """
    if k < 0:
        raise ValueError("k must be non-negative")
    return min(1.0, max(0.0, float(score) * (k + 1)))


def weighted_fusion(
    score_maps: list[dict[str, float]],
    *,
    weights: list[float],
) -> list[RankedItem]:
    """Weighted linear combination of score maps."""
    combined: dict[str, float] = {}
    for sm, w in zip(score_maps, weights, strict=False):
        for id_, s in sm.items():
            combined[id_] = combined.get(id_, 0.0) + w * s
    return [
        RankedItem(id=id_, score=s)
        for id_, s in sorted(combined.items(), key=lambda x: -x[1])
    ]
