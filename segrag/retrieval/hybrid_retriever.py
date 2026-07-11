"""Hybrid semantic retriever: dense BGE recall + FTS5 exact recall + RRF."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from segrag.core.logging import get_logger
from segrag.retrieval.query_parser import ParsedQuery, parse_query
from segrag.retrieval.scoring import rrf_fusion, rrf_score_to_unit_interval

_log = get_logger("segrag.retrieval")


@dataclass
class SearchResult:
    image_id: str
    region_id: str | None
    score: float
    image_url: str | None = None
    thumbnail_url: str | None = None
    crop_url: str | None = None
    mask_url: str | None = None
    bbox: list[int] | None = None
    caption: str | None = None
    tags: list[str] = field(default_factory=list)
    reason: str = ""


class HybridRetriever:
    """Retrieve semantic image/region documents in one compatible text space.

    ``image_visual`` and ``region_visual`` remain populated for future
    image-to-image search. A text query reaches them only if a compatible
    multimodal text encoder is explicitly supplied and enabled.
    """

    def __init__(
        self,
        vector_store,
        text_embedder,
        image_embedder,
        db_session_factory,
        *,
        lexical_store=None,
        weights: dict[str, float] | None = None,
        top_k_image: int = 20,
        top_k_region: int = 50,
        rrf_k: int = 60,
        enable_visual_text_query: bool = False,
        max_results_per_image: int = 2,
    ):
        self._vs = vector_store
        self._te = text_embedder
        self._ie = image_embedder
        self._factory = db_session_factory
        self._lexical = lexical_store
        self._w = weights or {
            "image_text": 0.35,
            "image_lexical": 0.30,
            "image_visual": 0.0,
            "region_text": 0.55,
            "region_lexical": 0.45,
            "region_visual": 0.0,
        }
        self._top_k_image = top_k_image
        self._top_k_region = top_k_region
        self._rrf_k = rrf_k
        self._enable_visual_text_query = enable_visual_text_query
        self._max_results_per_image = max(1, max_results_per_image)

    async def search(
        self,
        query: str,
        *,
        top_k: int = 10,
        strategy: str = "hybrid_region",
        filters: dict | None = None,
    ) -> list[SearchResult]:
        if not query.strip() or top_k <= 0:
            return []
        pq = parse_query(query)
        use_image = strategy in ("image_only", "hybrid_region")
        use_region = strategy in ("region_only", "hybrid_region", "bbox_region")
        if not use_image and not use_region:
            raise ValueError(f"unknown retrieval strategy: {strategy}")

        lists: list[list[tuple[str, float]]] = []
        weights: list[float] = []
        q_vec = self._te.embed_texts([query])[0] if self._te is not None and self._vs is not None else None
        if q_vec is not None:
            if use_image:
                self._append_vector_channel(lists, weights, "image_text", q_vec, self._top_k_image, filters)
            if use_region:
                self._append_vector_channel(lists, weights, "region_text", q_vec, self._top_k_region, filters)

        if self._lexical is not None:
            if use_image:
                self._append_lexical_channel(lists, weights, "image_text", query, self._top_k_image, filters)
            if use_region:
                self._append_lexical_channel(lists, weights, "region_text", query, self._top_k_region, filters)

        if self._enable_visual_text_query and self._ie is not None and self._vs is not None:
            embed_texts = getattr(self._ie, "embed_texts", None)
            if callable(embed_texts):
                visual_q_vec = embed_texts([query])[0]
                if use_image:
                    self._append_vector_channel(lists, weights, "image_visual", visual_q_vec, self._top_k_image, filters)
                if use_region:
                    self._append_vector_channel(lists, weights, "region_visual", visual_q_vec, self._top_k_region, filters)
            else:
                _log.warning("retrieval.visual_text_disabled", reason="image embedder has no compatible text encoder")

        if not lists:
            return []
        fused = rrf_fusion(lists, weights=weights, k=self._rrf_k)
        for item in fused:
            item.score = rrf_score_to_unit_interval(item.score, k=self._rrf_k)
        image_items = [item for item in fused if item.id.startswith("img_")]
        region_items = [item for item in fused if item.id.startswith("reg_")]
        results = await self._build_results(image_items, region_items, pq=pq, strategy=strategy, top_k=top_k)
        return _diversify_results(results, top_k, self._max_results_per_image)

    def _append_vector_channel(self, lists, weights, collection: str, vector, top_k: int, filters: dict | None) -> None:
        weight = self._w.get(collection, 0.0)
        if weight <= 0:
            return
        hits = self._vs.query(collection, vector, top_k, filters=filters)
        if hits:
            lists.append([(hit.id, hit.score) for hit in hits])
            weights.append(weight)

    def _append_lexical_channel(self, lists, weights, collection: str, query: str, top_k: int, filters: dict | None) -> None:
        key = "image_lexical" if collection == "image_text" else "region_lexical"
        weight = self._w.get(key, 0.0)
        if weight <= 0:
            return
        hits = self._lexical.search(collection, query, top_k, filters=filters)
        if hits:
            lists.append([(hit.id, hit.score) for hit in hits])
            weights.append(weight)

    async def _build_results(self, image_items, region_items, *, pq: ParsedQuery, strategy: str, top_k: int) -> list[SearchResult]:
        from segrag.db import ImageRepository, RegionRepository, session_scope

        results: list[SearchResult] = []
        async with session_scope() as session:
            image_repo = ImageRepository(session)
            region_repo = RegionRepository(session)
            if strategy != "image_only":
                for item in region_items[:top_k * 4]:
                    region = await region_repo.get(item.id)
                    if region is None:
                        continue
                    image = await image_repo.get(region.image_id)
                    if image is None:
                        continue
                    results.append(SearchResult(
                        image_id=region.image_id,
                        region_id=region.region_id,
                        score=_apply_metadata_boost(
                            item.score, region, pq, self._w.get("metadata", 0.0)
                        ),
                        image_url=_asset_url("/assets/images", image.image_path),
                        thumbnail_url=_asset_url("/assets/thumbnails", image.thumbnail_path),
                        crop_url=_asset_url("/assets/crops", region.crop_path),
                        mask_url=_asset_url("/assets/masks", region.mask_path) if region.mask_path else None,
                        bbox=region.bbox,
                        caption=region.caption,
                        tags=region.tags or [],
                        reason=_reason_region(pq, region.caption, region.tags),
                    ))
            if strategy in ("image_only", "hybrid_region"):
                covered = {result.image_id for result in results}
                for item in image_items[:top_k * 4]:
                    image = await image_repo.get(item.id)
                    if image is None:
                        continue
                    score = _apply_image_metadata_boost(
                        item.score, image, pq, self._w.get("metadata", 0.0)
                    )
                    if strategy == "hybrid_region" and image.image_id in covered:
                        continue
                    results.append(SearchResult(
                        image_id=image.image_id,
                        region_id=None,
                        score=score if strategy == "image_only" else score * 0.9,
                        image_url=_asset_url("/assets/images", image.image_path),
                        thumbnail_url=_asset_url("/assets/thumbnails", image.thumbnail_path),
                        caption=image.global_caption,
                        tags=image.user_tags or [],
                        reason=_reason_image(pq, image.global_caption),
                    ))
        results.sort(key=lambda result: -result.score)
        return results


def _asset_url(prefix: str, path: str | None) -> str | None:
    return f"{prefix}/{Path(path).name}" if path else None


def _apply_metadata_boost(
    score: float, region, pq: ParsedQuery, metadata_weight: float = 0.0
) -> float:
    text = _region_text(region)
    multiplier = _metadata_multiplier(text, region.position or "", pq, metadata_weight)
    area_ratio = region.area_ratio or 0.0
    if area_ratio < 0.005 or area_ratio > 0.70:
        multiplier *= 0.90
    return min(1.0, max(0.0, score * multiplier))


def _apply_image_metadata_boost(
    score: float, image, pq: ParsedQuery, metadata_weight: float = 0.0
) -> float:
    attrs = image.semantic_attributes or {}
    text = " ".join([image.global_caption or "", " ".join(image.user_tags or []), *_attribute_values(attrs)]).lower()
    return min(1.0, max(0.0, score * _metadata_multiplier(text, "", pq, metadata_weight)))


def _region_text(region) -> str:
    return " ".join([region.caption or "", " ".join(region.tags or []), *_attribute_values(region.visual_attributes or {})]).lower()


def _attribute_values(attributes: dict[str, Any]) -> list[str]:
    values: list[str] = []
    for value in attributes.values():
        if isinstance(value, str):
            values.append(value)
        elif isinstance(value, (list, tuple, set)):
            values.extend(str(item) for item in value)
    return values


def _metadata_multiplier(
    text: str, position: str, pq: ParsedQuery, metadata_weight: float
) -> float:
    """Apply bounded metadata preference without overwhelming RRF evidence."""
    matches = 0
    for color in pq.colors:
        if color in text:
            matches += 1
    for pos in pq.positions:
        if pos.replace("-", "_") in position.lower() or pos in position.lower() or pos in text:
            matches += 1
    for usage in pq.usages:
        if usage in text:
            matches += 1
    # Metadata is a preference, not an absolute score. Cap the lift so one
    # keyword cannot overtake substantially better RRF rank.
    return 1.0 + min(0.25, max(0.0, metadata_weight) * matches)


def _diversify_results(results: list[SearchResult], top_k: int, max_per_image: int) -> list[SearchResult]:
    selected: list[SearchResult] = []
    counts: dict[str, int] = {}
    for result in results:
        count = counts.get(result.image_id, 0)
        if count >= max_per_image:
            continue
        counts[result.image_id] = count + 1
        selected.append(result)
        if len(selected) >= top_k:
            break
    return selected


def _reason_image(pq: ParsedQuery, caption: str | None) -> str:
    parts = ["image semantic match"]
    if pq.colors:
        parts.append("color=" + ",".join(pq.colors))
    if pq.usages:
        parts.append("usage=" + ",".join(pq.usages))
    if caption:
        parts.append(caption[:80])
    return "; ".join(parts)


def _reason_region(pq: ParsedQuery, caption: str | None, tags: list[str] | None) -> str:
    parts = ["region semantic match"]
    if pq.colors:
        parts.append("color=" + ",".join(pq.colors))
    if pq.positions:
        parts.append("position=" + ",".join(pq.positions))
    if pq.usages:
        parts.append("usage=" + ",".join(pq.usages))
    if tags:
        parts.append("tags=" + ",".join(tags[:4]))
    if caption:
        parts.append(caption[:60])
    return "; ".join(parts)
