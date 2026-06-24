"""Hybrid retriever: multi-channel recall + RRF fusion.

Strategies:
  - image_only      : only image_text + image_visual collections
  - region_only     : only region_text + region_visual collections
  - hybrid_region   : all 4 collections, RRF fusion, metadata boost (default)
  - bbox_region     : alias for region_only (for evaluation comparison)
"""

from __future__ import annotations

from dataclasses import dataclass, field

from segrag.core.logging import get_logger
from segrag.retrieval.query_parser import ParsedQuery, parse_query
from segrag.retrieval.scoring import rrf_fusion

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
    def __init__(
        self,
        vector_store,
        text_embedder,
        image_embedder,
        db_session_factory,
        *,
        weights: dict[str, float] | None = None,
        top_k_image: int = 20,
        top_k_region: int = 50,
    ):
        self._vs = vector_store
        self._te = text_embedder
        self._ie = image_embedder
        self._factory = db_session_factory
        self._w = weights or {
            "image_text": 0.25,
            "image_visual": 0.10,
            "region_text": 0.40,
            "region_visual": 0.15,
        }
        self._top_k_image = top_k_image
        self._top_k_region = top_k_region

    # ------------------------------------------------------------------
    async def search(
        self,
        query: str,
        *,
        top_k: int = 10,
        strategy: str = "hybrid_region",
        filters: dict | None = None,
    ) -> list[SearchResult]:
        pq = parse_query(query)

        q_vec = self._te.embed_texts([query])[0] if self._te else None
        if q_vec is None:
            return []

        lists: list[list[tuple[str, float]]] = []
        w_list: list[float] = []

        use_image = strategy in ("image_only", "hybrid_region")
        use_region = strategy in ("region_only", "hybrid_region", "bbox_region")

        if use_image:
            hits = self._vs.query("image_text", q_vec, self._top_k_image)
            lists.append([(h.id, h.score) for h in hits])
            w_list.append(self._w.get("image_text", 0.25))

            if self._ie:
                hits_v = self._vs.query("image_visual", q_vec, self._top_k_image)
                lists.append([(h.id, h.score) for h in hits_v])
                w_list.append(self._w.get("image_visual", 0.10))

        if use_region:
            hits_rt = self._vs.query("region_text", q_vec, self._top_k_region)
            lists.append([(h.id, h.score) for h in hits_rt])
            w_list.append(self._w.get("region_text", 0.40))

            if self._ie:
                hits_rv = self._vs.query("region_visual", q_vec, self._top_k_region)
                lists.append([(h.id, h.score) for h in hits_rv])
                w_list.append(self._w.get("region_visual", 0.15))

        if not lists:
            return []

        fused = rrf_fusion(lists, weights=w_list)

        # Separate image-level vs region-level IDs
        image_ids_ranked = [item for item in fused if item.id.startswith("img_")]
        region_ids_ranked = [item for item in fused if item.id.startswith("reg_")]

        results = await self._build_results(
            image_ids_ranked, region_ids_ranked,
            pq=pq, strategy=strategy, top_k=top_k,
        )
        return results[:top_k]

    # ------------------------------------------------------------------
    async def _build_results(
        self,
        image_items,
        region_items,
        *,
        pq: ParsedQuery,
        strategy: str,
        top_k: int,
    ) -> list[SearchResult]:
        from segrag.db import ImageRepository, RegionRepository, session_scope

        results: list[SearchResult] = []

        if strategy == "image_only":
            async with session_scope() as session:
                img_repo = ImageRepository(session)
                for item in image_items[:top_k]:
                    img = await img_repo.get(item.id)
                    if img is None:
                        continue
                    results.append(SearchResult(
                        image_id=img.image_id,
                        region_id=None,
                        score=item.score,
                        image_url=f"/assets/images/{img.image_id}.jpg",
                        thumbnail_url=f"/assets/thumbnails/{img.image_id}.jpg",
                        caption=img.global_caption,
                        tags=img.user_tags or [],
                        reason=_reason_image(pq, img.global_caption),
                    ))
        else:
            # region-level results
            async with session_scope() as session:
                reg_repo = RegionRepository(session)
                img_repo = ImageRepository(session)
                for item in region_items[:top_k * 2]:
                    reg = await reg_repo.get(item.id)
                    if reg is None:
                        continue
                    img = await img_repo.get(reg.image_id)
                    score = _apply_metadata_boost(item.score, reg, pq)
                    results.append(SearchResult(
                        image_id=reg.image_id,
                        region_id=reg.region_id,
                        score=score,
                        image_url=f"/assets/images/{reg.image_id}.jpg",
                        thumbnail_url=f"/assets/thumbnails/{reg.image_id}.jpg",
                        crop_url=f"/assets/crops/{reg.region_id}.jpg",
                        mask_url=f"/assets/masks/{reg.region_id}.png" if reg.mask_path else None,
                        bbox=reg.bbox,
                        caption=reg.caption,
                        tags=reg.tags or [],
                        reason=_reason_region(pq, reg.caption, reg.tags),
                    ))

                # Fallback: also include image-level hits not already covered
                if strategy == "hybrid_region":
                    covered_image_ids = {r.image_id for r in results}
                    for item in image_items:
                        if item.id in covered_image_ids:
                            continue
                        img = await img_repo.get(item.id)
                        if img is None:
                            continue
                        results.append(SearchResult(
                            image_id=img.image_id,
                            region_id=None,
                            score=item.score * 0.8,  # image-level is slightly down-weighted
                            image_url=f"/assets/images/{img.image_id}.jpg",
                            thumbnail_url=f"/assets/thumbnails/{img.image_id}.jpg",
                            caption=img.global_caption,
                            tags=img.user_tags or [],
                            reason=_reason_image(pq, img.global_caption),
                        ))

        results.sort(key=lambda r: -r.score)
        return results


def _apply_metadata_boost(score: float, region, pq: ParsedQuery) -> float:
    boost = 0.0
    tags_str = " ".join(region.tags or []).lower()
    caption_str = (region.caption or "").lower()
    text = tags_str + " " + caption_str

    for c in pq.colors:
        if c in text:
            boost += 0.05
    for p in pq.positions:
        if p.replace("-", "_") in (region.position or "").lower() or p in text:
            boost += 0.05
    for u in pq.usages:
        if u in text:
            boost += 0.05

    # Penalize very small or very large regions
    ar = region.area_ratio or 0.0
    if ar < 0.005 or ar > 0.70:
        boost -= 0.03
    return min(1.0, score + boost)


def _reason_image(pq: ParsedQuery, caption: str | None) -> str:
    parts = []
    if pq.colors:
        parts.append(f"color match: {', '.join(pq.colors)}")
    if pq.usages:
        parts.append(f"usage: {', '.join(pq.usages)}")
    if caption:
        parts.append(f"caption: {caption[:80]}")
    return "; ".join(parts) if parts else "image-level semantic match"


def _reason_region(pq: ParsedQuery, caption: str | None, tags: list[str] | None) -> str:
    parts = []
    if pq.colors:
        parts.append(f"color: {', '.join(pq.colors)}")
    if pq.positions:
        parts.append(f"position: {', '.join(pq.positions)}")
    if pq.usages:
        parts.append(f"usage: {', '.join(pq.usages)}")
    if tags:
        parts.append(f"tags: {', '.join((tags or [])[:4])}")
    if caption:
        parts.append(f"{caption[:60]}")
    return "; ".join(parts) if parts else "region-level semantic match"
