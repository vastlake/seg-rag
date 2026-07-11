"""Visual image-to-image and region-to-region retrieval."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import ClassVar

from segrag.retrieval.scoring import rrf_fusion


@dataclass
class ImageSearchResult:
    """One visual search match with the reusable asset metadata needed by clients."""

    image_id: str
    region_id: str | None
    score: float
    match_type: str
    image_url: str | None = None
    thumbnail_url: str | None = None
    crop_url: str | None = None
    mask_url: str | None = None
    bbox: list[int] | None = None
    caption: str | None = None
    tags: list[str] = field(default_factory=list)
    reason: str = ""


class ImageRetriever:
    """Search the visual collections with an image embedding from the same encoder.

    The class deliberately never accepts a BGE/text vector.  Both the reference
    image and the indexed candidates are embedded through ``image_embedder``.
    """

    VALID_MODES: ClassVar[set[str]] = {"image", "region", "hybrid"}

    def __init__(
        self,
        vector_store,
        image_embedder,
        *,
        top_k_image: int = 20,
        top_k_region: int = 50,
        rrf_k: int = 60,
        max_results_per_image: int = 2,
    ):
        self._vs = vector_store
        self._embedder = image_embedder
        self._top_k_image = max(1, top_k_image)
        self._top_k_region = max(1, top_k_region)
        self._rrf_k = max(1, rrf_k)
        self._max_results_per_image = max(1, max_results_per_image)

    async def search_path(
        self,
        image_path: str | Path,
        *,
        top_k: int = 10,
        mode: str = "hybrid",
        filters: dict | None = None,
        exclude_image_id: str | None = None,
    ) -> list[ImageSearchResult]:
        """Encode a reference image and return visually similar images/regions."""
        if mode not in self.VALID_MODES:
            raise ValueError(f"unknown image-search mode: {mode}")
        if top_k <= 0:
            return []
        path = Path(image_path)
        if not path.is_file():
            raise FileNotFoundError(f"reference image not found: {path}")
        if self._vs is None or self._embedder is None:
            return []

        query_vector = self._embedder.embed_images([str(path)])[0]
        ranked_lists: list[list[tuple[str, float]]] = []
        weights: list[float] = []
        if mode in {"image", "hybrid"}:
            image_hits = self._vs.query("image_visual", query_vector, self._top_k_image, filters=filters)
            if image_hits:
                ranked_lists.append([(hit.id, hit.score) for hit in image_hits])
                weights.append(1.0)
        if mode in {"region", "hybrid"}:
            region_hits = self._vs.query("region_visual", query_vector, self._top_k_region, filters=filters)
            if region_hits:
                ranked_lists.append([(hit.id, hit.score) for hit in region_hits])
                weights.append(1.0)
        if not ranked_lists:
            return []

        fused = rrf_fusion(ranked_lists, k=self._rrf_k, weights=weights)
        normalizer = max((item.score for item in fused), default=1.0) or 1.0
        return await self._hydrate_results(
            fused,
            normalizer=normalizer,
            top_k=top_k,
            exclude_image_id=exclude_image_id,
        )

    async def _hydrate_results(
        self,
        fused,
        *,
        normalizer: float,
        top_k: int,
        exclude_image_id: str | None,
    ) -> list[ImageSearchResult]:
        from segrag.db import ImageRepository, RegionRepository, session_scope

        results: list[ImageSearchResult] = []
        async with session_scope() as session:
            image_repo = ImageRepository(session)
            region_repo = RegionRepository(session)
            for item in fused:
                score = min(1.0, max(0.0, item.score / normalizer))
                if item.id.startswith("reg_"):
                    region = await region_repo.get(item.id)
                    if region is None or region.image_id == exclude_image_id:
                        continue
                    image = await image_repo.get(region.image_id)
                    if image is None:
                        continue
                    results.append(ImageSearchResult(
                        image_id=region.image_id,
                        region_id=region.region_id,
                        score=score,
                        match_type="region_visual",
                        image_url=_asset_url("/assets/images", image.image_path),
                        thumbnail_url=_asset_url("/assets/thumbnails", image.thumbnail_path),
                        crop_url=_asset_url("/assets/crops", region.crop_path),
                        mask_url=_asset_url("/assets/masks", region.mask_path) if region.mask_path else None,
                        bbox=region.bbox,
                        caption=region.caption,
                        tags=region.tags or [],
                        reason="visual similarity between the reference image and this segmented region",
                    ))
                elif item.id.startswith("img_"):
                    image = await image_repo.get(item.id)
                    if image is None or image.image_id == exclude_image_id:
                        continue
                    results.append(ImageSearchResult(
                        image_id=image.image_id,
                        region_id=None,
                        score=score,
                        match_type="image_visual",
                        image_url=_asset_url("/assets/images", image.image_path),
                        thumbnail_url=_asset_url("/assets/thumbnails", image.thumbnail_path),
                        caption=image.global_caption,
                        tags=image.user_tags or [],
                        reason="visual similarity between the reference image and this full image",
                    ))

        results.sort(key=lambda result: result.score, reverse=True)
        return _diversify(results, top_k, self._max_results_per_image)


def _asset_url(prefix: str, path: str | None) -> str | None:
    return f"{prefix}/{Path(path).name}" if path else None


def _diversify(
    results: list[ImageSearchResult], top_k: int, max_results_per_image: int
) -> list[ImageSearchResult]:
    selected: list[ImageSearchResult] = []
    counts: dict[str, int] = {}
    for result in results:
        count = counts.get(result.image_id, 0)
        if count >= max_results_per_image:
            continue
        counts[result.image_id] = count + 1
        selected.append(result)
        if len(selected) >= top_k:
            break
    return selected
