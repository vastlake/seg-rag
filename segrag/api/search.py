"""Text and visual search APIs."""

from __future__ import annotations

import json
import tempfile
import time
from pathlib import Path
from typing import Any

from fastapi import APIRouter, File, Form, HTTPException, UploadFile, status
from pydantic import BaseModel, Field

from segrag.core.config import get_settings
from segrag.core.ids import new_id
from segrag.core.logging import get_logger
from segrag.db import QueryLogCreate, QueryType, session_scope
from segrag.db.repositories import ImageRepository, QueryLogRepository, RegionRepository

router = APIRouter(prefix="/api/search", tags=["search"])
_log = get_logger("segrag.api.search")
_MAX_REFERENCE_BYTES = 20 * 1024 * 1024


class SearchRequest(BaseModel):
    query: str
    top_k: int = Field(default=10, ge=1, le=50)
    strategy: str = "hybrid_region"
    filters: dict[str, Any] = Field(default_factory=dict)


class SimilarRequest(BaseModel):
    top_k: int = Field(default=10, ge=1, le=50)
    mode: str = "hybrid"
    filters: dict[str, Any] = Field(default_factory=dict)
    exclude_self: bool = True


@router.post("")
async def search(req: SearchRequest) -> dict[str, Any]:
    """Existing text-to-image / text-to-region semantic search."""
    settings = get_settings()
    from segrag import factories
    from segrag.db import get_session_factory
    from segrag.retrieval.hybrid_retriever import HybridRetriever

    vs = factories.build_vector_store(settings)
    lexical_store = factories.build_lexical_store(settings) if settings.retrieval.enable_lexical else None
    te = factories.build_text_embedder(settings)
    ie = factories.build_image_embedder(settings)
    retriever = HybridRetriever(
        vs, te, ie, get_session_factory(),
        lexical_store=lexical_store,
        weights=dict(settings.retrieval.weights),
        top_k_image=settings.retrieval.top_k_image,
        top_k_region=settings.retrieval.top_k_region,
        rrf_k=settings.retrieval.rrf_k,
        enable_visual_text_query=settings.retrieval.enable_visual_text_query,
        max_results_per_image=settings.retrieval.max_results_per_image,
    )
    t0 = time.monotonic()
    try:
        results = await retriever.search(
            req.query, top_k=req.top_k, strategy=req.strategy, filters=req.filters or None
        )
    except ValueError as exc:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_ENTITY, str(exc)) from exc
    latency_ms = int((time.monotonic() - t0) * 1000)
    items = [_text_result_item(result) for result in results]
    await _log_query(req.query, req.strategy, items, latency_ms)
    return {
        "query": req.query,
        "strategy": req.strategy,
        "top_k": req.top_k,
        "latency_ms": latency_ms,
        "results": items,
    }


@router.post("/by-image")
async def search_by_uploaded_image(
    file: UploadFile = File(...),
    mode: str = Form(default="hybrid"),
    top_k: int = Form(default=10),
    roi: str | None = Form(default=None),
    filters: str | None = Form(default=None),
) -> dict[str, Any]:
    """Search from an uploaded reference image without adding it to the asset library."""
    _validate_image_mode(mode)
    _validate_top_k(top_k)
    parsed_roi = _parse_roi(roi)
    parsed_filters = _parse_filters(filters)
    suffix = Path(file.filename or "reference.png").suffix or ".png"
    temp_path: Path | None = None
    query_path: Path | None = None
    try:
        payload = await file.read()
        if not payload:
            raise HTTPException(status.HTTP_400_BAD_REQUEST, "empty reference image")
        if len(payload) > _MAX_REFERENCE_BYTES:
            raise HTTPException(status.HTTP_413_REQUEST_ENTITY_TOO_LARGE, "reference image exceeds 20 MB")
        with tempfile.NamedTemporaryFile(prefix="segrag-query-", suffix=suffix, delete=False) as handle:
            handle.write(payload)
            temp_path = Path(handle.name)
        query_path = _apply_roi(temp_path, parsed_roi)
        t0 = time.monotonic()
        results = await _run_image_search(query_path, top_k, mode, parsed_filters)
        latency_ms = int((time.monotonic() - t0) * 1000)
        items = [_image_result_item(result) for result in results]
        await _log_query(f"[image] {file.filename or 'upload'}", f"image_{mode}", items, latency_ms)
        return {
            "query": {"kind": "uploaded_image", "file_name": file.filename, "roi": parsed_roi},
            "mode": mode,
            "top_k": top_k,
            "latency_ms": latency_ms,
            "results": items,
        }
    finally:
        for path in {temp_path, query_path}:
            if path and path.exists():
                path.unlink(missing_ok=True)


@router.post("/by-image-id/{image_id}")
async def search_by_image_id(image_id: str, req: SimilarRequest) -> dict[str, Any]:
    """Find visually similar assets from an already indexed full image."""
    _validate_image_mode(req.mode)
    async with session_scope() as session:
        image = await ImageRepository(session).get(image_id)
        if image is None:
            raise HTTPException(status.HTTP_404_NOT_FOUND, f"image {image_id} not found")
        image_path = Path(image.image_path)
    if not image_path.is_file():
        raise HTTPException(status.HTTP_409_CONFLICT, "stored reference image file is unavailable")
    t0 = time.monotonic()
    results = await _run_image_search(
        image_path,
        req.top_k,
        req.mode,
        req.filters or None,
        exclude_image_id=image_id if req.exclude_self else None,
    )
    latency_ms = int((time.monotonic() - t0) * 1000)
    items = [_image_result_item(result) for result in results]
    await _log_query(f"[image_id] {image_id}", f"image_{req.mode}", items, latency_ms)
    return {
        "query": {"kind": "stored_image", "image_id": image_id},
        "mode": req.mode,
        "top_k": req.top_k,
        "latency_ms": latency_ms,
        "results": items,
    }


@router.post("/by-region-id/{region_id}")
async def search_by_region_id(region_id: str, req: SimilarRequest) -> dict[str, Any]:
    """Find visually similar reusable regions from an indexed region crop."""
    _validate_image_mode(req.mode)
    async with session_scope() as session:
        region = await RegionRepository(session).get(region_id)
        if region is None:
            raise HTTPException(status.HTTP_404_NOT_FOUND, f"region {region_id} not found")
        crop_path = Path(region.crop_path)
        owner_image_id = region.image_id
    if not crop_path.is_file():
        raise HTTPException(status.HTTP_409_CONFLICT, "stored reference crop is unavailable")
    t0 = time.monotonic()
    results = await _run_image_search(
        crop_path,
        req.top_k,
        req.mode,
        req.filters or None,
        exclude_image_id=owner_image_id if req.exclude_self else None,
    )
    latency_ms = int((time.monotonic() - t0) * 1000)
    items = [_image_result_item(result) for result in results]
    await _log_query(f"[region_id] {region_id}", f"region_{req.mode}", items, latency_ms)
    return {
        "query": {"kind": "stored_region", "region_id": region_id, "image_id": owner_image_id},
        "mode": req.mode,
        "top_k": req.top_k,
        "latency_ms": latency_ms,
        "results": items,
    }


async def _run_image_search(
    image_path: Path,
    top_k: int,
    mode: str,
    filters: dict[str, Any] | None = None,
    *,
    exclude_image_id: str | None = None,
):
    settings = get_settings()
    from segrag import factories
    from segrag.retrieval.image_retriever import ImageRetriever

    retriever = ImageRetriever(
        factories.build_vector_store(settings),
        factories.build_image_embedder(settings),
        top_k_image=settings.retrieval.top_k_image,
        top_k_region=settings.retrieval.top_k_region,
        rrf_k=settings.retrieval.rrf_k,
        max_results_per_image=settings.retrieval.max_results_per_image,
    )
    return await retriever.search_path(
        image_path,
        top_k=top_k,
        mode=mode,
        filters=filters,
        exclude_image_id=exclude_image_id,
    )


def _text_result_item(result) -> dict[str, Any]:
    return {
        "image_id": result.image_id,
        "region_id": result.region_id,
        "score": round(result.score, 6),
        "image_url": result.image_url,
        "thumbnail_url": result.thumbnail_url,
        "crop_url": result.crop_url,
        "mask_url": result.mask_url,
        "bbox": result.bbox,
        "caption": result.caption,
        "tags": result.tags,
        "reason": result.reason,
    }


def _image_result_item(result) -> dict[str, Any]:
    return {
        "image_id": result.image_id,
        "region_id": result.region_id,
        "score": round(result.score, 6),
        "match_type": result.match_type,
        "image_url": result.image_url,
        "thumbnail_url": result.thumbnail_url,
        "crop_url": result.crop_url,
        "mask_url": result.mask_url,
        "bbox": result.bbox,
        "caption": result.caption,
        "tags": result.tags,
        "reason": result.reason,
    }


async def _log_query(query: str, strategy: str, items: list[dict[str, Any]], latency_ms: int) -> None:
    try:
        async with session_scope() as session:
            await QueryLogRepository(session).create(QueryLogCreate(
                query_id=new_id("query"),
                query_text=query,
                query_type=QueryType.search,
                strategy=strategy,
                retrieved_items=items,
                latency_ms=latency_ms,
            ))
    except Exception as exc:
        _log.warning("search.log_failed", error=str(exc))


def _validate_image_mode(mode: str) -> None:
    if mode not in {"image", "region", "hybrid"}:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_ENTITY, "mode must be image, region, or hybrid")


def _validate_top_k(top_k: int) -> None:
    if not 1 <= top_k <= 50:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_ENTITY, "top_k must be between 1 and 50")


def _parse_filters(raw: str | None) -> dict[str, Any] | None:
    if not raw:
        return None
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_ENTITY, "filters must be a JSON object") from exc
    if not isinstance(parsed, dict):
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_ENTITY, "filters must be a JSON object")
    return parsed


def _parse_roi(raw: str | None) -> list[int] | None:
    if not raw:
        return None
    try:
        value = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_ENTITY, "roi must be JSON [x, y, w, h]") from exc
    if not isinstance(value, list) or len(value) != 4 or any(not isinstance(x, int) for x in value):
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_ENTITY, "roi must be JSON [x, y, w, h]")
    if value[2] <= 0 or value[3] <= 0:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_ENTITY, "roi width and height must be positive")
    return value


def _apply_roi(path: Path, roi: list[int] | None) -> Path:
    try:
        from PIL import Image
        with Image.open(path) as image:
            image.load()
            if roi is None:
                return path
            x, y, width, height = roi
            left, top = max(0, x), max(0, y)
            right, bottom = min(image.width, x + width), min(image.height, y + height)
            if right <= left or bottom <= top:
                raise HTTPException(status.HTTP_422_UNPROCESSABLE_ENTITY, "roi does not overlap the reference image")
            crop_path = path.with_name(f"{path.stem}-roi.png")
            image.crop((left, top, right, bottom)).convert("RGB").save(crop_path, "PNG")
            return crop_path
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_ENTITY, "invalid reference image") from exc
