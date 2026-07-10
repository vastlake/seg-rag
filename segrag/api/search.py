"""Search API: POST /api/search"""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter
from pydantic import BaseModel, Field

from segrag.core.config import get_settings
from segrag.core.ids import new_id
from segrag.core.logging import get_logger
from segrag.db import QueryLogCreate, QueryType, session_scope
from segrag.db.repositories import QueryLogRepository

router = APIRouter(prefix="/api/search", tags=["search"])
_log = get_logger("segrag.api.search")


class SearchRequest(BaseModel):
    query: str
    top_k: int = Field(default=10, ge=1, le=50)
    strategy: str = "hybrid_region"
    filters: dict[str, Any] = Field(default_factory=dict)


@router.post("")
async def search(req: SearchRequest) -> dict[str, Any]:
    import time

    settings = get_settings()
    from segrag import factories
    from segrag.db import get_session_factory
    from segrag.retrieval.hybrid_retriever import HybridRetriever

    vs = factories.build_vector_store(settings)
    lexical_store = factories.build_lexical_store(settings) if settings.retrieval.enable_lexical else None
    te = factories.build_text_embedder(settings)
    ie = factories.build_image_embedder(settings)
    factory = get_session_factory()

    retriever = HybridRetriever(
        vs, te, ie, factory,
        lexical_store=lexical_store,
        weights=dict(settings.retrieval.weights),
        top_k_image=settings.retrieval.top_k_image,
        top_k_region=settings.retrieval.top_k_region,
        rrf_k=settings.retrieval.rrf_k,
        enable_visual_text_query=settings.retrieval.enable_visual_text_query,
        max_results_per_image=settings.retrieval.max_results_per_image,
    )

    t0 = time.monotonic()
    results = await retriever.search(
        req.query,
        top_k=req.top_k,
        strategy=req.strategy,
        filters=req.filters or None,
    )
    latency_ms = int((time.monotonic() - t0) * 1000)

    items = [
        {
            "image_id": r.image_id,
            "region_id": r.region_id,
            "score": round(r.score, 6),
            "image_url": r.image_url,
            "thumbnail_url": r.thumbnail_url,
            "crop_url": r.crop_url,
            "mask_url": r.mask_url,
            "bbox": r.bbox,
            "caption": r.caption,
            "tags": r.tags,
            "reason": r.reason,
        }
        for r in results
    ]

    # Log query
    try:
        async with session_scope() as session:
            await QueryLogRepository(session).create(
                QueryLogCreate(
                    query_id=new_id("query"),
                    query_text=req.query,
                    query_type=QueryType.search,
                    strategy=req.strategy,
                    retrieved_items=items,
                    latency_ms=latency_ms,
                )
            )
    except Exception as e:
        _log.warning("search.log_failed", error=str(e))

    return {
        "query": req.query,
        "strategy": req.strategy,
        "top_k": req.top_k,
        "latency_ms": latency_ms,
        "results": items,
    }
