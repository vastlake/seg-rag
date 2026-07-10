"""QA API: POST /api/qa"""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter
from pydantic import BaseModel, Field

from segrag.core.config import get_settings
from segrag.core.ids import new_id
from segrag.core.logging import get_logger
from segrag.db import QueryLogCreate, QueryType, session_scope
from segrag.db.repositories import QueryLogRepository
from segrag.rag.base import EvidenceItem

router = APIRouter(prefix="/api/qa", tags=["qa"])
_log = get_logger("segrag.api.qa")


class QARequest(BaseModel):
    question: str
    image_id: str | None = None
    top_k: int = Field(default=5, ge=1, le=20)


@router.post("")
async def qa(req: QARequest) -> dict[str, Any]:
    import time

    settings = get_settings()
    from segrag import factories
    from segrag.db import ImageRepository, RegionRepository, get_session_factory
    from segrag.retrieval.hybrid_retriever import HybridRetriever

    vs = factories.build_vector_store(settings)
    lexical_store = factories.build_lexical_store(settings) if settings.retrieval.enable_lexical else None
    te = factories.build_text_embedder(settings)
    ie = factories.build_image_embedder(settings)
    answerer = factories.build_answerer(settings)
    factory = get_session_factory()

    t0 = time.monotonic()

    # Retrieve evidence
    if req.image_id:
        evidence = await _get_evidence_for_image(
            req.question, req.image_id, req.top_k, te, vs, factory
        )
    else:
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
        search_results = await retriever.search(
            req.question, top_k=req.top_k, strategy="hybrid_region"
        )
        evidence = []
        async with session_scope() as session:
            img_repo = ImageRepository(session)
            reg_repo = RegionRepository(session)
            for r in search_results:
                if r.region_id:
                    reg = await reg_repo.get(r.region_id)
                    if reg:
                        img = await img_repo.get(reg.image_id)
                        evidence.append(EvidenceItem(
                            image_id=reg.image_id,
                            region_id=reg.region_id,
                            caption=reg.caption or "",
                            tags=reg.tags or [],
                            bbox=reg.bbox,
                            score=r.score,
                            source=img.source if img else None,
                            crop_path=reg.crop_path,
                            mask_path=reg.mask_path,
                        ))
                else:
                    img = await img_repo.get(r.image_id)
                    if img:
                        evidence.append(EvidenceItem(
                            image_id=img.image_id,
                            region_id=None,
                            caption=img.global_caption or "",
                            tags=img.user_tags or [],
                            bbox=None,
                            score=r.score,
                            source=img.source,
                        ))

    result = answerer.answer(req.question, evidence)
    latency_ms = int((time.monotonic() - t0) * 1000)

    citations_out = [
        {
            "image_id": c.image_id,
            "region_id": c.region_id,
            "bbox": c.bbox,
            "caption": c.caption,
            "reason": c.reason,
            "crop_url": c.crop_url,
            "image_url": c.image_url,
        }
        for c in result.citations
    ]

    try:
        async with session_scope() as session:
            await QueryLogRepository(session).create(
                QueryLogCreate(
                    query_id=new_id("query"),
                    query_text=req.question,
                    query_type=QueryType.qa,
                    strategy="hybrid_region" if not req.image_id else "image_scoped",
                    retrieved_items=citations_out,
                    answer=result.answer,
                    latency_ms=latency_ms,
                )
            )
    except Exception as e:
        _log.warning("qa.log_failed", error=str(e))

    return {
        "question": req.question,
        "answer": result.answer,
        "citations": citations_out,
        "latency_ms": latency_ms,
    }


async def _get_evidence_for_image(
    question: str,
    image_id: str,
    top_k: int,
    te,
    vs,
    factory,
) -> list[EvidenceItem]:
    """Retrieve evidence restricted to one image's regions."""
    from segrag.db import ImageRepository, RegionRepository, session_scope

    q_vec = te.embed_texts([question])[0] if te else None
    if q_vec is None:
        return []

    # Query region_text filtered by image_id
    hits = vs.query(
        "region_text", q_vec, top_k * 3,
        filters={"image_id": image_id}
    )

    async with session_scope() as session:
        reg_repo = RegionRepository(session)
        img_repo = ImageRepository(session)
        img = await img_repo.get(image_id)
        evidence: list[EvidenceItem] = []
        for h in hits[:top_k]:
            reg = await reg_repo.get(h.id)
            if reg and reg.image_id == image_id:
                evidence.append(EvidenceItem(
                    image_id=image_id,
                    region_id=reg.region_id,
                    caption=reg.caption or "",
                    tags=reg.tags or [],
                    bbox=reg.bbox,
                    score=h.score,
                    source=img.source if img else None,
                    crop_path=reg.crop_path,
                    mask_path=reg.mask_path,
                ))
    return evidence
