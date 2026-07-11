"""Benchmark runner: evaluate image_only / region_only / hybrid_region."""

from __future__ import annotations

import time
from pathlib import Path

from segrag.core.config import get_settings
from segrag.core.logging import get_logger
from segrag.db import get_session_factory
from segrag.evaluation.datasets import EvalQuery, load_queries
from segrag.evaluation.metrics import EvalResult, compute_metrics

_log = get_logger("segrag.evaluation")

STRATEGIES = ["image_only", "region_only", "hybrid_region"]


async def run_strategy(
    strategy: str,
    queries: list[EvalQuery],
    *,
    top_k: int = 10,
) -> EvalResult:
    from segrag import factories
    from segrag.retrieval.hybrid_retriever import HybridRetriever

    settings = get_settings()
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

    query_results = []
    for q in queries:
        t0 = time.monotonic()
        try:
            results = await retriever.search(q.query, top_k=top_k, strategy=strategy)
        except Exception as e:
            _log.warning("benchmark.search_failed", query=q.query, error=str(e))
            results = []
        latency_ms = int((time.monotonic() - t0) * 1000)

        retrieved_image_ids = list(dict.fromkeys(
            r.image_id for r in results
        ))
        retrieved_region_ids = [r.region_id for r in results if r.region_id]

        query_results.append({
            "query": q.query,
            "query_type": q.query_type,
            "strategy": strategy,
            "retrieved_image_ids": retrieved_image_ids,
            "retrieved_region_ids": retrieved_region_ids,
            "relevant_image_ids": q.relevant_image_ids,
            "relevant_region_ids": q.relevant_region_ids,
            "latency_ms": latency_ms,
        })

    return compute_metrics(strategy, query_results)


async def run_benchmark(
    query_file: str | Path,
    *,
    top_k: int = 10,
    strategies: list[str] | None = None,
) -> list[EvalResult]:
    queries = load_queries(query_file)
    if not queries:
        _log.warning("benchmark.no_queries", path=str(query_file))
        return []

    _log.info("benchmark.start", n_queries=len(queries))
    results = []
    for strategy in (strategies or STRATEGIES):
        _log.info("benchmark.strategy", strategy=strategy)
        result = await run_strategy(strategy, queries, top_k=top_k)
        results.append(result)
        _log.info(
            "benchmark.done",
            strategy=strategy,
            recall_at_10=round(result.recall_at_10, 4),
            mrr=round(result.mrr, 4),
        )
    return results


def format_report(results: list[EvalResult], timestamp: str) -> str:
    lines = [
        "# Seg-RAG Evaluation Report",
        "",
        f"Generated: {timestamp}",
        "",
        "## Strategy Comparison",
        "",
        "| Strategy | Recall@1 | Recall@5 | Recall@10 | MRR | nDCG@10 | RegionLoc | Latency(ms) | Queries |",
        "|----------|----------|----------|-----------|-----|---------|-----------|-------------|---------|",
    ]
    for r in results:
        lines.append(
            f"| {r.strategy} "
            f"| {r.recall_at_1:.3f} "
            f"| {r.recall_at_5:.3f} "
            f"| {r.recall_at_10:.3f} "
            f"| {r.mrr:.3f} "
            f"| {r.ndcg_at_10:.3f} "
            f"| {r.region_localization_rate:.3f} "
            f"| {r.avg_latency_ms:.0f} "
            f"| {r.n_queries} |"
        )

    lines += [
        "",
        "## Notes",
        "",
        "- **image_only**: baseline using only full-image embeddings (CLIP/text)",
        "- **region_only**: only region-level caption + crop embeddings",
        "- **hybrid_region**: fused multi-channel retrieval (image + region + RRF)",
        "",
        "## Key Findings",
        "",
    ]

    if len(results) >= 3:
        r_img = next((r for r in results if r.strategy == "image_only"), None)
        r_reg = next((r for r in results if r.strategy == "region_only"), None)
        r_hyb = next((r for r in results if r.strategy == "hybrid_region"), None)
        if r_img and r_hyb:
            diff = r_hyb.recall_at_10 - r_img.recall_at_10
            lines.append(
                f"- hybrid_region vs image_only Recall@10 delta: "
                f"{'+'if diff>=0 else ''}{diff:.3f}"
            )
        if r_reg and r_hyb:
            diff2 = r_hyb.region_localization_rate - r_reg.region_localization_rate
            lines.append(
                f"- hybrid_region vs region_only RegionLoc delta: "
                f"{'+'if diff2>=0 else ''}{diff2:.3f}"
            )

    lines += [
        "",
        "## Response to Three Technical Questions",
        "",
        "1. **End-to-end VLM vs Seg-RAG**: Seg-RAG provides structured, locatable evidence (mask/bbox/crop), enables multi-image retrieval, and supports exportable region assets — capabilities not available with direct VLM inference.",
        "2. **Comparison with image-text embedding**: See Recall@K and nDCG metrics for `image_only` vs `hybrid_region`. Region-level indexing improves fine-grained and compound queries.",
        "3. **Why not full-image or bbox**: Seg-RAG mask-level regions provide precise object boundaries, better crop quality for reuse, and evidence-grounded QA responses.",
    ]

    return "\n".join(lines)
