# Semantic Retrieval v1 Implementation

## Runtime Chain

```text
image upload
  -> whole-image Qwen semantic JSON (validated, retry once, fallback)
  -> SAM2 candidate regions
  -> region Qwen semantic JSON with whole-image context
  -> canonical image_search_doc and region_search_doc
  -> BGE-M3 dense vectors in Chroma + FTS5 lexical documents
  -> query: BGE dense recall + FTS5 exact recall
  -> weighted reciprocal-rank fusion + metadata boosts + per-image diversity
  -> image/region evidence returned by Search and QA APIs
```

## Stored Semantics

Image semantics are stored in `images.semantic_attributes`. Region semantics
are stored in `regions.visual_attributes`. The canonical search documents
are stored in both Chroma text collections and the `data/indexes/semantic_fts.sqlite3`
sidecar. Chroma visual collections remain an image-to-image capability and
are not part of text-query retrieval.

## Operational Requirements

Existing assets need an explicit re-index/re-enrichment job before they
acquire the new structured documents. This change deliberately does not
mutate production data or run an automatic backfill. Deploying the branch
therefore requires: database backup, application restart for the safe
SQLite column addition, and a separately approved re-index plan.

## Explicitly Deferred

- Grounding DINO prompts and SAM2 mask refinement.
- SigLIP text encoding or another compatible image/text embedding pair.
- Offline labelled retrieval benchmark, reranker training/selection, and
  quality gates for production rollout.
- Alembic migration management; the current SQLite compatibility helper is
  intentionally narrow and should be replaced before multi-environment use.
