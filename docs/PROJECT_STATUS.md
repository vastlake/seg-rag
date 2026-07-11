# Seg-RAG Project Status

**Snapshot:** 2026-07-11

## Runtime

Active repository: `/root/autodl-tmp/seg-rag`. Active branch:
`feat/smarter-region-filtering`.
API and Gradio run from this repository on ports 8000 and 7860. Model
weights remain under `models/` and are not tracked or copied.

The local master contains the functional semantic-retrieval changes and
the historical backfill tool. It is ahead of `origin/master`; no external
push was made. Pre-existing untracked helper files remain untouched.

## Current Chain

```text
upload or historical cache import
  -> hash dedup and original/thumbnail storage
  -> Qwen whole-image structured semantics
  -> SAM2 regions
  -> Qwen region semantics with position/context
  -> canonical search documents
  -> BGE-M3 Chroma text vectors + FTS5 lexical documents
  -> weighted RRF, bounded metadata rerank and diversity limit
  -> Search results and global QA evidence
```

## Data State and Historical Import

The current runtime library contains four completed images and 28 completed
regions. Chroma contains 4 image-text, 4 image-visual, 28 region-text and 28
region-visual vectors; FTS5 contains the matching 32 semantic documents.

The returned retrieval `score` is a normalized weighted-RRF fusion score in
`[0, 1]`, not a calibrated relevance probability or a raw cosine similarity.
Metadata terms are a bounded secondary preference. See
[`RETRIEVAL_SCORE_DESIGN_CN.md`](RETRIEVAL_SCORE_DESIGN_CN.md) for the exact
formula and interpretation.

## Current Limits

- Image-scoped QA still uses the older direct region text-vector path and
  is not yet fused with FTS5.
- Grounding DINO and learned reranking are not implemented.
- The benchmark runner is wired to the same retrieval channels as the API,
  but there is no labelled `data/eval/queries.jsonl` dataset yet; quality
  claims require manual relevance labels before comparing Recall@K, MRR and
  nDCG.
- Upload remains synchronous; large historical imports should run in a
  background screen session and be monitored from its log.
