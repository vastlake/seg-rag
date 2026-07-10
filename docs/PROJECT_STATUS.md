# Seg-RAG Project Status

**Snapshot:** 2026-07-11

## Runtime

Active repository: `/root/autodl-tmp/seg-rag`. Active branch: `master`.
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
  -> weighted RRF, metadata boost and diversity limit
  -> Search results and global QA evidence
```

## Data State and Historical Import

Before the historical import, production contained one image and eight
regions. `/tmp/gradio` contains 263 unique historical image contents not
yet in the production database, after excluding the one existing demo
duplicate. The import is executed with `scripts/ingest_folder.py` using
source `historical-gradio`; each image goes through the complete current
pipeline and is then covered by `scripts/reindex_semantic_assets.py` as
needed.

## Current Limits

- Image-scoped QA still uses the older direct region text-vector path and
  is not yet fused with FTS5.
- Grounding DINO, image-to-image search, learned reranking and a labelled
  offline benchmark are not implemented.
- Upload remains synchronous; large historical imports should run in a
  background screen session and be monitored from its log.
