# Seg-RAG Project Status

**Snapshot:** 2026-07-11

## Runtime

The active repository is `/root/autodl-tmp/seg-rag`. The active branch is
`master`, currently at `95d0a3c`. API and Gradio run from this repository
on ports 8000 and 7860. Model weights remain under `models/` and are not
tracked or copied by the development work.

The local Git `master` contains the functional semantic-retrieval changes.
It is ahead of `origin/master`; no push to the external origin was made.
The existing user-owned untracked helper files remain untouched and are
intentionally not part of the commits.

## Current End-to-End Chain

```text
upload
  -> hash dedup and original/thumbnail storage
  -> Qwen whole-image structured semantics
  -> existing SAM2 regions
  -> Qwen region semantics with position and whole-image context
  -> canonical image/region search documents
  -> BGE-M3 text vectors in Chroma
  -> FTS5 exact-term documents
  -> weighted RRF, metadata boost, diversity limit
  -> image/region Search results and global QA evidence
```

Text queries do not query SigLIP image-vector collections. SigLIP visual
vectors remain available for a future compatible image-to-image flow.

## Current Data State

The production asset library contains one completed image and eight regions.
All image and region semantic parse states are `valid`. The current FTS5
sidecar contains one `image_text` row and eight `region_text` rows. The
complete inventory and database paths are recorded in `ASSET_INVENTORY.md`.

## Current Limits

- Only one user asset is currently in the production database; the other
  server images found by the global scan are system/tool resources.
- Image-scoped QA still uses the older direct region text-vector path and
  is not yet fused with FTS5.
- Grounding DINO, image-to-image search, a learned reranker and a labelled
  offline retrieval benchmark are not implemented.
- The full historical test suite has a slow baseline that exceeds the
  remote command timeout; the documented 20-test semantic gate is the
  current reliable regression gate.
- Existing API behavior is synchronous during upload; large batches need a
  task queue before production scale-up.
