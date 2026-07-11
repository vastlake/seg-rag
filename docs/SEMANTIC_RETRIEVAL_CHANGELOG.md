# Semantic Retrieval Integration Changelog

## 2026-07-11 - Retrieval Score Calibration and Evaluation Parity

- Normalized weighted-RRF output to the theoretical `0..1` range. API field
  `score` now means fused rank evidence: `1.0` means the item is first in all
  active retrieval channels. It is not a probability or raw cosine score.
- Replaced the former absolute metadata additions (`+0.05` per match) with a
  bounded multiplicative preference. With the deployed `metadata: 0.10`,
  matching color/position/usage metadata can raise a candidate by at most 25%
  and can no longer dominate a much stronger RRF result.
- Explicitly L2-normalized BGE-M3 dense vectors before Chroma storage/query,
  making the L2-distance-to-cosine conversion deterministic.
- Removed image-search per-query max normalization, so visual-search fused
  scores use the same stable `0..1` interpretation instead of forcing every
  query's top candidate to `1.0`.
- Made offline benchmark construction match the API by enabling FTS5 and
  propagating RRF, visual-text-query and diversity configuration.
- Region localization now excludes queries without region relevance labels.
- Added regression coverage for score scaling, metadata bounds, vector
  normalization and RegionLoc denominator behavior.
- See [`RETRIEVAL_SCORE_DESIGN_CN.md`](RETRIEVAL_SCORE_DESIGN_CN.md) for the
  maintained score design and validation plan.

## 2026-07-10 - v1 Port Onto Current Master

- Ported semantic retrieval v1 onto the current `master` codebase on branch
  `semantic-retrieval-v1-integration`; the source development worktree had
  an unrelated Git history and was not force-merged.
- Preserved the current master branch behavior that supplies region position
  and whole-image caption context to region annotation.
- Added FTS5 cleanup to image deletion so lexical records do not survive a
  deleted image or region.
- Added isolated preview start/stop scripts using ports 8001/7861 and
  `data-semantic-preview` by default. They do not restart 8000/7860.
- Required QA gate: `PYTHON_BIN=/root/autodl-tmp/seg-rag/.venv/bin/python bash scripts/qa_semantic_retrieval.sh`.
## 2026-07-10 - Preview Scripts and FTS Delete Cleanup

- Added `scripts/start_semantic_preview.sh` and `scripts/stop_semantic_preview.sh`.
  The preview uses `data-semantic-preview`, API port 8001, and Gradio port 7861
  by default, and does not alter the active 8000/7860 service sessions.
- Added FTS5 cleanup to `DELETE /api/images/{image_id}` for both image and
  region semantic documents.

## 2026-07-10 - Integration QA Verification

- Ran `PYTHON_BIN=/root/autodl-tmp/seg-rag/.venv/bin/python bash scripts/qa_semantic_retrieval.sh` on the integration branch.
- Result: `20 passed` in `78.23s`; only two pre-existing third-party SWIG deprecation warnings.
- The gate includes static compilation and `git diff --check`.
## 2026-07-10 - Preview Port Collision Fix

- Updated the preview launcher to select the first available API port from
  8001 and Gradio port from 7861 when explicit port variables are not set.
- Added `data-semantic-preview/` to `.gitignore` so isolated preview data is
  never staged accidentally.
## 2026-07-10 - Existing Asset Semantic Backfill

- Added `scripts/reindex_semantic_assets.py` to refresh structured image and
  region semantics for already-ingested assets.
- The backfill preserves original files, IDs, existing SAM2 regions, and visual
  vectors. It refreshes Qwen semantic metadata plus BGE and FTS5 text indexes.
- Use `--dry-run` to inspect scope and `--image-id` to target a single asset.

## 2026-07-10 - Existing Asset Backfill Verification

- Ran the semantic QA gate after adding the backfill path: `20 passed` in
  `138.30s` with only pre-existing third-party deprecation warnings.
- Dry-run selected one existing completed image and eight existing regions.
- Executed `scripts/reindex_semantic_assets.py --image-id img_01KX646PTBA8JE523E9M7WEHE3` with the GPU configuration.
- Result: one image and all eight regions were refreshed successfully; all
  stored semantic parse statuses are `valid`.
- FTS5 now contains one `image_text` and eight `region_text` documents.
- Verified `/api/search` for `Tom and Jerry cartoon mouse`: returned the
  mouse/surfboard region evidence in 650ms.

## 2026-07-11 - Full Historical Asset Reindex Verification

- Scanned the current production asset library: one completed image, eight
  regions, and one matching image file/eight crop files on disk.
- Ran the backfill script without `--image-id` to process every completed
  historical image.
- Result: `succeeded=1`, `failed=0`; all image and region semantic parse states
  are `valid`.
- Final semantic index counts: one `image_text` and eight `region_text` FTS5
  documents, with matching Chroma text collections.
- Verified `/api/search` for `pink surfboard cartoon mouse`: returned the
  whole mouse/surfboard region and the pink surfboard region in 92ms.
