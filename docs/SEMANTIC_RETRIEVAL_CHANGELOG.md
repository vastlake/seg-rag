# Semantic Retrieval Integration Changelog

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
