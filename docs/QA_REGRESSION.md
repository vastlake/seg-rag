# QA Regression Gate

This file defines the mandatory regression gate for semantic retrieval.
Any change to ingestion, captioning, semantic schemas, indexing, retrieval,
search/QA APIs, model adapters, or retrieval configuration must run the
gate before it is committed or deployed.

## Mandatory Command

```bash
PYTHON_BIN=/root/autodl-tmp/seg-rag/.venv/bin/python \
  bash scripts/qa_semantic_retrieval.sh
```

The script runs without loading SAM2, Qwen, BGE-M3, or SigLIP weights. It
must exit successfully and `git diff --check` must be clean. Record the
command result in `docs/dev/CHANGELOG_DEV.md` for every substantive change.

## Regression Coverage

| Area | Required evidence |
| --- | --- |
| Structured semantics | JSON extraction, schema normalization, fallback |
| Whole-image and region ingestion | semantic attributes, canonical documents, vector and FTS writes |
| Lexical recall | FTS upsert, query, source filtering, delete |
| Dense retrieval | BGE-compatible image/region text collections |
| Safety invariant | text queries do not query visual-only collections |
| Ranking | RRF fusion, metadata boosts, per-image diversity |
| Code hygiene | Python compilation and whitespace error check |

## Quality Acceptance

- Valid Qwen JSON is normalized to `semantic-v1`.
- Invalid Qwen JSON gets exactly one stricter retry, then a searchable
  fallback record; ingestion must not fail only because the model emitted
  malformed JSON.
- The same semantic document is present in the dense text index and FTS5.
- Text queries use BGE text vectors only against BGE text collections.
- Visual collections may be used only by a compatible image/text encoder or
  a separately implemented image-to-image flow.
- Search results retain valid stored filenames and never assume `.jpg` for
  original images.

## Current Test Boundary

The mandatory gate is intentionally fast and deterministic. It passed on
2026-07-10 with 20 tests. The repository currently collects 89 tests, but
the full suite and the historical API/database/factory/vector subset exceed
the remote command timeout without emitting a failure. They are not a
release gate until that slow baseline is split or configured to avoid model
initialization. Do not represent the full suite as passing.
