#!/usr/bin/env bash
set -euo pipefail

PYTHON_BIN="${PYTHON_BIN:-python}"
export PYTHONPATH="${PYTHONPATH:-.}"

"$PYTHON_BIN" -m compileall -q segrag tests
"$PYTHON_BIN" -m pytest -q \
  tests/test_semantic_harness.py \
  tests/test_fts_store.py \
  tests/test_semantic_retriever_channels.py \
  tests/test_captioning.py \
  tests/test_pipeline.py \
  tests/test_hybrid_retriever.py
git diff --check
