# Historical Gradio Import

## Source

Historical candidate files are retained in `/tmp/gradio`. The import does
not move or delete them. The normal ingestion pipeline hashes every file,
skips the existing Tom and Jerry duplicate, copies new originals into
`data/images`, creates thumbnails and regions, and writes the new semantic
indexes.

## Command

```bash
cd /root/autodl-tmp/seg-rag
source .venv/bin/activate
SEGRAG_CONFIG=configs/gpu.yaml \
SEGRAG_STRICT_MODELS=1 \
HF_ENDPOINT=https://hf-mirror.com \
python scripts/ingest_folder.py \
  --input /tmp/gradio \
  --source historical-gradio \
  --tags historical,gradio-cache
```

For a long run, execute the command inside `screen` and monitor the log.
Do not run a second import against the same production data directory.

## Expected Scope at Scan Time

- 267 cache image files.
- 263 unique contents.
- 1 existing database duplicate.
- Approximately 262 new images expected after hash deduplication.

After ingestion completes, run the semantic backfill command for any
records that were imported by an older code path, then verify image/region
counts, semantic parse status, Chroma collections and FTS5 row counts.

## 2026-07-11 - Historical Import Started

- Started the deduplicated `/tmp/gradio` import in screen session
  `segrag-historical-import`.
- Command scope: 267 cache files, expected 263 unique contents, one existing
  database hash match, approximately 262 new image candidates.
- Initial progress after startup: 3 images done, 1 processing, 0 failed; the
  import keeps running in the background and writes `logs/historical-import.log`.
