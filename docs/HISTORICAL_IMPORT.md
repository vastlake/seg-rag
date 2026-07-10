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
