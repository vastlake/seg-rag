#!/usr/bin/env bash
# Switch the API to full GPU mode (configs/gpu.yaml) and re-init.
# Pre-loads all heavy models once before the API serves traffic, so the
# first /api/images request doesn't pay 30s of startup cost.
set -euo pipefail
cd /root/autodl-tmp/seg-rag

screen -S segrag-api -X quit 2>/dev/null || true
sleep 1

# wipe data so ingestion produces fresh real-model regions/captions
rm -rf data
mkdir -p data logs

source .venv/bin/activate
export SEGRAG_CONFIG=configs/gpu.yaml
export SEGRAG_STRICT_MODELS=1
export HF_ENDPOINT=https://hf-mirror.com

# init DB schema
python - <<'PY'
import asyncio
from segrag.core.config import get_settings, reset_settings_cache
reset_settings_cache()
from segrag.db import init_engine, init_db
async def main():
    s = get_settings()
    s.paths.ensure()
    init_engine(s.database_url)
    await init_db()
    print("DB ready, config:", s.config_path,
          "models:", {k: getattr(s.models, k) for k in
                      ["segmenter","captioner","text_embedder","image_embedder","answerer"]})
asyncio.run(main())
PY

# Start API in screen — it will lazy-load heavy models on first request.
# Pre-warm by running dry_run_check with --check-gpu in foreground first.
echo
echo "=== Pre-warming dry_run_check (loads everything once) ==="
python scripts/dry_run_check.py --config configs/gpu.yaml --check-gpu 2>&1 | tail -25 || true

screen -dmL -Logfile logs/api.log -S segrag-api bash -lc '
  cd /root/autodl-tmp/seg-rag
  source .venv/bin/activate
  export SEGRAG_CONFIG=configs/gpu.yaml
  export SEGRAG_STRICT_MODELS=1
  export HF_ENDPOINT=https://hf-mirror.com
  exec uvicorn segrag.main:app --host 0.0.0.0 --port 8000 --log-level info
'

# wait for port
for i in $(seq 1 30); do
  if (echo > /dev/tcp/127.0.0.1/8000) 2>/dev/null; then
    echo "[$(date +%T)] API listening on :8000 after ${i}s"
    break
  fi
  sleep 1
done

curl -sS --max-time 10 http://127.0.0.1:8000/health
echo
