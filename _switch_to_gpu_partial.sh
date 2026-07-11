#!/usr/bin/env bash
# Switch the seg-rag API from mock to gpu_partial (SAM2 + SigLIP real, others mock).
set -euo pipefail
cd /root/autodl-tmp/seg-rag

# 1. Stop the old mock-mode API
screen -S segrag-api -X quit 2>/dev/null || true
sleep 1

# 2. Wipe old data so the new ingest produces real regions
rm -rf data
mkdir -p logs data

# 3. Init DB schema fresh
source .venv/bin/activate
export SEGRAG_CONFIG=configs/gpu_partial.yaml
export SEGRAG_STRICT_MODELS=1
export HF_ENDPOINT=https://hf-mirror.com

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
    print("DB initialized at", s.database_url, "config", s.config_path)
asyncio.run(main())
PY

# 4. Start API in screen (it will lazy-load SAM2/SigLIP on first request)
screen -dmL -Logfile logs/api.log -S segrag-api bash -lc '
  cd /root/autodl-tmp/seg-rag
  source .venv/bin/activate
  export SEGRAG_CONFIG=configs/gpu_partial.yaml
  export SEGRAG_STRICT_MODELS=1
  export HF_ENDPOINT=https://hf-mirror.com
  exec uvicorn segrag.main:app --host 0.0.0.0 --port 8000 --log-level info
'

# 5. Wait for port 8000
for i in $(seq 1 30); do
  if (echo > /dev/tcp/127.0.0.1/8000) 2>/dev/null; then
    echo "[$(date +%T)] API listening on :8000 after ${i}s"
    break
  fi
  sleep 1
done

# 6. Health check (config should now show gpu_partial)
echo
echo "=== /health ==="
curl -sS --max-time 10 http://127.0.0.1:8000/health
echo
