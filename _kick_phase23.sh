#!/usr/bin/env bash
# Phase 2-3 kickoff: download Qwen2.5-VL-7B + BGE-M3 in parallel screens,
# install GPU-only python deps in a third screen.
set -euo pipefail
cd /root/autodl-tmp/seg-rag

mkdir -p logs

# kill old sessions
for s in segrag-dl-qwen segrag-dl-bge segrag-pip-gpu; do
  screen -S "$s" -X quit 2>/dev/null || true
done
sleep 1

# Qwen download (the heavy one)
screen -dmL -Logfile logs/dl_qwen.log -S segrag-dl-qwen bash -lc '
  cd /root/autodl-tmp/seg-rag
  source .venv/bin/activate
  export HF_ENDPOINT=https://hf-mirror.com
  echo "[$(date +%T)] === downloading Qwen2.5-VL-7B-Instruct (~16 GB) ==="
  python scripts/download_models.py --only qwen
  echo "[$(date +%T)] === QWEN DONE ==="
  du -sh models/Qwen__Qwen2.5-VL-7B-Instruct 2>/dev/null
'

# BGE-M3 download (smaller)
screen -dmL -Logfile logs/dl_bge.log -S segrag-dl-bge bash -lc '
  cd /root/autodl-tmp/seg-rag
  source .venv/bin/activate
  export HF_ENDPOINT=https://hf-mirror.com
  echo "[$(date +%T)] === downloading bge-m3 (~2.3 GB) ==="
  python scripts/download_models.py --only bge
  echo "[$(date +%T)] === BGE DONE ==="
  du -sh models/BAAI__bge-m3 2>/dev/null
'

# GPU-only pip deps (bitsandbytes, einops, accelerate, FlagEmbedding)
screen -dmL -Logfile logs/pip_gpu.log -S segrag-pip-gpu bash -lc '
  cd /root/autodl-tmp/seg-rag
  source .venv/bin/activate
  echo "[$(date +%T)] === installing GPU-only python deps ==="
  pip install \
    "bitsandbytes>=0.43.0" \
    "accelerate>=0.34.0" \
    "einops>=0.8.0" \
    "FlagEmbedding>=1.2.0"
  echo "[$(date +%T)] === GPU PIP DONE ==="
'

sleep 2
screen -ls
