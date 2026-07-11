#!/usr/bin/env bash
# Launch Gradio frontend in a detached screen, listening on 0.0.0.0:7860.
# Frontend talks to the FastAPI backend via SEGRAG_API_BASE.
set -euo pipefail
cd /root/autodl-tmp/seg-rag

screen -S segrag-gradio -X quit 2>/dev/null || true
sleep 1

mkdir -p logs

screen -dmL -Logfile logs/gradio.log -S segrag-gradio bash -lc '
  cd /root/autodl-tmp/seg-rag
  source .venv/bin/activate
  export SEGRAG_CONFIG=configs/gpu.yaml
  export SEGRAG_API_BASE=http://127.0.0.1:8000
  export GRADIO_HOST=0.0.0.0
  export GRADIO_PORT=7860
  export HF_ENDPOINT=https://hf-mirror.com
  exec python -m segrag.frontend.gradio_app
'

# Wait for port 7860
for i in $(seq 1 30); do
  if (echo > /dev/tcp/127.0.0.1/7860) 2>/dev/null; then
    echo "[$(date +%T)] Gradio listening on :7860 after ${i}s"
    break
  fi
  sleep 1
done

echo
tail -10 logs/gradio.log
echo
screen -ls
