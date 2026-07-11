#!/usr/bin/env bash
# Launch SAM2 + SigLIP weight downloads + sam2 pip install in two background screen sessions.
set -euo pipefail
cd /root/autodl-tmp/seg-rag

mkdir -p models logs

# kill any pre-existing sessions of the same name
screen -S segrag-dl -X quit 2>/dev/null || true
screen -S segrag-pip -X quit 2>/dev/null || true
sleep 1

# screen 1: weight downloads (siglip first, then sam2)
screen -dmL -Logfile logs/dl.log -S segrag-dl bash -lc '
  cd /root/autodl-tmp/seg-rag
  source .venv/bin/activate
  export HF_ENDPOINT=https://hf-mirror.com
  echo "[$(date +%T)] === downloading siglip (~0.4 GB) ==="
  python scripts/download_models.py --only siglip
  echo
  echo "[$(date +%T)] === downloading sam2 (~0.9 GB) ==="
  python scripts/download_models.py --only sam2
  echo
  echo "[$(date +%T)] === ALL DONE ==="
  ls -la models/
'

# screen 2: sam2 python package via git
screen -dmL -Logfile logs/pip.log -S segrag-pip bash -lc '
  cd /root/autodl-tmp/seg-rag
  source .venv/bin/activate
  echo "[$(date +%T)] installing sam2 from github"
  pip install "git+https://github.com/facebookresearch/segment-anything-2.git@main"
  echo "[$(date +%T)] === SAM2 PIP DONE ==="
'

sleep 2
screen -ls
