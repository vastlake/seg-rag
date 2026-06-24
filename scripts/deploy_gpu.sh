#!/usr/bin/env bash
# One-shot deploy script for cloud GPU.
#
# Run this on a fresh Ubuntu 22.04 + NVIDIA GPU box. It will:
#   1. Verify CUDA + Python
#   2. Create venv and install dependencies (CPU base + GPU extras)
#   3. Apply the Linux sqlite shim (Chroma compat)
#   4. Download all 4 model weights (~20 GB)
#   5. Run dry_run_check.py with strict mode -> abort on first failure
#   6. Smoke test: ingest 1 image with the real pipeline
#
# Idempotent: re-running skips steps that already succeeded.
#
# Usage:
#   bash scripts/deploy_gpu.sh
#   CUDA_VERSION=cu118 bash scripts/deploy_gpu.sh   # for CUDA 11.8

set -euo pipefail

# --- Config -----------------------------------------------------------------
CUDA_VERSION="${CUDA_VERSION:-cu121}"            # cu121 / cu118
PYTHON_BIN="${PYTHON_BIN:-python3.11}"
HF_ENDPOINT_DEFAULT="https://hf-mirror.com"
export HF_ENDPOINT="${HF_ENDPOINT:-$HF_ENDPOINT_DEFAULT}"
export SEGRAG_CONFIG="${SEGRAG_CONFIG:-configs/gpu.yaml}"
export SEGRAG_STRICT_MODELS=1

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

GREEN='\033[0;32m'; RED='\033[0;31m'; YELLOW='\033[1;33m'; NC='\033[0m'
log()  { echo -e "${GREEN}[deploy]${NC} $*"; }
warn() { echo -e "${YELLOW}[warn]${NC} $*"; }
fail() { echo -e "${RED}[fail]${NC} $*"; exit 1; }

# --- 1. Environment checks --------------------------------------------------
log "1/6  Environment checks"
command -v nvidia-smi >/dev/null || fail "nvidia-smi not found — is this a GPU host?"
nvidia-smi | head -1
command -v "$PYTHON_BIN" >/dev/null || fail "$PYTHON_BIN not installed"
"$PYTHON_BIN" --version

# --- 2. venv + deps ---------------------------------------------------------
log "2/6  Create venv + install deps (CUDA $CUDA_VERSION)"
if [[ ! -d .venv ]]; then
  "$PYTHON_BIN" -m venv .venv
fi
# shellcheck disable=SC1091
source .venv/bin/activate
python -m pip install --upgrade pip wheel

# PyTorch first, with the right CUDA wheel
python -c "import torch" 2>/dev/null || \
  pip install torch torchvision \
    --index-url "https://download.pytorch.org/whl/${CUDA_VERSION}"

pip install -e ".[dev]"
pip install -r requirements-gpu.txt

# Linux Chroma sqlite shim
pip install pysqlite3-binary

# --- 3. Download models -----------------------------------------------------
log "3/6  Download model weights (HF_ENDPOINT=$HF_ENDPOINT)"
python scripts/download_models.py

# --- 4. Pre-flight check ----------------------------------------------------
log "4/6  Pre-flight check (strict mode + GPU)"
python scripts/dry_run_check.py --config "$SEGRAG_CONFIG" --check-gpu

# --- 5. Init DB + storage ---------------------------------------------------
log "5/6  Init DB + storage"
python -c "
import asyncio
from segrag.core.config import get_settings
from segrag.db import init_engine, init_db
async def main():
    s = get_settings()
    s.paths.ensure()
    init_engine(s.database_url)
    await init_db()
asyncio.run(main())
"

# --- 6. Smoke test: ingest 1 sample image -----------------------------------
log "6/6  Smoke test: ingest 1 sample image"
SMOKE_DIR=$(mktemp -d)
python -c "
from PIL import Image
import os
os.makedirs('$SMOKE_DIR', exist_ok=True)
Image.new('RGB',(640,480),(64,128,200)).save('$SMOKE_DIR/smoke.jpg')
"
python scripts/ingest_folder.py --input "$SMOKE_DIR" --source smoke --limit 1
rm -rf "$SMOKE_DIR"

log "Deploy successful. Next steps:"
cat <<EOF

  # 1. Start the API:
  SEGRAG_CONFIG=$SEGRAG_CONFIG SEGRAG_STRICT_MODELS=1 \\
    uvicorn segrag.main:app --host 0.0.0.0 --port 8000

  # 2. Ingest your dataset:
  python scripts/ingest_folder.py --input /path/to/images --source course

  # 3. Run benchmark:
  python scripts/run_eval.py --query-file data/eval/queries.jsonl

EOF
