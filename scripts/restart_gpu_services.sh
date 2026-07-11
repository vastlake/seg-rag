#!/usr/bin/env bash
# Restart Seg-RAG GPU services without deleting existing data.
# Refuses to start if the SAM2 runtime or checkpoint is unavailable.
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VENV_DIR="${SEGRAG_VENV:-$ROOT_DIR/.venv}"
PYTHON_BIN="$VENV_DIR/bin/python"
CONFIG_PATH="${SEGRAG_CONFIG:-configs/gpu.yaml}"
HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"

cd "$ROOT_DIR"
test -x "$PYTHON_BIN" || { echo "Missing virtualenv: $VENV_DIR" >&2; exit 1; }
test -f "$CONFIG_PATH" || { echo "Missing config: $CONFIG_PATH" >&2; exit 1; }

"$PYTHON_BIN" - "$CONFIG_PATH" <<'PY'
from importlib.metadata import version
from pathlib import Path
import sys

from sam2.automatic_mask_generator import SAM2AutomaticMaskGenerator  # noqa: F401
from sam2.build_sam import build_sam2  # noqa: F401
from transformers.utils import is_bitsandbytes_available
from segrag.core.config import load_settings

settings = load_settings(sys.argv[1])
checkpoint = Path(settings.models.segmenter_config['checkpoint'])
if not checkpoint.is_file() or checkpoint.stat().st_size == 0:
    raise SystemExit(f"SAM2 checkpoint unavailable: {checkpoint}")
quantization = settings.models.captioner_config.get('quantization')
if quantization in {'nf4', 'fp4', '4bit'}:
    if not is_bitsandbytes_available('0.46.1'):
        raise SystemExit('bitsandbytes>=0.46.1 with CUDA support is required for Qwen 4-bit quantization')
    import bitsandbytes as bnb
    bnb_version = version('bitsandbytes')
else:
    bnb_version = 'not required'
try:
    import einops  # noqa: F401
    import open_clip  # noqa: F401
    import pysqlite3  # noqa: F401
    from FlagEmbedding import BGEM3FlagModel  # noqa: F401
except ImportError as exc:
    raise SystemExit(f'GPU runtime dependency unavailable: {exc}') from exc
print(f"Preflight OK: SAM-2 {version('SAM-2')}; bitsandbytes={bnb_version}; FlagEmbedding={version('FlagEmbedding')}; checkpoint={checkpoint}")
PY

mkdir -p logs
screen -S segrag-gradio -X quit 2>/dev/null || true
screen -S segrag-api -X quit 2>/dev/null || true
sleep 2

screen -dmL -Logfile logs/api.log -S segrag-api bash -lc "
  cd '$ROOT_DIR'
  export SEGRAG_CONFIG='$CONFIG_PATH' SEGRAG_STRICT_MODELS=1 HF_ENDPOINT='$HF_ENDPOINT'
  exec '$PYTHON_BIN' -m uvicorn segrag.main:app --host 0.0.0.0 --port 8000 --log-level info
"

for _ in $(seq 1 30); do
  if curl -fsS --max-time 2 http://127.0.0.1:8000/health >/dev/null 2>&1; then
    break
  fi
  sleep 1
done
curl -fsS --max-time 5 http://127.0.0.1:8000/health
printf '\n'

screen -dmL -Logfile logs/gradio.log -S segrag-gradio bash -lc "
  cd '$ROOT_DIR'
  export SEGRAG_CONFIG='$CONFIG_PATH' SEGRAG_API_BASE=http://127.0.0.1:8000 GRADIO_HOST=0.0.0.0 GRADIO_PORT=7860 HF_ENDPOINT='$HF_ENDPOINT'
  exec '$PYTHON_BIN' -m segrag.frontend.gradio_app
"

for _ in $(seq 1 30); do
  if curl -fsS --max-time 2 http://127.0.0.1:7860/ >/dev/null 2>&1; then
    break
  fi
  sleep 1
done
curl -fsSI --max-time 5 http://127.0.0.1:7860/ | head -n 1
screen -ls
