#!/usr/bin/env bash
# Start an isolated semantic-retrieval preview without touching 8000/7860.
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VENV_DIR="${SEGRAG_VENV:-$ROOT_DIR/.venv}"
CONFIG_PATH="${SEGRAG_CONFIG:-$ROOT_DIR/configs/gpu.yaml}"
DATA_DIR="${SEGRAG_DATA_DIR:-$ROOT_DIR/data-semantic-preview}"
API_SESSION="${SEGRAG_PREVIEW_API_SESSION:-segrag-semantic-api}"
UI_SESSION="${SEGRAG_PREVIEW_UI_SESSION:-segrag-semantic-ui}"
HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"

test -x "$VENV_DIR/bin/python" || { echo "Missing virtualenv: $VENV_DIR" >&2; exit 1; }
test -f "$CONFIG_PATH" || { echo "Missing config: $CONFIG_PATH" >&2; exit 1; }
command -v screen >/dev/null || { echo "screen is required" >&2; exit 1; }

find_free_port() {
  "$VENV_DIR/bin/python" - "$1" <<'PY'
import socket
import sys

start = int(sys.argv[1])
for port in range(start, start + 100):
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            sock.bind(("127.0.0.1", port))
        except OSError:
            continue
        print(port)
        raise SystemExit(0)
raise SystemExit("No free port found")
PY
}

API_PORT="${SEGRAG_PREVIEW_API_PORT:-$(find_free_port 8001)}"
GRADIO_PORT="${SEGRAG_PREVIEW_GRADIO_PORT:-$(find_free_port 7861)}"

if screen -ls 2>/dev/null | grep -q "\.${API_SESSION}" || screen -ls 2>/dev/null | grep -q "\.${UI_SESSION}"; then
  echo "Preview sessions already exist. Stop them with scripts/stop_semantic_preview.sh." >&2
  exit 1
fi

mkdir -p "$DATA_DIR/logs"
API_LOG="$DATA_DIR/logs/api.log"
UI_LOG="$DATA_DIR/logs/gradio.log"

screen -dmS "$API_SESSION" bash -lc "cd '$ROOT_DIR' && source '$VENV_DIR/bin/activate' && export SEGRAG_CONFIG='$CONFIG_PATH' SEGRAG_DATA_DIR='$DATA_DIR' SEGRAG_STRICT_MODELS=1 HF_ENDPOINT='$HF_ENDPOINT' && exec uvicorn segrag.main:app --host 127.0.0.1 --port '$API_PORT' --log-level info >> '$API_LOG' 2>&1"
screen -dmS "$UI_SESSION" bash -lc "cd '$ROOT_DIR' && source '$VENV_DIR/bin/activate' && export SEGRAG_CONFIG='$CONFIG_PATH' SEGRAG_DATA_DIR='$DATA_DIR' SEGRAG_API_BASE='http://127.0.0.1:$API_PORT' GRADIO_HOST=127.0.0.1 GRADIO_PORT='$GRADIO_PORT' HF_ENDPOINT='$HF_ENDPOINT' && exec python -m segrag.frontend.gradio_app >> '$UI_LOG' 2>&1"

cat <<EOF
Semantic preview started.
  API:    http://127.0.0.1:$API_PORT
  Gradio: http://127.0.0.1:$GRADIO_PORT
  Data:   $DATA_DIR
  Logs:   $API_LOG and $UI_LOG

From your workstation:
  ssh -p 32843 -N -L $GRADIO_PORT:127.0.0.1:$GRADIO_PORT -L $API_PORT:127.0.0.1:$API_PORT root@connect.bjb1.seetacloud.com
Then open http://127.0.0.1:$GRADIO_PORT
EOF
