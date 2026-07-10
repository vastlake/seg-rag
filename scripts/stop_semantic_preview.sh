#!/usr/bin/env bash
# Stop only the isolated semantic-retrieval preview sessions.
set -euo pipefail

API_SESSION="${SEGRAG_PREVIEW_API_SESSION:-segrag-semantic-api}"
UI_SESSION="${SEGRAG_PREVIEW_UI_SESSION:-segrag-semantic-ui}"

for session in "$API_SESSION" "$UI_SESSION"; do
  if screen -ls 2>/dev/null | grep -q "\.${session}"; then
    screen -S "$session" -X quit
    echo "Stopped $session"
  fi
done
