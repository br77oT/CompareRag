#!/usr/bin/env bash
# Dev variant of start.sh: runs the stack on +22 ports (8022 / 5195) so it
# doesn't collide with anything on :8000 / :5173, then opens the UI in
# the default browser.
#
# Idempotent: if something is already serving Qdrant or Ollama on the
# configured port (e.g. a native ``ollama.service`` daemon), the script
# reuses it instead of fighting for the port via docker compose.
#
# Stop with scripts/stop.sh.

set -euo pipefail

cd "$(dirname "$0")/.."
mkdir -p .runtime

API_PORT="${BENCHRAG_API_PORT:-8022}"
WEB_PORT="${BENCHRAG_WEB_PORT:-5195}"
QDRANT_PORT="${BENCHRAG_QDRANT_PORT:-6333}"
OLLAMA_PORT="${BENCHRAG_OLLAMA_PORT:-11434}"
MODEL="${BENCHRAG_OLLAMA_MODEL:-qwen2.5:7b-instruct}"

is_up() { curl -fsS --max-time 2 "$1" >/dev/null 2>&1; }

echo "[1/5] qdrant + ollama"
need_compose=()
if is_up "http://localhost:$QDRANT_PORT/"; then
  echo "      qdrant already reachable on :$QDRANT_PORT — reusing"
else
  need_compose+=(qdrant)
fi
if is_up "http://localhost:$OLLAMA_PORT/api/tags"; then
  echo "      ollama already reachable on :$OLLAMA_PORT — reusing"
else
  need_compose+=(ollama)
fi
if [[ ${#need_compose[@]} -gt 0 ]]; then
  BENCHRAG_QDRANT_PORT="$QDRANT_PORT" BENCHRAG_OLLAMA_PORT="$OLLAMA_PORT" \
    docker compose up -d "${need_compose[@]}"
fi

echo "[2/5] waiting for ollama to be ready"
for _ in $(seq 1 30); do
  is_up "http://localhost:$OLLAMA_PORT/api/tags" && break
  sleep 1
done

echo "[3/5] ensuring $MODEL is pulled"
if curl -fsS "http://localhost:$OLLAMA_PORT/api/tags" 2>/dev/null \
     | grep -q "\"name\":\"$MODEL\""; then
  echo "      $MODEL already present"
else
  echo "      pulling $MODEL via ollama HTTP API (this may take a while)"
  curl -fsS -X POST "http://localhost:$OLLAMA_PORT/api/pull" \
    -H 'Content-Type: application/json' \
    -d "{\"name\":\"$MODEL\",\"stream\":false}" >/dev/null
fi

echo "[4/5] starting FastAPI on :$API_PORT and Vite on :$WEB_PORT (logs in .runtime/)"
BENCHRAG_API_PORT="$API_PORT" BENCHRAG_WEB_PORT="$WEB_PORT" \
BENCHRAG_QDRANT_PORT="$QDRANT_PORT" BENCHRAG_OLLAMA_PORT="$OLLAMA_PORT" \
BENCHRAG_OLLAMA_MODEL="$MODEL" \
  nohup uv run uvicorn benchrag.main:app --reload --host 0.0.0.0 --port "$API_PORT" \
  >.runtime/api.log 2>&1 &
echo $! >.runtime/api.pid

(
  cd web
  VITE_PORT="$WEB_PORT" VITE_PROXY_TARGET="http://localhost:$API_PORT" \
    nohup npm run dev -- --host 0.0.0.0 --port "$WEB_PORT" \
    >../.runtime/web.log 2>&1 &
  echo $! >../.runtime/web.pid
)

echo "[5/5] waiting for FastAPI + Vite to be reachable"
api_ready=0
for _ in $(seq 1 30); do
  if is_up "http://localhost:$API_PORT/healthz"; then api_ready=1; break; fi
  sleep 1
done
web_ready=0
for _ in $(seq 1 60); do
  if is_up "http://localhost:$WEB_PORT/"; then web_ready=1; break; fi
  sleep 1
done

URL="http://localhost:$WEB_PORT"
echo
echo "API:     http://localhost:$API_PORT  (logs: .runtime/api.log)"
echo "Web UI:  $URL  (logs: .runtime/web.log)"
echo "Stop with: scripts/stop.sh"

if (( api_ready == 0 )); then
  echo "WARN: FastAPI did not respond on :$API_PORT — check .runtime/api.log"
fi
if (( web_ready == 0 )); then
  echo "WARN: Vite did not respond on :$WEB_PORT — check .runtime/web.log"
  exit 1
fi

if command -v xdg-open >/dev/null 2>&1; then
  xdg-open "$URL" >/dev/null 2>&1 &
elif command -v open >/dev/null 2>&1; then
  open "$URL" >/dev/null 2>&1 &
else
  echo "(no xdg-open/open found; open $URL manually)"
fi
