#!/usr/bin/env bash
# Start the BenchRag walking-skeleton stack:
#   - docker compose: qdrant + ollama
#   - ollama pull the configured model if not already present
#   - FastAPI on :$BENCHRAG_API_PORT via uv (background, log -> .runtime/api.log)
#   - Vite dev server on :$BENCHRAG_WEB_PORT via npm (background, log -> .runtime/web.log)
#
# Ports default to those in benchrag/settings.py. Override via BENCHRAG_*
# env vars (read by the Python settings + the bash + docker-compose +
# vite.config.ts so a single env var flows everywhere).
#
# Stop with scripts/stop.sh.

set -euo pipefail

cd "$(dirname "$0")/.."
mkdir -p .runtime

API_PORT="${BENCHRAG_API_PORT:-8000}"
WEB_PORT="${BENCHRAG_WEB_PORT:-5173}"
QDRANT_PORT="${BENCHRAG_QDRANT_PORT:-6333}"
OLLAMA_PORT="${BENCHRAG_OLLAMA_PORT:-11434}"
MODEL="${BENCHRAG_OLLAMA_MODEL:-qwen2.5:7b-instruct}"

echo "[1/4] docker compose up -d qdrant ollama"
BENCHRAG_QDRANT_PORT="$QDRANT_PORT" BENCHRAG_OLLAMA_PORT="$OLLAMA_PORT" \
  docker compose up -d qdrant ollama

echo "[2/4] waiting for ollama to be ready"
for _ in $(seq 1 30); do
  if curl -fsS "http://localhost:$OLLAMA_PORT/api/tags" >/dev/null 2>&1; then
    break
  fi
  sleep 1
done

echo "[3/4] ensuring $MODEL is pulled"
if ! docker exec benchrag-ollama ollama list 2>/dev/null | awk '{print $1}' | grep -qx "$MODEL"; then
  docker exec benchrag-ollama ollama pull "$MODEL"
else
  echo "      $MODEL already present"
fi

echo "[4/4] starting FastAPI on :$API_PORT and Vite on :$WEB_PORT (logs in .runtime/)"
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

echo
echo "API:     http://localhost:$API_PORT  (logs: .runtime/api.log)"
echo "Web UI:  http://localhost:$WEB_PORT  (logs: .runtime/web.log)"
echo "Stop with: scripts/stop.sh"
