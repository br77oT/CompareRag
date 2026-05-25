#!/usr/bin/env bash
# Start the BenchRag walking-skeleton stack:
#   - docker compose: qdrant + ollama
#   - ollama pull qwen2.5:7b-instruct if not already present
#   - FastAPI on :8000 via uv (background, log -> .runtime/api.log)
#   - Vite dev server on :5173 via npm (background, log -> .runtime/web.log)
#
# Stop with scripts/stop.sh.

set -euo pipefail

cd "$(dirname "$0")/.."
mkdir -p .runtime

MODEL="${BENCHRAG_OLLAMA_MODEL:-qwen2.5:7b-instruct}"

echo "[1/4] docker compose up -d qdrant ollama"
docker compose up -d qdrant ollama

echo "[2/4] waiting for ollama to be ready"
for _ in $(seq 1 30); do
  if curl -fsS http://localhost:11434/api/tags >/dev/null 2>&1; then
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

echo "[4/4] starting FastAPI + Vite (logs in .runtime/)"
nohup uv run uvicorn benchrag.main:app --reload --host 0.0.0.0 --port 8000 \
  >.runtime/api.log 2>&1 &
echo $! >.runtime/api.pid

(
  cd web
  nohup npm run dev -- --host 0.0.0.0 --port 5173 \
    >../.runtime/web.log 2>&1 &
  echo $! >../.runtime/web.pid
)

echo
echo "API:     http://localhost:8000  (logs: .runtime/api.log)"
echo "Web UI:  http://localhost:5173  (logs: .runtime/web.log)"
echo "Stop with: scripts/stop.sh"
