#!/usr/bin/env bash
# Tear down the BenchRag walking-skeleton stack.

set -euo pipefail

cd "$(dirname "$0")/.."

for pidfile in .runtime/api.pid .runtime/web.pid; do
  if [[ -f "$pidfile" ]]; then
    pid=$(cat "$pidfile" || true)
    if [[ -n "${pid:-}" ]] && kill -0 "$pid" 2>/dev/null; then
      echo "stopping pid $pid ($pidfile)"
      kill "$pid" || true
    fi
    rm -f "$pidfile"
  fi
done

echo "docker compose down"
docker compose down
