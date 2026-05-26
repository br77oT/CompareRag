#!/usr/bin/env bash
# Seed a demo dataset against a running BenchRag API so a cold visitor
# (recruiter / reviewer) lands on the Datasets page and sees real content
# instead of an empty list.
#
# Steps:
#   1. Create the "DPR Paper" dataset pointing at evals/data/papers/
#   2. Ingest 2004.04906_dpr.pdf with default pipeline (docling + structure
#      chunker + bge-small + local qdrant)
#   3. Run one canned question through the pipeline so a Trace row exists
#      and the LLM is warm
#
# Idempotent: re-running detects the existing "DPR Paper" dataset and exits.
#
# Usage:
#   scripts/seed-demo.sh                       # uses :8000 (settings.py default)
#   BENCHRAG_API_PORT=8022 scripts/seed-demo.sh  # for scripts/start-dev-show-ui.sh

set -euo pipefail

cd "$(dirname "$0")/.."

API_PORT="${BENCHRAG_API_PORT:-8000}"
API="http://localhost:$API_PORT"

PDF_REL="evals/data/papers/2004.04906_dpr.pdf"
PDF="$(realpath "$PDF_REL")"
CORPUS="$(dirname "$PDF")"
DATASET_NAME="DPR Paper"
QUESTION="What is dense passage retrieval and how does it differ from BM25?"

if [[ ! -f "$PDF" ]]; then
  echo "ERROR: PDF not found at $PDF" >&2
  exit 1
fi

echo "[1/4] waiting for API on $API"
for _ in $(seq 1 30); do
  curl -fsS "$API/healthz" >/dev/null 2>&1 && break
  sleep 1
done
if ! curl -fsS "$API/healthz" >/dev/null 2>&1; then
  echo "ERROR: API not reachable on $API. Start it first (scripts/start.sh or scripts/start-dev-show-ui.sh)." >&2
  exit 1
fi

echo "[2/4] checking for existing '$DATASET_NAME' dataset"
existing_id=$(curl -fsS "$API/datasets" | python3 -c "
import json, sys
for d in json.load(sys.stdin):
    if d['name'] == '$DATASET_NAME':
        print(d['id']); break
")
if [[ -n "$existing_id" ]]; then
  echo "      already seeded as dataset id=$existing_id — nothing to do"
  echo "      (delete it first if you want a fresh seed)"
  exit 0
fi

echo "[2/4] creating dataset '$DATASET_NAME' (corpus=$CORPUS)"
dataset_id=$(curl -fsS -X POST "$API/datasets" \
  -H 'Content-Type: application/json' \
  -d "$(python3 -c "import json;print(json.dumps({'name':'$DATASET_NAME','corpus_path':'$CORPUS'}))")" \
  | python3 -c 'import sys,json;print(json.load(sys.stdin)["id"])')
echo "      dataset_id=$dataset_id"

echo "[3/4] ingesting $PDF_REL (this can take 1–2 min)"
ingest=$(curl -fsS -X POST "$API/datasets/$dataset_id/ingest" \
  -H 'Content-Type: application/json' \
  -d "$(python3 -c "import json;print(json.dumps({'path':'$PDF'}))")" \
  --max-time 600)
echo "      $(echo "$ingest" | python3 -c 'import sys,json
d = json.load(sys.stdin)
print("chunks={}  collection={}  cached={}".format(d["chunks_ingested"], d["collection"], d["cached"]))')"

echo "[4/4] running canned query to warm the LLM + create a trace"
query=$(curl -fsS -X POST "$API/datasets/$dataset_id/query" \
  -H 'Content-Type: application/json' \
  -d "$(python3 -c "import json;print(json.dumps({'question':'$QUESTION'}))")" \
  --max-time 600)
trace_id=$(echo "$query" | python3 -c 'import sys,json;print(json.load(sys.stdin)["trace_id"])')
echo "      trace_id=$trace_id"

WEB_PORT="${BENCHRAG_WEB_PORT:-5173}"
echo
echo "Seeded. Visit http://localhost:$WEB_PORT/ — Datasets page shows '$DATASET_NAME'."
echo "Sample question already run: \"$QUESTION\" (trace #$trace_id)."
