#!/bin/bash
# AgentX at concurrency 1 against the server from serve.sh (run where the server's PORT is reachable).
#
#   pip install agentx-harness==1.0.12
#   TOKENIZER=/path/to/Kimi-K3.1-Pro DURATION=900 bash agentx.sh
#
# DURATION: 900 (the 15-minute window) or 3600. The harness needs --unsafe-override below 900 s.
set -euo pipefail

URL=${URL:-http://127.0.0.1:30000}
TOKENIZER=${TOKENIZER:?set TOKENIZER to the model directory (its tokenizer files)}
DURATION=${DURATION:-900}
OUT=${OUT:-agentx-c1-${DURATION}s-$(date -u +%Y%m%dT%H%MZ)}
MODEL_ID=$(curl -sf "$URL/v1/models" | python3 -c 'import json, sys; print(json.load(sys.stdin)["data"][0]["id"])')

# Start from an empty prefix cache.
curl -sf -X POST "$URL/flush_cache" -o /dev/null

mkdir -p "$OUT"
agentx profile \
  --url "$URL" --endpoint /v1/chat/completions \
  --model "$MODEL_ID" --tokenizer "$TOKENIZER" --tokenizer-trust-remote-code \
  --concurrency 1 --benchmark-duration "$DURATION" \
  --random-seed 42 --failed-request-threshold 0.10 \
  --public-dataset semianalysis_cc_traces_weka_062126 \
  --server-metrics "$URL/metrics" \
  --output-artifact-dir "$OUT/aiperf_artifacts"

python3 "$(dirname "$0")/p90.py" "$OUT/aiperf_artifacts/profile_export.jsonl"
