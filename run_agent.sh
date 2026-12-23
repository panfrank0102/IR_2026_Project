#!/usr/bin/env bash
# Unified entry point for the Qwen3-30B agent retrieval method.
# Requires a running local vLLM OpenAI-compatible server (see README / report).
# Usage: bash run_agent.sh [dev|test] [output_dir]
set -euo pipefail
cd "$(dirname "$0")"

SPLIT="${1:-test}"
OUT="${2:-output/${SPLIT}_agent_final}"
PYTHON="${PYTHON:-python3}"
MODEL="${IR_AGENT_MODEL:-Qwen/Qwen3-30B-A3B-Instruct-2507-FP8}"
BASE_URL="${IR_AGENT_BASE_URL:-http://127.0.0.1:8130/v1}"

echo "[1/4] Build retrieval indexes if needed"
if [ ! -f index/fts5_norm.db ]; then
  "$PYTHON" scripts/build_index.py --corpus corpus --output index/fts5_norm.db --normalize
fi
if [ ! -f index/fts5_content.db ]; then
  "$PYTHON" scripts/build_index.py --corpus corpus --output index/fts5_content.db \
    --normalize --drop-stopwords
fi

echo "[2/4] Run agent on all $SPLIT questions (model=$MODEL, base_url=$BASE_URL)"
if [ -e "$OUT" ] && [ -n "$(ls -A "$OUT" 2>/dev/null || true)" ]; then
  echo "Output directory is not empty: $OUT" >&2
  echo "Choose a fresh directory, e.g. bash run_agent.sh $SPLIT output/${SPLIT}_agent_repro" >&2
  exit 2
fi
"$PYTHON" run.py --split "$SPLIT" --agent agent.agent_solution \
  --method-type agent --method-label qwen3-30b-agent-v1 \
  --model-label "$MODEL" --output "$OUT"

echo "[3/4] Validate results, traces, citations and budgets"
if [ "$SPLIT" = "test" ]; then
  "$PYTHON" check_results.py --split test --run-dir "$OUT" --submission
else
  "$PYTHON" check_results.py --split "$SPLIT" --run-dir "$OUT" --submission
  echo "[4/4] Evaluate with labels"
  "$PYTHON" evaluate.py --split "$SPLIT" --run-dir "$OUT"
fi

echo "Done. Results: $OUT"
