#!/usr/bin/env bash
# Unified entry point for the IR2026 coursework solution.
# Usage: bash run.sh [dev|test] [output_dir]
set -euo pipefail
cd "$(dirname "$0")"

SPLIT="${1:-test}"
OUT="${2:-output/${SPLIT}_final}"
PYTHON="${PYTHON:-python3}"

echo "[1/4] Build retrieval indexes if needed"
if [ ! -f index/fts5_norm.db ]; then
  "$PYTHON" scripts/build_index.py --corpus corpus --output index/fts5_norm.db --normalize
fi
if [ ! -f index/fts5_content.db ]; then
  "$PYTHON" scripts/build_index.py --corpus corpus --output index/fts5_content.db \
    --normalize --drop-stopwords
fi

echo "[2/4] Run all $SPLIT questions"
if [ -e "$OUT" ] && [ -n "$(ls -A "$OUT" 2>/dev/null || true)" ]; then
  echo "Output directory is not empty: $OUT" >&2
  echo "Choose a fresh directory, e.g. bash run.sh $SPLIT output/${SPLIT}_repro" >&2
  exit 2
fi
"$PYTHON" run.py --split "$SPLIT" --agent agent.solution \
  --method-type retrieval --method-label mq-phrase-listwise-hop-v1 \
  --output "$OUT"

echo "[3/4] Validate results, traces, citations and budgets"
if [ "$SPLIT" = "test" ]; then
  "$PYTHON" check_results.py --split test --run-dir "$OUT" --submission
else
  "$PYTHON" check_results.py --split "$SPLIT" --run-dir "$OUT" --submission
  echo "[4/4] Evaluate with labels"
  "$PYTHON" evaluate.py --split "$SPLIT" --run-dir "$OUT"
fi

echo "Done. Results: $OUT"
