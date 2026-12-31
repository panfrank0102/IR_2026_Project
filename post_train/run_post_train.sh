#!/usr/bin/env bash
# End-to-end GPU-server workflow for IR2026 small-model post-training (trajectory distillation + LoRA SFT).
#
# Strict compliance:
# - Teacher trajectories are collected ONLY on datas/train.jsonl (100 queries).
# - Quality filtering uses ONLY datas/train_labels.jsonl.
# - Dev split (50 queries) is used strictly for Before vs. After evaluation & checkpoint selection.
# - Test split is never used for training, filtering, or tuning.
#
# Usage:
#   # Run a single stage or all stages:
#   STAGE=collect  bash post_train/run_post_train.sh
#   STAGE=filter   bash post_train/run_post_train.sh
#   STAGE=eval_before bash post_train/run_post_train.sh
#   STAGE=train    bash post_train/run_post_train.sh
#   STAGE=eval_after  bash post_train/run_post_train.sh
#   STAGE=compare  bash post_train/run_post_train.sh
#
set -euo pipefail
cd "$(dirname "$0")/.."

PY="${PYTHON:-python3}"
STAGE="${STAGE:-all}"

# --- Configurable endpoints and models ---
TEACHER_BASE_URL="${TEACHER_BASE_URL:-http://127.0.0.1:8130/v1}"
TEACHER_MODEL="${TEACHER_MODEL:-Qwen/Qwen3-30B-A3B-Instruct-2507-FP8}"
TEACHER_API_KEY="${TEACHER_API_KEY:-EMPTY}"

STUDENT_BASE_URL="${STUDENT_BASE_URL:-http://127.0.0.1:8131/v1}"
STUDENT_BASE_MODEL="${STUDENT_BASE_MODEL:-Qwen/Qwen3-4B-Instruct-2507}"
STUDENT_LORA_NAME="${STUDENT_LORA_NAME:-qwen3-4b-ir-lora}"
STUDENT_API_KEY="${STUDENT_API_KEY:-EMPTY}"

ROLLOUTS="${ROLLOUTS:-4}"
TEMP="${TEMP:-0.6}"
WORKERS="${WORKERS:-4}"

ensure_indexes() {
  if [ ! -f index/fts5_norm.db ]; then
    "$PY" scripts/build_index.py --corpus corpus --output index/fts5_norm.db --normalize
  fi
  if [ ! -f index/fts5_content.db ]; then
    "$PY" scripts/build_index.py --corpus corpus --output index/fts5_content.db --normalize --drop-stopwords
  fi
}

stage_collect() {
  ensure_indexes
  echo "[stage:collect] Collecting ${ROLLOUTS} rollouts/question on train (100 questions)..."
  "$PY" post_train/collect_trajectories.py \
    --split train \
    --base-url "$TEACHER_BASE_URL" \
    --model "$TEACHER_MODEL" \
    --api-key "$TEACHER_API_KEY" \
    --rollouts "$ROLLOUTS" \
    --temperature "$TEMP" \
    --workers "$WORKERS" \
    --output-dir post_train/data/raw_trajectories \
    --trace-dir post_train/data/raw_traces
}

stage_filter() {
  echo "[stage:filter] Filtering trajectories with datas/train_labels.jsonl..."
  "$PY" post_train/filter_trajectories.py \
    --raw-dir post_train/data/raw_trajectories \
    --out-dir post_train/data/filtered \
    --labels datas/train_labels.jsonl \
    --min-hit-k 5 \
    --answer-match contains \
    --max-tool-calls 18 \
    --max-per-question 2
}

stage_eval_before() {
  ensure_indexes
  echo "[stage:eval_before] Evaluating BASE student model (${STUDENT_BASE_MODEL}) on dev..."
  rm -rf output/dev_student_before post_train/data/dev_before_trajs
  IR_AGENT_BASE_URL="$STUDENT_BASE_URL" \
  IR_AGENT_MODEL="$STUDENT_BASE_MODEL" \
  IR_AGENT_API_KEY="$STUDENT_API_KEY" \
  IR_AGENT_DUMP_TRAJ_DIR="post_train/data/dev_before_trajs" \
  "$PY" run.py --split dev --agent agent.agent_solution \
    --method-type agent --method-label qwen3-4b-before-v1 \
    --model-label "$STUDENT_BASE_MODEL" --output output/dev_student_before
  "$PY" check_results.py --split dev --run-dir output/dev_student_before --submission
  "$PY" evaluate.py --split dev --run-dir output/dev_student_before
}

stage_train() {
  echo "[stage:train] Running LoRA SFT with assistant-only loss masking..."
  "$PY" post_train/train_lora.py --config post_train/configs/qwen3_4b_lora.json
}

stage_eval_after() {
  ensure_indexes
  echo "[stage:eval_after] Evaluating LoRA-tuned student model (${STUDENT_LORA_NAME}) on dev..."
  echo "  Make sure vLLM is serving base model with:"
  echo "    --enable-lora --lora-modules ${STUDENT_LORA_NAME}=post_train/checkpoints/qwen3-4b-ir-lora"
  rm -rf output/dev_student_after post_train/data/dev_after_trajs
  IR_AGENT_BASE_URL="$STUDENT_BASE_URL" \
  IR_AGENT_MODEL="$STUDENT_LORA_NAME" \
  IR_AGENT_API_KEY="$STUDENT_API_KEY" \
  IR_AGENT_DUMP_TRAJ_DIR="post_train/data/dev_after_trajs" \
  "$PY" run.py --split dev --agent agent.agent_solution \
    --method-type agent --method-label qwen3-4b-lora-after-v1 \
    --model-label "${STUDENT_BASE_MODEL}+lora(${STUDENT_LORA_NAME})" --output output/dev_student_after
  "$PY" check_results.py --split dev --run-dir output/dev_student_after --submission
  "$PY" evaluate.py --split dev --run-dir output/dev_student_after
}

stage_compare() {
  echo "[stage:compare] Generating Before vs. After comparison report..."
  "$PY" post_train/eval_compare.py \
    --split dev \
    --before-dir output/dev_student_before \
    --after-dir output/dev_student_after \
    --before-traj-dir post_train/data/dev_before_trajs \
    --after-traj-dir post_train/data/dev_after_trajs \
    --before-label "Qwen3-4B 训练前" \
    --after-label "Qwen3-4B + LoRA 训练后" \
    --out-dir post_train/reports/qwen3_4b_compare
}

case "$STAGE" in
  collect)     stage_collect ;;
  filter)      stage_filter ;;
  eval_before) stage_eval_before ;;
  train)       stage_train ;;
  eval_after)  stage_eval_after ;;
  compare)     stage_compare ;;
  all)
    stage_collect
    stage_filter
    stage_eval_before
    stage_train
    echo "[all] Training complete. Start vLLM with --enable-lora, then run:"
    echo "  STAGE=eval_after bash post_train/run_post_train.sh"
    echo "  STAGE=compare    bash post_train/run_post_train.sh"
    ;;
  *)
    echo "Unknown STAGE=$STAGE (expected: collect|filter|eval_before|train|eval_after|compare|all)" >&2
    exit 1
    ;;
esac
