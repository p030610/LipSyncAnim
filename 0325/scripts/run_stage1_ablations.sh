#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
export PYTHONPATH=src

PYTHON_BIN="${PYTHON_BIN:-python}"
EPOCHS="${EPOCHS:-}"
MAX_TRAIN_BATCHES="${MAX_TRAIN_BATCHES:-}"
MAX_VAL_BATCHES="${MAX_VAL_BATCHES:-}"
VAL_RATIO="${VAL_RATIO:-0.1}"

scenarios=(
  a0_baseline_ctx5
  a1_tail_rounded
  a2_multi_window
  a3_speed_aware
  a4_tail_rounded_speed_aware
  a5_explicit_teeth
  a6_rounded_latent_disentangle
)

for scenario in "${scenarios[@]}"; do
  echo "=== Running ${scenario} ==="
  args=(-m stage1_0319.train --config "configs/ablations/${scenario}.yaml" --val-ratio "$VAL_RATIO")
  if [[ -n "$EPOCHS" ]]; then
    args+=(--epochs "$EPOCHS")
  fi
  if [[ -n "$MAX_TRAIN_BATCHES" ]]; then
    args+=(--max-train-batches "$MAX_TRAIN_BATCHES")
  fi
  if [[ -n "$MAX_VAL_BATCHES" ]]; then
    args+=(--max-val-batches "$MAX_VAL_BATCHES")
  fi
  "$PYTHON_BIN" "${args[@]}"
done
