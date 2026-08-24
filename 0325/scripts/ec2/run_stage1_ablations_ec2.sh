#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/../.."
export PYTHONPATH="$PWD/src"

PYTHON_BIN="${PYTHON_BIN:-python3}"
DATA_ROOT="${LIPSYNC_DATA_ROOT:-/data/lipsync/processed}"
AUDIO_ROOT="${LIPSYNC_AUDIO_ROOT:-$DATA_ROOT/features_layer6}"
LANDMARK_ROOT="${LIPSYNC_LANDMARK_ROOT:-$DATA_ROOT/frontalized_facial81_with_only_trainsets}"
LABEL_PATH="${LIPSYNC_LABEL_PATH:-$DATA_ROOT/moco_landmark_out_teeth_overfit_k_64_with_only_trainsets/final_all_labels.npy}"
OUTPUT_ROOT="${LIPSYNC_OUTPUT_ROOT:-$PWD/runs/ec2_ablations}"
VAL_RATIO="${VAL_RATIO:-0.1}"

if [[ -n "${SCENARIOS:-}" ]]; then
  IFS=',' read -r -a scenarios <<< "$SCENARIOS"
else
  scenarios=(
    a0_baseline_ctx5
    a1_tail_rounded
    a2_multi_window
    a3_speed_aware
    a4_tail_rounded_speed_aware
    a5_explicit_teeth
    a6_rounded_latent_disentangle
  )
fi

mkdir -p "$OUTPUT_ROOT"

for scenario in "${scenarios[@]}"; do
  config="configs/ablations/${scenario}.yaml"
  output_dir="$OUTPUT_ROOT/$scenario"
  echo "=== Running ${scenario} ==="
  args=(
    -m stage1_0319.train
    --config "$config"
    --audio-root "$AUDIO_ROOT"
    --landmark-root "$LANDMARK_ROOT"
    --label-path "$LABEL_PATH"
    --output-dir "$output_dir"
    --val-ratio "$VAL_RATIO"
  )
  if [[ -n "${EPOCHS:-}" ]]; then
    args+=(--epochs "$EPOCHS")
  fi
  if [[ -n "${MAX_TRAIN_BATCHES:-}" ]]; then
    args+=(--max-train-batches "$MAX_TRAIN_BATCHES")
  fi
  if [[ -n "${MAX_VAL_BATCHES:-}" ]]; then
    args+=(--max-val-batches "$MAX_VAL_BATCHES")
  fi
  "$PYTHON_BIN" "${args[@]}"
done
