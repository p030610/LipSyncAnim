#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

export PYTHONPATH=src

if [[ -z "${PYTHON_BIN:-}" ]]; then
  if [[ -x ".venv/bin/python" ]]; then
    PYTHON_BIN=".venv/bin/python"
  else
    PYTHON_BIN="python3"
  fi
fi

OUTPUT_ROOT="${LIPSYNC_OUTPUT_ROOT:-runs/a5_teeth_smooth_ablation}"
SCENARIOS="${SCENARIOS:-a0_baseline_ctx5,a5_arch_only,a5_scalar_reg_only,a5_scalar_only}"

export LIPSYNC_OUTPUT_ROOT="$OUTPUT_ROOT"
export SCENARIOS

bash scripts/run_stage1_ablations.sh

"$PYTHON_BIN" -m stage1_0319.evaluate_ablation_teeth \
  --run-root "$OUTPUT_ROOT" \
  --scenarios a0_baseline_ctx5 a5_arch_only a5_scalar_reg_only a5_scalar_only \
  --output "$OUTPUT_ROOT/a5_teeth_smooth_ablation_report.csv"
