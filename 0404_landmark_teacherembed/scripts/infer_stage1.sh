#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
PYTHONPATH=src python -m stage1_0319.infer \
  --checkpoint 0319/runs/stage1_base/best.pt \
  --config 0319/configs/stage1_base.yaml \
  --audio data/processed/features_layer6/P3_16khz/P3_88_c.npy \
  --output-dir 0319/outputs/inference
