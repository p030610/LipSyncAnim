#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
PYTHONPATH=src python -m stage1_0319.train \
  --config configs/stage1_base.yaml \
  --epochs 200
