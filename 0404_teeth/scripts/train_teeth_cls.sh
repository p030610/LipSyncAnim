#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
PYTHONPATH=src python -m teeth_0404.train_teeth_cls \
  --config configs/teeth_cls.yaml \
  --epochs 100
