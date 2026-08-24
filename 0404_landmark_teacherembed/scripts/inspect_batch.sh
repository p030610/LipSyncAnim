#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
PYTHONPATH=src python -m stage1_0319.inspect_batch --config configs/stage1_base.yaml
