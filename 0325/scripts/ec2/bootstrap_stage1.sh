#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/../.."

PYTHON_BIN="${PYTHON_BIN:-python3}"
INSTALL_TORCH="${INSTALL_TORCH:-0}"
TORCH_INDEX_URL="${TORCH_INDEX_URL:-https://download.pytorch.org/whl/cu124}"

sudo apt-get update
sudo apt-get install -y git git-lfs rsync tmux unzip ffmpeg libglib2.0-0 libgl1

"$PYTHON_BIN" -m pip install --upgrade pip
"$PYTHON_BIN" -m pip install -r requirements-stage1.txt

if ! "$PYTHON_BIN" - <<'PY'
import torch
print("torch", torch.__version__, "cuda_available", torch.cuda.is_available())
raise SystemExit(0 if torch.cuda.is_available() else 1)
PY
then
  if [[ "$INSTALL_TORCH" == "1" ]]; then
    "$PYTHON_BIN" -m pip install torch torchvision torchaudio --index-url "$TORCH_INDEX_URL"
  else
    cat <<'MSG'
PyTorch CUDA is not available in this Python environment.
On an AWS Deep Learning AMI, activate the PyTorch environment or set PYTHON_BIN to that Python.
If you intentionally want pip to install PyTorch, rerun with INSTALL_TORCH=1.
MSG
  fi
fi

echo "Bootstrap complete. Run scripts/ec2/preflight_stage1.py next."
