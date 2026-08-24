param(
    [string]$OutDir = "0325\runs\lower_face_audio_motion_v11_smoke"
)

$ErrorActionPreference = "Stop"
$env:PYTHONPATH = "$PWD\0325\src"

python -u -m lower_face_generator.train_audio_motion_v11 `
  --out-dir $OutDir `
  --epochs 1 `
  --batch-size 4 `
  --num-workers 0 `
  --model-dim 64 `
  --conv-layers 2 `
  --transformer-layers 2 `
  --attention-heads 4 `
  --max-train-batches 5 `
  --max-val-batches 3 `
  --rank-every 1

if ($LASTEXITCODE -ne 0) { throw "Audio-motion V1.1 smoke failed: $LASTEXITCODE" }
