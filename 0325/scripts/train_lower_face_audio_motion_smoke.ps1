param(
    [int]$Epochs = 1,
    [int]$BatchSize = 4,
    [int]$MaxTrainBatches = 5,
    [int]$MaxValBatches = 3,
    [string]$OutDir = "0325\runs\lower_face_audio_motion_v1_smoke"
)

$ErrorActionPreference = "Stop"
$env:PYTHONPATH = "$PWD\0325\src"

python -u -m lower_face_generator.train_audio_motion `
  --out-dir $OutDir `
  --epochs $Epochs `
  --batch-size $BatchSize `
  --num-workers 0 `
  --model-dim 128 `
  --conv-layers 2 `
  --transformer-layers 2 `
  --attention-heads 4 `
  --max-train-batches $MaxTrainBatches `
  --max-val-batches $MaxValBatches `
  --rank-every 1

if ($LASTEXITCODE -ne 0) { throw "Audio-motion smoke training failed: $LASTEXITCODE" }
