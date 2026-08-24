param(
    [int]$Epochs = 30,
    [string]$OutDir = "0325\runs\lower_face_audio_motion_v11_overfit"
)

$ErrorActionPreference = "Stop"
$env:PYTHONPATH = "$PWD\0325\src"
$clip = "AdamKinzinger0_0"

python -u -m lower_face_generator.train_audio_motion_v11 `
  --train-clips $clip `
  --val-clips $clip `
  --out-dir $OutDir `
  --epochs $Epochs `
  --batch-size 16 `
  --num-workers 0 `
  --model-dim 192 `
  --conv-layers 3 `
  --transformer-layers 3 `
  --attention-heads 6 `
  --rank-every 1

if ($LASTEXITCODE -ne 0) { throw "Audio-motion V1.1 overfit failed: $LASTEXITCODE" }
