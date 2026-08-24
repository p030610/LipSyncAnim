param(
  [string]$ClipId = "DeanHeller_0",
  [string]$OutputDir = "0325\runs\lower_face_texture_v5_overfit_deanheller",
  [int]$Epochs = 30,
  [int]$SamplesPerEpoch = 512,
  [int]$BatchSize = 4,
  [int]$NumWorkers = 2,
  [int]$BaseChannels = 32
)

$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
Set-Location $ProjectRoot
$env:PYTHONPATH = "$ProjectRoot\0325\src"
$env:PYTORCH_CUDA_ALLOC_CONF = "max_split_size_mb:128"

$Manifest = Join-Path $OutputDir "manifest.jsonl"
python -u 0325\scripts\prepare_lower_face_texture_v5_overfit.py `
  --clip-id $ClipId `
  --output $Manifest
if ($LASTEXITCODE -ne 0) { throw "V5.4 manifest preparation failed" }

python -u 0325\scripts\train_lower_face_texture_v5.py `
  --manifest $Manifest `
  --output-dir $OutputDir `
  --epochs $Epochs `
  --samples-per-epoch $SamplesPerEpoch `
  --val-samples-per-identity 16 `
  --batch-size $BatchSize `
  --num-workers $NumWorkers `
  --base-channels $BaseChannels `
  --learning-rate 0.0002 `
  --evaluate-before-training
if ($LASTEXITCODE -ne 0) { throw "V5.4 overfit training failed with exit code $LASTEXITCODE" }
