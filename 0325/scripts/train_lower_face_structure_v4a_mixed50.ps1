param(
    [int]$Epochs = 5,
    [int]$SamplesPerEpoch = 5000,
    [int]$BatchSize = 8,
    [int]$NumWorkers = 2,
    [string]$OutputDir = "0325\runs\lower_face_structure_v4a_mixed50"
)

$ErrorActionPreference = "Stop"
$repo = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path
Set-Location $repo
$env:PYTHONPATH = "$repo\0325\src"
$env:PYTORCH_CUDA_ALLOC_CONF = "max_split_size_mb:128"

python 0325\scripts\train_lower_face_structure_v4a_mixed50.py `
    --epochs $Epochs `
    --samples-per-epoch $SamplesPerEpoch `
    --batch-size $BatchSize `
    --num-workers $NumWorkers `
    --output-dir $OutputDir

if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
