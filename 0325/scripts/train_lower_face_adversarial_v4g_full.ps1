param(
    [int]$Epochs = 2,
    [int]$SamplesPerBlock = 10000,
    [int]$ValSamplesPerIdentity = 12,
    [int]$BatchSize = 4,
    [int]$NumWorkers = 2,
    [string]$ResumeCheckpoint = "0325\runs\lower_face_adversarial_v4g_epoch1_selected\checkpoint_best.pth",
    [string]$OutputDir = "0325\runs\lower_face_adversarial_v4g_full"
)

$ErrorActionPreference = "Stop"
$repo = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path
Set-Location $repo
$env:PYTHONPATH = "$repo\0325\src"
$env:PYTORCH_CUDA_ALLOC_CONF = "max_split_size_mb:128"

python 0325\scripts\train_lower_face_adversarial_v4g.py `
    --split 0325\runs\lower_face_generator_v2_m8_full\split.json `
    --resume $ResumeCheckpoint `
    --epochs $Epochs `
    --samples-per-epoch $SamplesPerBlock `
    --val-samples-per-identity $ValSamplesPerIdentity `
    --batch-size $BatchSize `
    --num-workers $NumWorkers `
    --output-dir $OutputDir

if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
