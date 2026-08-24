param(
    [int]$Epochs = 3,
    [int]$SamplesPerEpoch = 3000,
    [int]$ValSamplesPerIdentity = 12,
    [int]$BatchSize = 2,
    [int]$NumWorkers = 2,
    [int]$BaseChannels = 24,
    [string]$OutputDir = "0325\runs\lower_face_texture_v4b_mixed50",
    [string]$Resume = ""
)

$ErrorActionPreference = "Stop"
$repo = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path
Set-Location $repo
$env:PYTHONPATH = "$repo\0325\src"
$env:PYTORCH_CUDA_ALLOC_CONF = "max_split_size_mb:128"

$arguments = @(
    "0325\scripts\train_lower_face_texture_v4b.py",
    "--epochs", $Epochs,
    "--samples-per-epoch", $SamplesPerEpoch,
    "--val-samples-per-identity", $ValSamplesPerIdentity,
    "--batch-size", $BatchSize,
    "--num-workers", $NumWorkers,
    "--base-channels", $BaseChannels,
    "--output-dir", $OutputDir
)
if ($Resume) { $arguments += @("--resume", $Resume) }

python @arguments

if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
