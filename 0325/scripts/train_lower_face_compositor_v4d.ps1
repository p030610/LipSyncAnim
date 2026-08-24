param(
    [int]$Epochs = 3,
    [int]$SamplesPerEpoch = 3000,
    [int]$ValSamplesPerIdentity = 12,
    [int]$BatchSize = 2,
    [int]$NumWorkers = 2,
    [string]$OutputDir = "0325\runs\lower_face_compositor_v4d_pilot",
    [string]$Resume = "",
    [switch]$EvalOnly
)

$ErrorActionPreference = "Stop"
$repo = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path
Set-Location $repo
$env:PYTHONPATH = "$repo\0325\src"
$env:PYTORCH_CUDA_ALLOC_CONF = "max_split_size_mb:128"
$arguments = @(
    "0325\scripts\train_lower_face_compositor_v4c.py",
    "--architecture", "v4d",
    "--epochs", $Epochs,
    "--samples-per-epoch", $SamplesPerEpoch,
    "--val-samples-per-identity", $ValSamplesPerIdentity,
    "--batch-size", $BatchSize,
    "--num-workers", $NumWorkers,
    "--output-dir", $OutputDir
)
if ($Resume) { $arguments += @("--resume", $Resume) }
if ($EvalOnly) { $arguments += "--eval-only" }
python @arguments
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
