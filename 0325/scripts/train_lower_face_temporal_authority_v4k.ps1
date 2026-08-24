param(
    [int]$Epochs = 8,
    [int]$BaseChannels = 16,
    [int]$FrameChunk = 4,
    [string]$OutputDir = "0325\runs\lower_face_temporal_authority_v4k_pilot",
    [string]$ResumeCheckpoint = ""
)

$ErrorActionPreference = "Stop"
$repo = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path
Set-Location $repo
$env:PYTHONPATH = "$repo\0325\src;$repo\0325\scripts"
$env:PYTORCH_CUDA_ALLOC_CONF = "max_split_size_mb:128"

$arguments = @(
    "0325\scripts\train_lower_face_temporal_authority_v4k.py",
    "--epochs", $Epochs,
    "--base-channels", $BaseChannels,
    "--frame-chunk", $FrameChunk,
    "--output-dir", $OutputDir
)
if ($ResumeCheckpoint) { $arguments += @("--resume-checkpoint", $ResumeCheckpoint) }

python @arguments

if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
