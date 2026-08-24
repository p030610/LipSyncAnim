param(
  [string]$Manifest = "C:\LipSyncAnim_LowerFace_V5_Train\manifest_v5.jsonl",
  [string]$OutputDir = "0325\runs\lower_face_texture_v5",
  [int]$Epochs = 3,
  [int]$SamplesPerEpoch = 3000,
  [int]$BatchSize = 2,
  [int]$NumWorkers = 2,
  [int]$PrefetchFactor = 4,
  [bool]$GroupedBatches = $true,
  [int]$BaseChannels = 32,
  [string]$Resume = ""
)

$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
Set-Location $ProjectRoot
$env:PYTHONPATH = "$ProjectRoot\0325\src"
$env:PYTORCH_CUDA_ALLOC_CONF = "max_split_size_mb:128"

$Arguments = @(
  "0325\scripts\train_lower_face_texture_v5.py",
  "--manifest", $Manifest,
  "--output-dir", $OutputDir,
  "--epochs", $Epochs,
  "--samples-per-epoch", $SamplesPerEpoch,
  "--batch-size", $BatchSize,
  "--num-workers", $NumWorkers,
  "--prefetch-factor", $PrefetchFactor,
  "--base-channels", $BaseChannels
)
if ($Resume) { $Arguments += @("--resume", $Resume) }
if ($GroupedBatches) { $Arguments += "--grouped-batches" }

python -u @Arguments
if ($LASTEXITCODE -ne 0) { throw "V5 texture training failed with exit code $LASTEXITCODE" }
