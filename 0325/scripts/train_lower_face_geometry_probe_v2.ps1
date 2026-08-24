param(
  [int]$Epochs = 5,
  [int]$SamplesPerEpoch = 30000,
  [int]$BatchSize = 64,
  [int]$NumWorkers = 2,
  [string]$ResumeCheckpoint = ""
)

$ErrorActionPreference = "Stop"
$Root = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path
$env:PYTHONPATH = "$Root\0325\src"
$arguments = @(
  "0325\scripts\train_lower_face_geometry_probe_v2.py",
  "--epochs", $Epochs,
  "--samples-per-epoch", $SamplesPerEpoch,
  "--batch-size", $BatchSize,
  "--num-workers", $NumWorkers
)
if ($ResumeCheckpoint) { $arguments += @("--resume", $ResumeCheckpoint) }
& python @arguments
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
