param(
  [string]$Manifest = "C:\LipSyncAnim_LowerFace_V2\indexes_v2\manifest_mixed_training_v2.jsonl",
  [string]$OutputRoot = "C:\LipSyncAnim_LowerFace_V5_Train",
  [int]$Workers = 10,
  [int]$ChunkFrames = 64,
  [int]$ClipLimit = 0,
  [switch]$Force
)

$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
Set-Location $ProjectRoot
$env:PYTHONPATH = "$ProjectRoot\0325\src"
$env:OMP_NUM_THREADS = "1"
$env:MKL_NUM_THREADS = "1"
$env:OPENBLAS_NUM_THREADS = "1"

$Arguments = @(
  "0325\scripts\cache_lower_face_v5_masks.py",
  "--manifest", $Manifest,
  "--output-root", $OutputRoot,
  "--workers", $Workers,
  "--chunk-frames", $ChunkFrames,
  "--pairing", "same_frame_reconstruction"
)
if ($ClipLimit -gt 0) { $Arguments += @("--clip-limit", $ClipLimit) }
if ($Force) { $Arguments += "--force" }

python -u @Arguments
if ($LASTEXITCODE -ne 0) { throw "V5.2 mask caching failed with exit code $LASTEXITCODE" }
