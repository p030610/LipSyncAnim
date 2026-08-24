param(
  [ValidateSet("all","cache","train")][string]$Phase = "all",
  [int]$Epochs = 5,
  [int]$SamplesPerEpoch = 1000,
  [int]$ValSamplesPerIdentity = 1,
  [int]$BatchSize = 1,
  [int]$NumWorkers = 2,
  [int]$CacheWorkers = 10,
  [int]$FrameChunk = 2,
  [string]$OutDir = "0325\runs\lower_face_generator_v2_m9_temporal",
  [string]$CacheDir = "0325\runs\lower_face_generator_v2_m9_temporal\transition_cache",
  [string]$ResumeCheckpoint = ""
)

$ErrorActionPreference = "Stop"
$Root = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path
Set-Location $Root
$env:PYTHONPATH = "$Root\0325\src"
$Split = "0325\runs\lower_face_generator_v2_m8_full\split.json"

if ($Phase -in @("all", "cache")) {
  python 0325\scripts\cache_lower_face_v2_transitions.py `
    --split $Split `
    --output-dir $CacheDir `
    --epochs $Epochs `
    --samples-per-epoch $SamplesPerEpoch `
    --val-samples-per-identity $ValSamplesPerIdentity `
    --sequence-length 16 `
    --seed 325 `
    --warmup-frames 96 `
    --upper-overlap-px 14 `
    --boundary-tracking-correction 0.05 `
    --transition-safety-dilate-px 3 `
    --workers $CacheWorkers
  if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}

if ($Phase -in @("all", "train")) {
  $arguments = @(
    "0325\scripts\train_lower_face_generator_v2_temporal.py",
    "--split", $Split,
    "--frame-checkpoint", "0325\runs\lower_face_generator_v2_m8_full\training\checkpoint_best.pth",
    "--transition-cache-dir", $CacheDir,
    "--output-dir", $OutDir,
    "--sequence-length", 16,
    "--epochs", $Epochs,
    "--samples-per-epoch", $SamplesPerEpoch,
    "--val-samples-per-identity", $ValSamplesPerIdentity,
    "--batch-size", $BatchSize,
    "--num-workers", $NumWorkers,
    "--frame-chunk", $FrameChunk,
    "--learning-rate", 0.0001
  )
  if ($ResumeCheckpoint) {
    $arguments += @("--resume", $ResumeCheckpoint)
  }
  python @arguments
  if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}
