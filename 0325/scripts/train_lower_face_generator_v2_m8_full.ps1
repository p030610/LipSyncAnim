param(
  [ValidateSet("all","cache","train")][string]$Phase = "all",
  [int]$Epochs = 20,
  [int]$SamplesPerEpoch = 10000,
  [int]$BatchSize = 2,
  [int]$NumWorkers = 2,
  [int]$CacheWorkers = 10,
  [string]$OutDir = "0325\runs\lower_face_generator_v2_m8_full\training",
  [string]$CacheDir = "0325\runs\lower_face_generator_v2_m8_full\transition_cache",
  [string]$InitializeCheckpoint = "0325\runs\lower_face_generator_v2_m7f_boundary_lowfreq_clean\checkpoint_best.pth",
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
    --val-samples-per-identity 20 `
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
    "0325\scripts\train_lower_face_generator_v2_mixed50.py",
    "--split", $Split,
    "--output-dir", $OutDir,
    "--reference-count", 5,
    "--epochs", $Epochs,
    "--samples-per-epoch", $SamplesPerEpoch,
    "--val-samples-per-identity", 20,
    "--batch-size", $BatchSize,
    "--num-workers", $NumWorkers,
    "--base-channels", 16,
    "--alpha-feather-radius", 3,
    "--upper-boundary-mode", "tracked_transition_v4",
    "--upper-overlap-px", 14,
    "--boundary-tracking-correction", 0.05,
    "--transition-safety-dilate-px", 3,
    "--transition-cache-dir", $CacheDir,
    "--learning-rate", 0.00005,
    "--geometry-weight", 0.1,
    "--boundary-color-weight", 0.5,
    "--boundary-gradient-weight", 0.2,
    "--ring-alpha-weight", 0.15,
    "--ring-alpha-smooth-weight", 0.05,
    "--upper-boundary-color-weight", 0.5,
    "--upper-boundary-gradient-weight", 0.2,
    "--upper-alpha-weight", 0.5,
    "--upper-paired-color-weight", 0.5,
    "--boundary-correction-regularization-weight", 0.01,
    "--boundary-low-frequency-correction",
    "--boundary-correction-channels", 16,
    "--boundary-correction-max-residual", 0.12,
    "--selection-domain-mode", "worst",
    "--milestone-steps", "10000,25000,50000,100000"
  )
  if ($ResumeCheckpoint) {
    $arguments += @("--resume", $ResumeCheckpoint)
  } else {
    $arguments += @("--initialize", $InitializeCheckpoint)
  }
  python @arguments
  if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}
