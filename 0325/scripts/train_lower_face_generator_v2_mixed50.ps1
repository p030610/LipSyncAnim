param(
  [ValidateSet(1,5)][int]$ReferenceCount = 5,
  [int]$Epochs = 3,
  [int]$SamplesPerEpoch = 6000,
  [int]$BatchSize = 2,
  [int]$NumWorkers = 2,
  [ValidateSet("legacy_horizontal","pose_curved_v1","anchor_curved_v2","tracked_anchor_curved_v3","tracked_transition_v4")][string]$UpperBoundaryMode = "legacy_horizontal",
  [int]$AlphaFeatherRadius = 0,
  [int]$UpperOverlapPx = 0,
  [double]$BoundaryTrackingCorrection = 0.05,
  [int]$TransitionSafetyDilatePx = 3,
  [string]$TransitionCacheDir = "",
  [string]$OutDir = "",
  [string]$ResumeCheckpoint = "",
  [string]$InitializeCheckpoint = ""
  ,[switch]$BoundaryLowFrequencyCorrection
  ,[int]$BoundaryCorrectionChannels = 16
  ,[double]$BoundaryCorrectionMaxResidual = 0.12
  ,[double]$UpperPairedColorWeight = 0.5
  ,[double]$BoundaryCorrectionRegularizationWeight = 0.01
)

$ErrorActionPreference = "Stop"
$Root = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path
$env:PYTHONPATH = "$Root\0325\src"
if (-not $OutDir) { $OutDir = "0325\runs\lower_face_generator_v2_mixed50_ref$ReferenceCount" }
$arguments = @(
  "0325\scripts\train_lower_face_generator_v2_mixed50.py",
  "--output-dir", $OutDir,
  "--reference-count", $ReferenceCount,
  "--epochs", $Epochs,
  "--samples-per-epoch", $SamplesPerEpoch,
  "--batch-size", $BatchSize,
  "--num-workers", $NumWorkers,
  "--upper-boundary-mode", $UpperBoundaryMode,
  "--alpha-feather-radius", $AlphaFeatherRadius,
  "--upper-overlap-px", $UpperOverlapPx,
  "--boundary-tracking-correction", $BoundaryTrackingCorrection,
  "--transition-safety-dilate-px", $TransitionSafetyDilatePx
)
if ($TransitionCacheDir) { $arguments += @("--transition-cache-dir", $TransitionCacheDir) }
if ($ResumeCheckpoint) { $arguments += @("--resume", $ResumeCheckpoint) }
if ($InitializeCheckpoint) { $arguments += @("--initialize", $InitializeCheckpoint) }
if ($BoundaryLowFrequencyCorrection) {
  $arguments += @(
    "--boundary-low-frequency-correction",
    "--boundary-correction-channels", $BoundaryCorrectionChannels,
    "--boundary-correction-max-residual", $BoundaryCorrectionMaxResidual,
    "--upper-paired-color-weight", $UpperPairedColorWeight,
    "--boundary-correction-regularization-weight", $BoundaryCorrectionRegularizationWeight
  )
}
& python @arguments
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
