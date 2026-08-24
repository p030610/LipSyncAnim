param(
  [int]$Steps = 500,
  [int]$EvalEvery = 50,
  [double]$LearningRate = 0.00005,
  [string]$ClipId = "",
  [string]$OutputDir = "0325\runs\lower_face_generator_v3b_overfit"
)

$ErrorActionPreference = "Stop"
$Root = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path
Set-Location $Root
$env:PYTHONPATH = "$Root\0325\src"

$arguments = @(
  "0325\scripts\train_lower_face_generator_v3_overfit.py",
  "--steps", $Steps,
  "--eval-every", $EvalEvery,
  "--learning-rate", $LearningRate,
  "--output-dir", $OutputDir
)
if ($ClipId) { $arguments += @("--clip-id", $ClipId) }
python @arguments
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
