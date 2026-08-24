param(
  [string]$Python = "C:\LipSyncAnim\venv\Scripts\python.exe",
  [string[]]$Scenarios = @(
    "a0_baseline_ctx5",
    "a1_tail_rounded",
    "a2_multi_window",
    "a3_speed_aware",
    "a4_tail_rounded_speed_aware",
    "a5_explicit_teeth",
    "a6_rounded_latent_disentangle"
  ),
  [int]$Epochs = 0,
  [int]$MaxTrainBatches = 0,
  [int]$MaxValBatches = 0,
  [double]$ValRatio = 0.1,
  [switch]$Smoke
)

$ErrorActionPreference = "Stop"
$Root = Resolve-Path (Join-Path $PSScriptRoot "..")
$env:PYTHONPATH = Join-Path $Root "src"

if ($Smoke) {
  if ($Epochs -le 0) { $Epochs = 1 }
  if ($MaxTrainBatches -le 0) { $MaxTrainBatches = 1 }
  if ($MaxValBatches -le 0) { $MaxValBatches = 1 }
}

foreach ($Scenario in $Scenarios) {
  $Config = Join-Path $Root "configs\ablations\$Scenario.yaml"
  if (-not (Test-Path $Config)) {
    throw "Missing config: $Config"
  }

  Write-Host "=== Running $Scenario ==="
  $Args = @(
    "-m", "stage1_0319.train",
    "--config", $Config,
    "--val-ratio", "$ValRatio"
  )
  if ($Epochs -gt 0) {
    $Args += @("--epochs", "$Epochs")
  }
  if ($MaxTrainBatches -gt 0) {
    $Args += @("--max-train-batches", "$MaxTrainBatches")
  }
  if ($MaxValBatches -gt 0) {
    $Args += @("--max-val-batches", "$MaxValBatches")
  }

  Push-Location $Root
  try {
    & $Python @Args
  }
  finally {
    Pop-Location
  }
}
