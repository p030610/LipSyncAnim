param(
  [string]$OutDir = "0325\runs\lower_face_generator_v2_m8_acceptance",
  [int]$BatchSize = 2,
  [int]$NumWorkers = 2,
  [int]$ValSamplesPerIdentity = 20
)

$ErrorActionPreference = "Stop"
$Root = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path
Set-Location $Root
$env:PYTHONPATH = "$Root\0325\src"

$M8 = "0325\runs\lower_face_generator_v2_m8_full\training"
python 0325\scripts\evaluate_lower_face_generator_v2_m8.py `
  --split "0325\runs\lower_face_generator_v2_m8_full\split.json" `
  --transition-cache-dir "0325\runs\lower_face_generator_v2_m8_full\transition_cache" `
  --output-dir $OutDir `
  --batch-size $BatchSize `
  --num-workers $NumWorkers `
  --val-samples-per-identity $ValSamplesPerIdentity `
  --checkpoint "m7f=$Root\0325\runs\lower_face_generator_v2_m7f_boundary_lowfreq_clean\checkpoint_best.pth" `
  --checkpoint "m8_10k=$Root\$M8\checkpoint_step_010000.pth" `
  --checkpoint "m8_25k=$Root\$M8\checkpoint_step_025000.pth" `
  --checkpoint "m8_50k=$Root\$M8\checkpoint_step_050000.pth" `
  --checkpoint "m8_best_95k=$Root\$M8\checkpoint_best.pth" `
  --checkpoint "m8_last_100k=$Root\$M8\checkpoint_last.pth"

if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
