$ErrorActionPreference = "Stop"
$Root = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path
Set-Location $Root
$env:PYTHONPATH = "$Root\0325\src"

python 0325\scripts\evaluate_lower_face_generator_v2_m9.py `
  --checkpoint 0325\runs\lower_face_generator_v2_m9_temporal\checkpoint_best.pth `
  --split 0325\runs\lower_face_generator_v2_m8_full\split.json `
  --transition-cache-dir 0325\runs\lower_face_generator_v2_m9_temporal\transition_cache `
  --output-dir 0325\runs\lower_face_generator_v2_m9_acceptance `
  --val-samples-per-identity 1 `
  --batch-size 1 `
  --num-workers 2

if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
