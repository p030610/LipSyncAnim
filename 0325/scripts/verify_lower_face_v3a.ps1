param(
  [int]$Pairs = 8,
  [int]$FrameOffset = 12,
  [string]$OutputDir = "0325\runs\lower_face_generator_v3a_authority"
)

$ErrorActionPreference = "Stop"
$Root = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path
Set-Location $Root
$env:PYTHONPATH = "$Root\0325\src"

python 0325\scripts\verify_lower_face_v3_geometry_authority.py `
  --pairs $Pairs `
  --frame-offset $FrameOffset `
  --output-dir $OutputDir
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
