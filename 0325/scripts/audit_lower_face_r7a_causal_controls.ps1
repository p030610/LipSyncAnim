param(
    [string]$Checkpoint = "0325\runs\lower_face_adversarial_v4g_epoch1_selected\checkpoint_best.pth",
    [string]$OutputDir = "0325\runs\lower_face_r7a_causal_audit"
)

$ErrorActionPreference = "Stop"
$repo = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path
Set-Location $repo
$env:PYTHONPATH = "$repo\0325\src"

python 0325\scripts\audit_lower_face_r7a_causal_controls.py `
    --checkpoint $Checkpoint `
    --output-dir $OutputDir

if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
