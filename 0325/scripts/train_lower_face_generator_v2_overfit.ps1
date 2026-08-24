param(
    [int]$Steps = 1200,
    [int]$BatchSize = 2,
    [int]$BaseChannels = 24,
    [string]$ClipId = "AdamKinzinger0_0",
    [string]$OutputDir = "0325\runs\lower_face_generator_v2_overfit",
    [string]$Resume = ""
)

$ErrorActionPreference = "Stop"
$ProjectRoot = Resolve-Path (Join-Path $PSScriptRoot "..\..")
Set-Location $ProjectRoot
$env:PYTHONPATH = "$ProjectRoot\0325\src"

$Arguments = @(
    "0325\scripts\train_lower_face_generator_v2_overfit.py",
    "--clip-id", $ClipId,
    "--steps", $Steps,
    "--batch-size", $BatchSize,
    "--base-channels", $BaseChannels,
    "--output-dir", $OutputDir
)
if ($Resume) {
    $Arguments += @("--resume", $Resume)
}

python @Arguments

if ($LASTEXITCODE -ne 0) {
    throw "Lower-Face Generator V2 overfit failed with exit code $LASTEXITCODE"
}
