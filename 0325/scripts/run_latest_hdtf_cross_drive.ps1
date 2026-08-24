param(
    [Parameter(Mandatory = $true)][string]$SourceClip,
    [Parameter(Mandatory = $true)][string]$DriverClip,
    [Parameter(Mandatory = $true)][string]$OutDir,
    [int]$Frames = 250,
    [int]$SourceStart = -1,
    [int]$DriverStart = -1,
    [int]$SquareDilation = 8,
    [int]$SquareFeather = 5,
    [double]$SquareTemporalEma = 0.85
)

$ErrorActionPreference = "Stop"
$ProjectRoot = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path
$env:PYTHONPATH = Join-Path $ProjectRoot "0325\src"

$arguments = @(
    "0325\scripts\run_hdtf_cross_audio_full_pipeline.py",
    "--source-clip", $SourceClip,
    "--driver-clip", $DriverClip,
    "--out-dir", $OutDir,
    "--duration-frames", $Frames,
    "--roi-checkpoint", "0325\runs\pose_aware_roi_generator_v8_base80_scratch\checkpoint_best.pth",
    "--audio-geometry-checkpoint", "0325\runs\hdtf_audio_geometry_frontal2d_v2\checkpoint_best.pth",
    "--conditional-gfpgan-checkpoint", "0325\runs\conditional_gfpgan_v2_fast_stage_b_sync\checkpoint_best.pth",
    "--alignnet-checkpoint", "0325\runs\perioral_alignnet_v1\checkpoint_best.pth",
    "--articulatory-anchor-checkpoint", "0325\runs\articulatory_anchor_v1\checkpoint_best.pth",
    "--alignnet-composite-mask", "dilated-square",
    "--square-mask-dilation", $SquareDilation,
    "--square-mask-feather", $SquareFeather
    "--square-mask-temporal-ema", $SquareTemporalEma
)
if ($SourceStart -ge 0) { $arguments += @("--source-frame-start", $SourceStart) }
if ($DriverStart -ge 0) { $arguments += @("--driver-frame-start", $DriverStart) }

Push-Location $ProjectRoot
try {
    & python @arguments
    if ($LASTEXITCODE -ne 0) { throw "Inference failed with exit code $LASTEXITCODE" }
} finally {
    Pop-Location
}
