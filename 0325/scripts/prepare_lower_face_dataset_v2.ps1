param(
    [ValidateSet("hdtf", "voxceleb2")]
    [string]$Domain,
    [ValidateSet("all", "train", "val", "test")]
    [string]$Split = "all",
    [int]$Workers = 4,
    [int]$MaxClips = 0,
    [int]$MaxFrames = 0,
    [int]$FrameProgressEvery = 250,
    [int]$GlobalFrameTotal = 0,
    [int]$GlobalFrameOffset = 0,
    [string]$OutputRoot = "C:\LipSyncAnim_LowerFace_V2",
    [string]$HdtfVideoRoot = "D:\LipSyncAnim_HDTF\clips_cfr25",
    [switch]$Overwrite
)

$ErrorActionPreference = "Stop"
$ProjectRoot = Resolve-Path (Join-Path $PSScriptRoot "..\..")
Set-Location $ProjectRoot
$env:PYTHONPATH = "$ProjectRoot\0325\src"

$arguments = @(
    "-u", "0325\scripts\prepare_lower_face_dataset_v2.py",
    "--domain", $Domain,
    "--split", $Split,
    "--workers", $Workers,
    "--max-clips", $MaxClips,
    "--max-frames", $MaxFrames,
    "--frame-progress-every", $FrameProgressEvery,
    "--global-frame-total", $GlobalFrameTotal,
    "--global-frame-offset", $GlobalFrameOffset,
    "--output-root", $OutputRoot,
    "--hdtf-video-root", $HdtfVideoRoot
)
if ($Overwrite) { $arguments += "--overwrite" }

python @arguments
if ($LASTEXITCODE -ne 0) { throw "Lower-face V2 preprocessing failed." }
