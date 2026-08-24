param(
    [int]$ExistingHdtfProcessId = 0,
    [string]$OutputRoot = "C:\LipSyncAnim_LowerFace_V2",
    [string]$HdtfVideoRoot = "C:\LipSyncAnim_HDTF_Full_Cache\clips_cfr25",
    [int]$HdtfWorkers = 10,
    [int]$VoxWorkers = 10,
    [int]$FrameProgressEvery = 250,
    [int]$HdtfExpectedFrames = 1427622,
    [int]$VoxExpectedFrames = 750765
)

$ErrorActionPreference = "Stop"
$ProjectRoot = Resolve-Path (Join-Path $PSScriptRoot "..\..")
Set-Location $ProjectRoot
$globalFrameTotal = $HdtfExpectedFrames + $VoxExpectedFrames

if ($ExistingHdtfProcessId -gt 0) {
    Wait-Process -Id $ExistingHdtfProcessId -ErrorAction SilentlyContinue
}

$hdtfSummary = Join-Path $OutputRoot "summary_hdtf.json"
.\0325\scripts\prepare_lower_face_dataset_v2.ps1 `
    -Domain hdtf `
    -Workers $HdtfWorkers `
    -FrameProgressEvery $FrameProgressEvery `
    -GlobalFrameTotal $globalFrameTotal `
    -GlobalFrameOffset 0 `
    -OutputRoot $OutputRoot `
    -HdtfVideoRoot $HdtfVideoRoot
if (-not (Test-Path $hdtfSummary)) {
    throw "HDTF preprocessing did not produce $hdtfSummary"
}

.\0325\scripts\prepare_lower_face_dataset_v2.ps1 `
    -Domain voxceleb2 `
    -Workers $VoxWorkers `
    -FrameProgressEvery $FrameProgressEvery `
    -GlobalFrameTotal $globalFrameTotal `
    -GlobalFrameOffset $HdtfExpectedFrames `
    -OutputRoot $OutputRoot `
    -HdtfVideoRoot $HdtfVideoRoot

$voxSummary = Join-Path $OutputRoot "summary_voxceleb2.json"
if (-not (Test-Path $voxSummary)) {
    throw "VoxCeleb2 preprocessing did not produce $voxSummary"
}

Write-Host "Mixed lower-face V2 dataset complete."
Write-Host (Join-Path $OutputRoot "manifest_mixed.jsonl")
