param(
    [Parameter(Mandatory = $true)]
    [int]$CopyProcessId,
    [string]$ProjectRoot = "C:\LipSyncAnim_EC2_Restore\LipSyncAnim",
    [string]$SsdDataRoot = "C:\LipSyncAnim_HDTF_ProbeData",
    [string]$OutDir = "C:\LipSyncAnim_EC2_Restore\LipSyncAnim\0325\runs\hdtf_geometry_image_probe_v1",
    [string]$ResumeCheckpoint = "C:\LipSyncAnim_EC2_Restore\LipSyncAnim\0325\runs\hdtf_geometry_image_probe_v1\checkpoint_last.pth"
)

$ErrorActionPreference = "Stop"
Wait-Process -Id $CopyProcessId -ErrorAction SilentlyContinue

$copyLog = Join-Path $SsdDataRoot "copy_stdout.log"
if (-not (Test-Path $copyLog)) {
    throw "SSD copy log is missing: $copyLog"
}
$copyText = Get-Content $copyLog -Raw
if ($copyText -notmatch "HDTF probe SSD copy complete") {
    throw "SSD copy did not report successful completion. See $copyLog"
}

$expectedFrames = 1450872
$imageCount = (
    Get-ChildItem (Join-Path $SsdDataRoot "processed\Image") `
        -Recurse -File -Filter "*.jpg" | Measure-Object
).Count
$geometryCount = (
    Get-ChildItem (
        Join-Path $SsdDataRoot `
            "processed\frontalized_facial81_with_only_trainsets"
    ) -Recurse -File -Filter "*.npy" | Measure-Object
).Count
$poseCount = (
    Get-ChildItem (Join-Path $SsdDataRoot "processed\pose") `
        -Recurse -File -Filter "*.npy" | Measure-Object
).Count
$markerCount = (
    Get-ChildItem (Join-Path $SsdDataRoot "processed\roi_metadata") `
        -Recurse -File -Filter "_COMPLETE.json" | Measure-Object
).Count
$splitPath = Join-Path $SsdDataRoot "splits\hdtf_identity_split_v1.json"

if ($imageCount -ne $expectedFrames) {
    throw "SSD ROI count mismatch: $imageCount != $expectedFrames"
}
if ($geometryCount -ne $expectedFrames) {
    throw "SSD geometry count mismatch: $geometryCount != $expectedFrames"
}
if ($poseCount -ne $expectedFrames) {
    throw "SSD pose count mismatch: $poseCount != $expectedFrames"
}
if ($markerCount -ne 415) {
    throw "SSD marker count mismatch: $markerCount != 415"
}
if (-not (Test-Path $splitPath)) {
    throw "SSD split is missing: $splitPath"
}
if (-not (Test-Path $ResumeCheckpoint)) {
    throw "Resume checkpoint is missing: $ResumeCheckpoint"
}

$validation = @{
    image_files = $imageCount
    geometry_files = $geometryCount
    pose_files = $poseCount
    completion_markers = $markerCount
    split_path = $splitPath
    resume_checkpoint = $ResumeCheckpoint
}
$validation | ConvertTo-Json | Set-Content (
    Join-Path $SsdDataRoot "ssd_copy_validation.json"
) -Encoding UTF8

Set-Location $ProjectRoot
& "$ProjectRoot\0325\scripts\train_hdtf_geometry_probe.ps1" `
    -DataRoot $SsdDataRoot `
    -OutDir $OutDir `
    -Epochs 12 `
    -BatchSize 48 `
    -TrainSamplesPerEpoch 240000 `
    -ValSamplesPerEpoch 12000 `
    -ResumeCheckpoint $ResumeCheckpoint
