param(
  [Parameter(Mandatory=$true)]
  [string]$Bucket,
  [string]$Prefix = "lipsync-stage1",
  [string]$Region = "",
  [string]$RepoRoot = "C:\Lipsync-Paper\LipSyncAnim",
  [string]$LegacyRoot = "C:\LipSyncAnim",
  [string]$RoiCheckpointName = "landmark_ref_to_rgb_roi_v2_temporal_frontalized_v19_params_holdoutP556_rand100_v1"
)

$ErrorActionPreference = "Stop"

function Invoke-Aws {
  param(
    [Parameter(ValueFromRemainingArguments = $true)]
    [string[]]$AwsArgs
  )
  if ($Region -ne "") {
    & aws @AwsArgs --region $Region
  } else {
    & aws @AwsArgs
  }
  if ($LASTEXITCODE -ne 0) {
    throw "AWS CLI failed: aws $($AwsArgs -join ' ')"
  }
}

$RepoRoot = (Resolve-Path $RepoRoot).Path
$LegacyRoot = (Resolve-Path $LegacyRoot).Path
$S3Root = "s3://$Bucket/$Prefix"
$CheckpointDir = Join-Path $LegacyRoot "checkpoints\$RoiCheckpointName"
$RoiImageRoot = Join-Path $LegacyRoot "data\processed\Image"
$MultimodalRoot = Join-Path $LegacyRoot "multimodal_embedding"

if (-not (Test-Path $CheckpointDir)) { throw "Missing ROI checkpoint dir: $CheckpointDir" }
if (-not (Test-Path (Join-Path $CheckpointDir "checkpoint_best.pth"))) { throw "Missing checkpoint_best.pth in $CheckpointDir" }
if (-not (Test-Path (Join-Path $CheckpointDir "config.json"))) { throw "Missing config.json in $CheckpointDir" }
if (-not (Test-Path $RoiImageRoot)) { throw "Missing ROI image root: $RoiImageRoot" }
if (-not (Test-Path $MultimodalRoot)) { throw "Missing multimodal_embedding: $MultimodalRoot" }

Write-Host "Uploading refreshed source to $S3Root/source/"
Invoke-Aws `
  s3 sync $RepoRoot "$S3Root/source/" `
  --exclude ".git/*" `
  --exclude "0325/runs/*" `
  --exclude "ablations/*" `
  --exclude "paper_outputs/*" `
  --exclude "**/__pycache__/*" `
  --exclude "**/*.pyc"

Write-Host "Uploading legacy multimodal_embedding to $S3Root/source/multimodal_embedding/"
Invoke-Aws `
  s3 sync $MultimodalRoot "$S3Root/source/multimodal_embedding/" `
  --exclude "__pycache__/*" `
  --exclude "**/__pycache__/*" `
  --exclude "**/*.pyc"

Write-Host "Uploading ROI checkpoint to $S3Root/checkpoints/$RoiCheckpointName/"
Invoke-Aws `
  s3 cp `
  (Join-Path $CheckpointDir "checkpoint_best.pth") `
  "$S3Root/checkpoints/$RoiCheckpointName/checkpoint_best.pth"
Invoke-Aws `
  s3 cp `
  (Join-Path $CheckpointDir "config.json") `
  "$S3Root/checkpoints/$RoiCheckpointName/config.json"

Write-Host "Uploading reference ROI images to $S3Root/data/Image/"
Invoke-Aws `
  s3 sync $RoiImageRoot "$S3Root/data/Image/"

Write-Host "Done."
Write-Host "On EC2:"
Write-Host "  export LIPSYNC_S3_ROOT=$S3Root"
Write-Host "  bash ~/LipSyncAnim/0325/scripts/ec2/s3_pull_roi_generator_on_ec2.sh"
