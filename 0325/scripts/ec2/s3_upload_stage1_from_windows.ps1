param(
  [Parameter(Mandatory=$true)]
  [string]$Bucket,
  [string]$Prefix = "lipsync-stage1",
  [string]$Region = "",
  [string]$RepoRoot = "C:\Lipsync-Paper\LipSyncAnim",
  [string]$DataRoot = "C:\LipSyncAnim\data\processed",
  [string]$RawAudioRoot = "C:\LipSyncAnim\data\raw\audio"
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
$DataRoot = (Resolve-Path $DataRoot).Path
$RawAudioRoot = (Resolve-Path $RawAudioRoot).Path
$S3Root = "s3://$Bucket/$Prefix"

Write-Host "Uploading source to $S3Root/source/"
Invoke-Aws `
  s3 sync $RepoRoot "$S3Root/source/" `
  --exclude ".git/*" `
  --exclude "0325/runs/*" `
  --exclude "ablations/*" `
  --exclude "paper_outputs/*" `
  --exclude "**/__pycache__/*" `
  --exclude "**/*.pyc"

Write-Host "Uploading audio features to $S3Root/data/features_layer6/"
Invoke-Aws `
  s3 sync `
  (Join-Path $DataRoot "features_layer6") `
  "$S3Root/data/features_layer6/"

Write-Host "Uploading landmarks to $S3Root/data/frontalized_facial81_with_only_trainsets/"
Invoke-Aws `
  s3 sync `
  (Join-Path $DataRoot "frontalized_facial81_with_only_trainsets") `
  "$S3Root/data/frontalized_facial81_with_only_trainsets/"

Write-Host "Uploading labels to $S3Root/data/moco_landmark_out_teeth_overfit_k_64_with_only_trainsets/"
Invoke-Aws `
  s3 sync `
  (Join-Path $DataRoot "moco_landmark_out_teeth_overfit_k_64_with_only_trainsets") `
  "$S3Root/data/moco_landmark_out_teeth_overfit_k_64_with_only_trainsets/"

Write-Host "Uploading raw wav audio to $S3Root/raw/audio/"
Invoke-Aws `
  s3 sync `
  $RawAudioRoot `
  "$S3Root/raw/audio/"

Write-Host "Done."
Write-Host "On EC2, run:"
Write-Host "  export LIPSYNC_S3_ROOT=$S3Root"
Write-Host "  bash ~/LipSyncAnim/0325/scripts/ec2/s3_pull_stage1_on_ec2.sh"
