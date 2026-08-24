param(
  [Alias('?')]
  [switch]$Help,
  [string]$Manifest = "0325\runs\lower_face_lnet_v1_qa\manifest_real_subset.jsonl",
  [string]$Index = "0325\runs\lower_face_lnet_v1_qa\index_lnet_v1.json",
  [string]$OutputDir = "0325\runs\lower_face_lnet_v1",
  [ValidateSet("M0", "M1", "M2", "M3", "M4", "M5")]
  [string]$Stage = "M0",
  [int]$Epochs = 1,
  [int]$Samples = 1000,
  [int]$BatchSize = 1,
  [int]$Workers = 0,
  [int]$BaseChannels = 36,
  [string]$GeometryProbeCheckpoint = "",
  [string]$GeometryProbeCheckpointSha256 = "",
  [string]$AudioAuthorityCheckpoint = "",
  [string]$AudioAuthorityCheckpointSha256 = "",
  [string]$SyncNetCheckpoint = "",
  [string]$SyncNetCheckpointSha256 = "",
  [string]$Resume = "",
  [string]$ResumeSha256 = "",
  [switch]$QaSmoke
)

if ($Help) {
  Write-Output "Usage: train_lower_face_lnet_v1.ps1 -Manifest <path> -Index <path> -OutputDir <path> -Stage M0..M5 [-Resume <path> -ResumeSha256 <sha256>]"
  return
}

$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
Set-Location $ProjectRoot
$env:PYTHONPATH = "$ProjectRoot\0325\src"
$env:PYTORCH_CUDA_ALLOC_CONF = "max_split_size_mb:128"

$Arguments = @(
  "0325\scripts\train_lower_face_lnet_v1.py",
  "--manifest", $Manifest,
  "--index", $Index,
  "--output-dir", $OutputDir,
  "--stage", $Stage,
  "--epochs", $Epochs,
  "--samples", $Samples,
  "--batch-size", $BatchSize,
  "--workers", $Workers,
  "--base-channels", $BaseChannels
)
if ($GeometryProbeCheckpoint) { $Arguments += @("--geometry-probe-checkpoint", $GeometryProbeCheckpoint, "--geometry-probe-checkpoint-sha256", $GeometryProbeCheckpointSha256) }
if ($AudioAuthorityCheckpoint) { $Arguments += @("--audio-authority-checkpoint", $AudioAuthorityCheckpoint, "--audio-authority-checkpoint-sha256", $AudioAuthorityCheckpointSha256) }
if ($SyncNetCheckpoint) { $Arguments += @("--syncnet-checkpoint", $SyncNetCheckpoint, "--syncnet-checkpoint-sha256", $SyncNetCheckpointSha256) }
if ($Resume) { $Arguments += @("--resume", $Resume, "--resume-sha256", $ResumeSha256) }
if ($QaSmoke) { $Arguments += "--qa-smoke" }

python -u @Arguments
if ($LASTEXITCODE -ne 0) { throw "lower_face_lnet_v1 training failed with exit code $LASTEXITCODE" }
