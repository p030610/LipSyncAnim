param(
    [int]$Epochs = 10,
    [int]$BatchSize = 64,
    [int]$NumWorkers = 0,
    [bool]$IdentityConditioning = $true,
    [double]$VarianceWeight = 0.05,
    [int]$MaxTrainBatches = 0,
    [int]$MaxValBatches = 0,
    [string]$OutDir = "0325\runs\lower_face_audio_motion_v11_50",
    [string]$ResumeCheckpoint = ""
)

$ErrorActionPreference = "Stop"
$env:PYTHONPATH = "$PWD\0325\src"
$split = Get-Content "0325\runs\lower_face_50_identity\split.json" -Raw | ConvertFrom-Json
$trainClips = $split.train_clips -join ","
$valClips = $split.validation_clips -join ","
$arguments = @(
  "-u", "-m", "lower_face_generator.train_audio_motion_v11",
  "--train-clips", $trainClips,
  "--val-clips", $valClips,
  "--prosody-root", "C:\LipSyncAnim_HDTF_ProbeData\processed\prosody50_v11_50",
  "--lower-face-root", "C:\LipSyncAnim_HDTF_ProbeData\processed\lower_face_v11_50",
  "--motion-probe", "0325\runs\lower_face_motion_probe_v11_50\lower_face_motion_probe_v1.npz",
  "--out-dir", $OutDir,
  "--epochs", $Epochs,
  "--batch-size", $BatchSize,
  "--num-workers", $NumWorkers,
  "--model-dim", 192,
  "--conv-layers", 3,
  "--transformer-layers", 3,
  "--attention-heads", 6
)
if (-not $IdentityConditioning) { $arguments += "--no-identity-conditioning" }
$arguments += @("--variance-weight", $VarianceWeight)
if ($MaxTrainBatches -gt 0) { $arguments += @("--max-train-batches", $MaxTrainBatches) }
if ($MaxValBatches -gt 0) { $arguments += @("--max-val-batches", $MaxValBatches) }
if ($ResumeCheckpoint) { $arguments += @("--resume-checkpoint", $ResumeCheckpoint) }
python @arguments
if ($LASTEXITCODE -ne 0) { throw "Audio-motion V1.1 50-identity training failed: $LASTEXITCODE" }
