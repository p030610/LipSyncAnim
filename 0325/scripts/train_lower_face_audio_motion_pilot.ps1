param(
    [int]$Epochs = 10,
    [int]$BatchSize = 16,
    [int]$NumWorkers = 2,
    [string]$OutDir = "0325\runs\lower_face_audio_motion_v1_pilot",
    [string]$ResumeCheckpoint = ""
)

$ErrorActionPreference = "Stop"
$env:PYTHONPATH = "$PWD\0325\src"
$arguments = @(
  "-u", "-m", "lower_face_generator.train_audio_motion",
  "--out-dir", $OutDir,
  "--epochs", $Epochs,
  "--batch-size", $BatchSize,
  "--num-workers", $NumWorkers
)
if ($ResumeCheckpoint) { $arguments += @("--resume-checkpoint", $ResumeCheckpoint) }
python @arguments
if ($LASTEXITCODE -ne 0) { throw "Audio-motion pilot failed: $LASTEXITCODE" }
