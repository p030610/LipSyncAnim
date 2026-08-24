param(
    [int]$Epochs = 10,
    [int]$BatchSize = 16,
    [int]$NumWorkers = 2,
    [string]$OutDir = "0325\runs\lower_face_audio_motion_v11_pilot",
    [string]$ResumeCheckpoint = ""
)

$ErrorActionPreference = "Stop"
$env:PYTHONPATH = "$PWD\0325\src"
$arguments = @(
  "-u", "-m", "lower_face_generator.train_audio_motion_v11",
  "--out-dir", $OutDir,
  "--epochs", $Epochs,
  "--batch-size", $BatchSize,
  "--num-workers", $NumWorkers,
  "--model-dim", 192,
  "--conv-layers", 3,
  "--transformer-layers", 3,
  "--attention-heads", 6
)
if ($ResumeCheckpoint) { $arguments += @("--resume-checkpoint", $ResumeCheckpoint) }
python @arguments
if ($LASTEXITCODE -ne 0) { throw "Audio-motion V1.1 pilot failed: $LASTEXITCODE" }
