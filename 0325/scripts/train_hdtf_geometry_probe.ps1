param(
    [string]$DataRoot = "D:\LipSyncAnim_HDTF",
    [string]$OutDir = "0325\runs\hdtf_geometry_image_probe_v1",
    [int]$Epochs = 12,
    [int]$BatchSize = 48,
    [int]$TrainSamplesPerEpoch = 240000,
    [int]$ValSamplesPerEpoch = 12000,
    [string]$ResumeCheckpoint = ""
)

$ErrorActionPreference = "Stop"
$env:PYTHONPATH = "$PWD\0325\src"
$env:PYTORCH_CUDA_ALLOC_CONF = "expandable_segments:True"

$arguments = @(
    "-m", "pose_aware_roi_generator.train_geometry_image_probe",
    "--roi-root", "$DataRoot\processed\Image",
    "--geometry-root", "$DataRoot\processed\frontalized_facial81_with_only_trainsets",
    "--pose-root", "$DataRoot\processed\pose",
    "--split-path", "$DataRoot\splits\hdtf_identity_split_v1.json",
    "--out-dir", $OutDir,
    "--image-size", "192",
    "--base-channels", "24",
    "--batch-size", $BatchSize,
    "--train-samples-per-epoch", $TrainSamplesPerEpoch,
    "--val-samples-per-epoch", $ValSamplesPerEpoch,
    "--num-workers", "4",
    "--epochs", $Epochs,
    "--lr", "0.0002",
    "--save-every", "2",
    "--amp",
    "--amp-dtype", "fp16",
    "--channels-last"
)
if ($ResumeCheckpoint) {
    $arguments += @("--resume-checkpoint", $ResumeCheckpoint)
}

python -u @arguments
