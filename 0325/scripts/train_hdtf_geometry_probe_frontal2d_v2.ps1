param(
    [string]$DataRoot = "C:\LipSyncAnim_HDTF_ProbeData",
    [string]$OutDir = "0325\runs\hdtf_geometry_image_probe_frontal2d_v2",
    [int]$Epochs = 15,
    [int]$BatchSize = 160,
    [int]$TrainSamplesPerEpoch = 240000,
    [int]$ValSamplesPerEpoch = 12000,
    [int]$NumWorkers = 4,
    [string]$ResumeCheckpoint = ""
)

$ErrorActionPreference = "Stop"
$env:PYTHONPATH = "$PWD\0325\src"
if ($IsLinux) {
    $env:PYTORCH_CUDA_ALLOC_CONF = "expandable_segments:True"
} else {
    Remove-Item Env:PYTORCH_CUDA_ALLOC_CONF -ErrorAction SilentlyContinue
}

$roiRoot = "$DataRoot\processed\Image"
$geometryRoot = "$DataRoot\processed\frontalized2d_geometry81_v2"
$poseRoot = "$DataRoot\processed\pose"
$splitPath = "$DataRoot\splits\hdtf_identity_split_v1.json"
foreach ($required in @($roiRoot, $geometryRoot, $poseRoot, $splitPath)) {
    if (-not (Test-Path -LiteralPath $required)) {
        throw "Required v2 probe input not found: $required"
    }
}

$arguments = @(
    "-m", "pose_aware_roi_generator.train_geometry_image_probe",
    "--roi-root", $roiRoot,
    "--geometry-root", $geometryRoot,
    "--pose-root", $poseRoot,
    "--split-path", $splitPath,
    "--out-dir", $OutDir,
    "--image-size", "192",
    "--base-channels", "24",
    "--batch-size", $BatchSize,
    "--train-samples-per-epoch", $TrainSamplesPerEpoch,
    "--val-samples-per-epoch", $ValSamplesPerEpoch,
    "--num-workers", $NumWorkers,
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
