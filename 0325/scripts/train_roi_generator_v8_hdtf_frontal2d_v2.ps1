param(
    [string]$DataRoot = "C:\LipSyncAnim_HDTF_ProbeData",
    [string]$OutDir = "0325\runs\pose_aware_roi_generator_v8_hdtf_frontal2d_v2",
    [string]$GeometryProbeCheckpoint = "0325\runs\hdtf_geometry_image_probe_frontal2d_v2\checkpoint_best.pth",
    [int]$Epochs = 30,
    [int]$BatchSize = 12,
    [int]$GradientAccumulationSteps = 1,
    [int]$TrainSamplesPerEpoch = 40000,
    [int]$ValSamplesPerEpoch = 4000,
    [int]$NumWorkers = 4,
    [int]$ReferenceCount = 5,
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
$audioRoot = "$DataRoot\processed\features_layer6"
$projectionRoot = "$DataRoot\processed\roi_metadata_frontal2d_v2"
$splitPath = "$DataRoot\splits\hdtf_identity_split_v1.json"
foreach ($required in @(
    $roiRoot,
    $geometryRoot,
    $poseRoot,
    $audioRoot,
    $projectionRoot,
    $splitPath,
    $GeometryProbeCheckpoint
)) {
    if (-not (Test-Path -LiteralPath $required)) {
        throw "Required v2 V8 input not found: $required"
    }
}

$arguments = @(
    "-m", "pose_aware_roi_generator.train_v8_audio_film",
    "--roi-root", $roiRoot,
    "--geometry-root", $geometryRoot,
    "--pose-root", $poseRoot,
    "--audio-feature-root", $audioRoot,
    "--mouth-projection-root", $projectionRoot,
    "--require-mouth-projection",
    "--no-require-mouth-alignment",
    "--split-path", $splitPath,
    "--out-dir", $OutDir,
    "--image-size", "192",
    "--base-channels", "48",
    "--audio-hidden-dim", "256",
    "--audio-contexts", "1,2,3",
    "--video-to-audio-scale", "2.0",
    "--geometry-scale", "0.6667",
    "--source-swap-probability", "1.0",
    "--reference-count", $ReferenceCount,
    "--min-source-frame-gap", "12",
    "--lambda-audio-rank", "0.1",
    "--audio-rank-warmup-epochs", "3",
    "--audio-rank-ramp-epochs", "5",
    "--geometry-probe-checkpoint", $GeometryProbeCheckpoint,
    "--geometry-probe-base-channels", "24",
    "--lambda-geometry-cycle", "3.0",
    "--geometry-cycle-warmup-epochs", "3",
    "--geometry-cycle-ramp-epochs", "5",
    "--lambda-sync", "0.0",
    "--train-samples-per-epoch", $TrainSamplesPerEpoch,
    "--val-samples-per-epoch", $ValSamplesPerEpoch,
    "--batch-size", $BatchSize,
    "--gradient-accumulation-steps", $GradientAccumulationSteps,
    "--num-workers", $NumWorkers,
    "--epochs", $Epochs,
    "--lr", "0.0001",
    "--save-every", "1",
    "--amp",
    "--amp-dtype", "fp16",
    "--channels-last"
)
if ($ResumeCheckpoint) {
    $arguments += @("--resume-checkpoint", $ResumeCheckpoint)
}

python -u @arguments
