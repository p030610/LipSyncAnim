param(
    [string]$DataRoot = "D:\LipSyncAnim_HDTF",
    [string]$OutDir = "0325\runs\pose_aware_roi_generator_v8_hdtf",
    [string]$GeometryProbeCheckpoint = "0325\runs\hdtf_geometry_image_probe_v1\checkpoint_best.pth",
    [int]$Epochs = 30,
    [int]$BatchSize = 2,
    [int]$GradientAccumulationSteps = 4,
    [int]$TrainSamplesPerEpoch = 240000,
    [int]$ValSamplesPerEpoch = 12000,
    [double]$AudioRankWeight = 0.1,
    [int]$AudioRankWarmupEpochs = 3,
    [int]$AudioRankRampEpochs = 5,
    [double]$GeometryCycleWeight = 3.0,
    [int]$GeometryCycleWarmupEpochs = 3,
    [int]$GeometryCycleRampEpochs = 5,
    [double]$SyncWeight = 0.0,
    [int]$NumWorkers = 4,
    [int]$ReferenceCount = 5,
    [string]$ResumeCheckpoint = ""
)

$ErrorActionPreference = "Stop"
$env:PYTHONPATH = "$PWD\0325\src"
$env:PYTORCH_CUDA_ALLOC_CONF = "expandable_segments:True"

if (-not (Test-Path -LiteralPath $GeometryProbeCheckpoint)) {
    throw "Geometry probe checkpoint not found: $GeometryProbeCheckpoint"
}

$arguments = @(
    "-m", "pose_aware_roi_generator.train_v8_audio_film",
    "--roi-root", "$DataRoot\processed\Image",
    "--geometry-root", "$DataRoot\processed\frontalized_facial81_with_only_trainsets",
    "--pose-root", "$DataRoot\processed\pose",
    "--audio-feature-root", "$DataRoot\processed\features_layer6",
    "--mouth-alignment-root", "$DataRoot\processed\roi_metadata",
    "--require-mouth-alignment",
    "--split-path", "$DataRoot\splits\hdtf_identity_split_v1.json",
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
    "--lambda-audio-rank", $AudioRankWeight,
    "--audio-rank-warmup-epochs", $AudioRankWarmupEpochs,
    "--audio-rank-ramp-epochs", $AudioRankRampEpochs,
    "--geometry-probe-checkpoint", $GeometryProbeCheckpoint,
    "--geometry-probe-base-channels", "24",
    "--lambda-geometry-cycle", $GeometryCycleWeight,
    "--geometry-cycle-warmup-epochs", $GeometryCycleWarmupEpochs,
    "--geometry-cycle-ramp-epochs", $GeometryCycleRampEpochs,
    "--lambda-sync", $SyncWeight,
    "--sync-warmup-epochs", "5",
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
if ($SyncWeight -gt 0.0) {
    $arguments += @(
        "--sync-face-root", "$DataRoot\processed\facial",
        "--sync-roi-metadata-root", "$DataRoot\processed\roi_metadata",
        "--sync-audio-root", "$DataRoot\raw\audio",
        "--sync-mel-cache-dir", "$DataRoot\cache\latentsync_mel",
        "--sync-checkpoint", "0325\checkpoints\latentsync\stable_syncnet.pt",
        "--sync-num-frames", "16",
        "--sync-source-fps", "25",
        "--sync-fps", "25",
        "--sync-clip-stride", "8",
        "--sync-gradient-checkpointing"
    )
}
if ($ResumeCheckpoint) {
    $arguments += @("--resume-checkpoint", $ResumeCheckpoint)
}

python @arguments
