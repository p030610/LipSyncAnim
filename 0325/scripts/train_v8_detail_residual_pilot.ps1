param(
    [string]$HdtfRoot = "C:\LipSyncAnim_HDTF_ProbeData",
    [string]$VoxRoot = "C:\LipSyncAnim_VoxCeleb2_Work",
    [string]$BaseCheckpoint = "0325\runs\pose_aware_roi_generator_v8_hdtf_voxceleb2_pilot3\checkpoint_epoch_024.pth",
    [string]$OutDir = "0325\runs\pose_aware_roi_generator_v8_detail_residual_pilot",
    [string]$ResumeCheckpoint = "",
    [int]$Epochs = 5,
    [int]$BatchSize = 8,
    [int]$GradientAccumulationSteps = 2,
    [int]$TrainSamplesPerEpoch = 60000,
    [int]$ValSamplesPerEpoch = 6000,
    [int]$NumWorkers = 4
)

$ErrorActionPreference = "Stop"
$env:PYTHONPATH = "$PWD\0325\src"
Remove-Item Env:PYTORCH_CUDA_ALLOC_CONF -ErrorAction SilentlyContinue

foreach ($required in @(
    $BaseCheckpoint,
    "$HdtfRoot\processed\Image",
    "$HdtfRoot\processed\frontalized2d_geometry81_v2",
    "$HdtfRoot\processed\pose",
    "$HdtfRoot\processed\features_layer6",
    "$HdtfRoot\processed\roi_metadata_frontal2d_v2",
    "$HdtfRoot\splits\hdtf_identity_split_v1.json",
    "$VoxRoot\processed\Image",
    "$VoxRoot\processed\frontalized2d_geometry81_v3",
    "$VoxRoot\processed\pose",
    "$VoxRoot\processed\features_layer6",
    "$VoxRoot\processed\roi_metadata_frontal2d_v3",
    "$VoxRoot\splits\voxceleb2_identity_split_v1.json"
)) {
    if (-not (Test-Path -LiteralPath $required)) {
        throw "Required detail-training input not found: $required"
    }
}
if ($ResumeCheckpoint -and -not (Test-Path -LiteralPath $ResumeCheckpoint)) {
    throw "Resume checkpoint not found: $ResumeCheckpoint"
}

$arguments = @(
    "-u", "-m", "pose_aware_roi_generator.train_v8_detail_residual",
    "--base-checkpoint", $BaseCheckpoint,
    "--out-dir", $OutDir,
    "--roi-root", "$HdtfRoot\processed\Image",
    "--geometry-root", "$HdtfRoot\processed\frontalized2d_geometry81_v2",
    "--pose-root", "$HdtfRoot\processed\pose",
    "--audio-feature-root", "$HdtfRoot\processed\features_layer6",
    "--mouth-projection-root", "$HdtfRoot\processed\roi_metadata_frontal2d_v2",
    "--split-path", "$HdtfRoot\splits\hdtf_identity_split_v1.json",
    "--secondary-dataset-name", "voxceleb2",
    "--secondary-roi-root", "$VoxRoot\processed\Image",
    "--secondary-geometry-root", "$VoxRoot\processed\frontalized2d_geometry81_v3",
    "--secondary-pose-root", "$VoxRoot\processed\pose",
    "--secondary-audio-feature-root", "$VoxRoot\processed\features_layer6",
    "--secondary-mouth-projection-root", "$VoxRoot\processed\roi_metadata_frontal2d_v3",
    "--secondary-split-path", "$VoxRoot\splits\voxceleb2_identity_split_v1.json",
    "--secondary-mix-fraction", "0.35",
    "--secondary-rgb-quality-weighting",
    "--secondary-rgb-quality-floor", "0.25",
    "--secondary-hq-threshold", "0.999",
    "--require-mouth-projection",
    "--no-require-mouth-alignment",
    "--image-size", "192",
    "--base-channels", "48",
    "--audio-hidden-dim", "256",
    "--audio-contexts", "1,2,3",
    "--video-to-audio-scale", "2.0",
    "--geometry-scale", "0.6667",
    "--source-swap-probability", "1.0",
    "--reference-count", "5",
    "--min-source-frame-gap", "12",
    "--detail-channels", "32",
    "--detail-blocks", "4",
    "--detail-residual-scale", "0.12",
    "--detail-support-dilate", "7",
    "--detail-support-feather-kernel", "9",
    "--lambda-detail-pixel", "0.5",
    "--lambda-detail-highpass", "2.0",
    "--lambda-detail-gradient", "0.5",
    "--lambda-low-frequency-preserve", "1.0",
    "--lambda-residual-energy", "0.02",
    "--use-mouth-gan",
    "--lambda-adv", "0.003",
    "--lambda-feature-matching", "0.05",
    "--gan-warmup-epochs", "1",
    "--disc-channels", "32",
    "--disc-lr", "0.00002",
    "--mouth-gan-crop-size", "96",
    "--mouth-gan-crop-expansion", "1.5",
    "--lr", "0.0001",
    "--batch-size", $BatchSize,
    "--gradient-accumulation-steps", $GradientAccumulationSteps,
    "--train-samples-per-epoch", $TrainSamplesPerEpoch,
    "--val-samples-per-epoch", $ValSamplesPerEpoch,
    "--num-workers", $NumWorkers,
    "--epochs", $Epochs,
    "--save-every", "1",
    "--amp",
    "--amp-dtype", "fp16",
    "--channels-last"
)
if ($ResumeCheckpoint) {
    $arguments += @("--resume-checkpoint", $ResumeCheckpoint)
}

Write-Host "Frozen V8 base: $BaseCheckpoint"
Write-Host "Detail residual output: $OutDir"
Write-Host "Only the lip-confined residual head and high-pass discriminator are trainable."
python @arguments
