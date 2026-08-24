param(
    [string]$HdtfRoot = "C:\LipSyncAnim_HDTF_ProbeData",
    [string]$VoxRoot = "C:\LipSyncAnim_VoxCeleb2_Work",
    [string]$OutDir = "0325\runs\pose_aware_roi_generator_v8_hdtf_voxceleb2_v1",
    [string]$GeometryProbeCheckpoint = "0325\runs\hdtf_geometry_image_probe_frontal2d_v2\checkpoint_best.pth",
    [string]$InitCheckpoint = "0325\runs\pose_aware_roi_generator_v8_hdtf_frontal2d_v2\checkpoint_best.pth",
    [string]$ResumeCheckpoint = "",
    [double]$VoxFraction = 0.35,
    [int]$Epochs = 10,
    [int]$BaseChannels = 48,
    [int]$BatchSize = 6,
    [int]$GradientAccumulationSteps = 2,
    [int]$TrainSamplesPerEpoch = 60000,
    [int]$ValSamplesPerEpoch = 6000,
    [int]$NumWorkers = 4,
    [int]$ReferenceCount = 5,
    [switch]$QualityWeighted,
    [switch]$MouthGan,
    [switch]$FreezeMotionConditioning,
    [double]$LearningRate = 0.00005,
    [double]$LambdaAudioRank = 0.1,
    [int]$AudioRankMaxSamples = 0,
    [int]$AudioRankWarmupEpochs = 0,
    [int]$AudioRankRampEpochs = 1,
    [double]$LambdaGeometryCycle = 3.0,
    [int]$GeometryCycleWarmupEpochs = 0,
    [int]$GeometryCycleRampEpochs = 1,
    [double]$LambdaAdv = 0.005,
    [double]$LambdaFeatureMatching = 0.1,
    [int]$GanWarmupEpochs = 2,
    [double]$DiscLr = 0.00002
)

$ErrorActionPreference = "Stop"
$env:PYTHONPATH = "$PWD\0325\src"
if ($IsLinux) {
    $env:PYTORCH_CUDA_ALLOC_CONF = "expandable_segments:True"
} else {
    Remove-Item Env:PYTORCH_CUDA_ALLOC_CONF -ErrorAction SilentlyContinue
}

$hdtf = @{
    Roi = "$HdtfRoot\processed\Image"
    Geometry = "$HdtfRoot\processed\frontalized2d_geometry81_v2"
    Pose = "$HdtfRoot\processed\pose"
    Audio = "$HdtfRoot\processed\features_layer6"
    Projection = "$HdtfRoot\processed\roi_metadata_frontal2d_v2"
    Split = "$HdtfRoot\splits\hdtf_identity_split_v1.json"
}
$vox = @{
    Roi = "$VoxRoot\processed\Image"
    Geometry = "$VoxRoot\processed\frontalized2d_geometry81_v3"
    Pose = "$VoxRoot\processed\pose"
    Audio = "$VoxRoot\processed\features_layer6"
    Projection = "$VoxRoot\processed\roi_metadata_frontal2d_v3"
    Split = "$VoxRoot\splits\voxceleb2_identity_split_v1.json"
}

foreach ($required in @(
    $hdtf.Roi,
    $hdtf.Geometry,
    $hdtf.Pose,
    $hdtf.Audio,
    $hdtf.Projection,
    $hdtf.Split,
    $vox.Roi,
    $vox.Geometry,
    $vox.Pose,
    $vox.Audio,
    $vox.Projection,
    $vox.Split,
    $GeometryProbeCheckpoint
)) {
    if (-not (Test-Path -LiteralPath $required)) {
        throw "Required mixed V8 input not found: $required"
    }
}
if ($ResumeCheckpoint -and -not (Test-Path -LiteralPath $ResumeCheckpoint)) {
    throw "Resume checkpoint not found: $ResumeCheckpoint"
}
if (-not $ResumeCheckpoint -and $InitCheckpoint -and -not (Test-Path -LiteralPath $InitCheckpoint)) {
    throw "Initial checkpoint not found: $InitCheckpoint"
}
if ($VoxFraction -le 0.0 -or $VoxFraction -ge 1.0) {
    throw "VoxFraction must be greater than 0 and less than 1."
}
if ($BaseChannels -lt 16 -or $BaseChannels % 8 -ne 0) {
    throw "BaseChannels must be at least 16 and divisible by 8."
}

$arguments = @(
    "-m", "pose_aware_roi_generator.train_v8_audio_film",
    "--roi-root", $hdtf.Roi,
    "--geometry-root", $hdtf.Geometry,
    "--pose-root", $hdtf.Pose,
    "--audio-feature-root", $hdtf.Audio,
    "--mouth-projection-root", $hdtf.Projection,
    "--split-path", $hdtf.Split,
    "--secondary-dataset-name", "voxceleb2",
    "--secondary-roi-root", $vox.Roi,
    "--secondary-geometry-root", $vox.Geometry,
    "--secondary-pose-root", $vox.Pose,
    "--secondary-audio-feature-root", $vox.Audio,
    "--secondary-mouth-projection-root", $vox.Projection,
    "--secondary-split-path", $vox.Split,
    "--secondary-mix-fraction", $VoxFraction,
    "--require-mouth-projection",
    "--no-require-mouth-alignment",
    "--out-dir", $OutDir,
    "--image-size", "192",
    "--base-channels", $BaseChannels,
    "--audio-hidden-dim", "256",
    "--audio-contexts", "1,2,3",
    "--video-to-audio-scale", "2.0",
    "--geometry-scale", "0.6667",
    "--source-swap-probability", "1.0",
    "--reference-count", $ReferenceCount,
    "--min-source-frame-gap", "12",
    "--lambda-audio-rank", $LambdaAudioRank,
    "--audio-rank-max-samples", $AudioRankMaxSamples,
    "--audio-rank-warmup-epochs", $AudioRankWarmupEpochs,
    "--audio-rank-ramp-epochs", $AudioRankRampEpochs,
    "--geometry-probe-checkpoint", $GeometryProbeCheckpoint,
    "--geometry-probe-base-channels", "24",
    "--lambda-geometry-cycle", $LambdaGeometryCycle,
    "--geometry-cycle-warmup-epochs", $GeometryCycleWarmupEpochs,
    "--geometry-cycle-ramp-epochs", $GeometryCycleRampEpochs,
    "--lambda-sync", "0.0",
    "--train-samples-per-epoch", $TrainSamplesPerEpoch,
    "--val-samples-per-epoch", $ValSamplesPerEpoch,
    "--batch-size", $BatchSize,
    "--gradient-accumulation-steps", $GradientAccumulationSteps,
    "--num-workers", $NumWorkers,
    "--epochs", $Epochs,
    "--lr", $LearningRate,
    "--save-every", "1",
    "--amp",
    "--amp-dtype", "fp16",
    "--channels-last"
)
if ($QualityWeighted) {
    $arguments += @(
        "--secondary-rgb-quality-weighting",
        "--secondary-rgb-quality-floor", "0.25",
        "--secondary-hq-threshold", "0.999",
        "--secondary-quality-max-upscale", "2.0",
        "--secondary-quality-lip-width", "48.0",
        "--secondary-quality-lip-height", "24.0"
    )
}
if ($MouthGan) {
    $arguments += @(
        "--use-mouth-gan",
        "--lambda-adv", $LambdaAdv,
        "--lambda-feature-matching", $LambdaFeatureMatching,
        "--gan-warmup-epochs", $GanWarmupEpochs,
        "--disc-lr", $DiscLr,
        "--disc-channels", "32",
        "--mouth-gan-crop-size", "96",
        "--mouth-gan-crop-expansion", "1.5"
    )
}
if ($FreezeMotionConditioning) {
    $arguments += "--freeze-motion-conditioning"
}
if ($ResumeCheckpoint) {
    $arguments += @("--resume-checkpoint", $ResumeCheckpoint)
} elseif ($InitCheckpoint) {
    $arguments += @("--init-checkpoint", $InitCheckpoint)
}

Write-Host "Mixed V8 training: HDTF=$([math]::Round((1.0 - $VoxFraction) * 100, 1))% VoxCeleb2=$([math]::Round($VoxFraction * 100, 1))%"
Write-Host "Output: $OutDir"
Write-Host "Architecture: base_channels=$BaseChannels, references=$ReferenceCount, image_size=192"
Write-Host "Quality weighted: $($QualityWeighted.IsPresent), mouth GAN: $($MouthGan.IsPresent), frozen motion: $($FreezeMotionConditioning.IsPresent)"
python -u @arguments
