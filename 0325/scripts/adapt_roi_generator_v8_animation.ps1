param(
    [string]$HdtfCheckpoint = "0325\runs\pose_aware_roi_generator_v8_hdtf\checkpoint_best.pth",
    [string]$OutDir = "0325\runs\pose_aware_roi_generator_v8_hdtf_animation_adapt",
    [string]$AnimationGeometryProbe = "0325\runs\geometry_image_probe_spatial_v2\checkpoint_best.pth",
    [int]$Epochs = 20,
    [int]$BatchSize = 4,
    [string]$ResumeCheckpoint = ""
)

$ErrorActionPreference = "Stop"
$env:PYTHONPATH = "$PWD\0325\src"
$env:PYTORCH_CUDA_ALLOC_CONF = "expandable_segments:True"

if (-not (Test-Path -LiteralPath $HdtfCheckpoint)) {
    throw "HDTF V8 checkpoint not found: $HdtfCheckpoint"
}
if (-not (Test-Path -LiteralPath $AnimationGeometryProbe)) {
    throw "Animation geometry probe not found: $AnimationGeometryProbe"
}

$arguments = @(
    "-m", "pose_aware_roi_generator.train_v8_audio_film",
    "--roi-root", "C:\LipSyncAnim_EC2_Restore\data\lipsync\processed\Image",
    "--geometry-root", "C:\LipSyncAnim_EC2_Restore\data\lipsync\processed\frontalized_facial81_with_only_trainsets",
    "--pose-root", "C:\LipSyncAnim_EC2_Restore\data\lipsync\processed\pose",
    "--audio-feature-root", "C:\LipSyncAnim_EC2_Restore\data\lipsync\processed\features_layer6",
    "--split-path", "0325\runs\roi_train_a3_arch_plus_independent_teeth_scalar\roi_av_clip_split_v1.json",
    "--out-dir", $OutDir,
    "--init-checkpoint", $HdtfCheckpoint,
    "--freeze-motion-conditioning",
    "--geometry-probe-checkpoint", $AnimationGeometryProbe,
    "--lambda-geometry-cycle", "2.0",
    "--geometry-cycle-warmup-epochs", "0",
    "--geometry-cycle-ramp-epochs", "3",
    "--image-size", "192",
    "--base-channels", "48",
    "--audio-hidden-dim", "256",
    "--audio-contexts", "1,2,3",
    "--video-to-audio-scale", "1.6666667",
    "--geometry-scale", "0.6667",
    "--source-swap-probability", "1.0",
    "--lambda-audio-rank", "0.1",
    "--audio-rank-warmup-epochs", "0",
    "--audio-rank-ramp-epochs", "3",
    "--batch-size", $BatchSize,
    "--num-workers", "4",
    "--epochs", $Epochs,
    "--lr", "0.00005",
    "--save-every", "1",
    "--amp",
    "--amp-dtype", "fp16",
    "--channels-last"
)
if ($ResumeCheckpoint) {
    $arguments = $arguments | Where-Object { $_ -ne "--init-checkpoint" -and $_ -ne $HdtfCheckpoint }
    $arguments += @("--resume-checkpoint", $ResumeCheckpoint)
}

python @arguments
