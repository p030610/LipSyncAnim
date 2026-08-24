param(
    [string]$OutDir = "0325\runs\pose_aware_roi_generator_v8_audio_film_scratch",
    [int]$Epochs = 80,
    [int]$BatchSize = 4,
    [int]$GradientAccumulationSteps = 1,
    [double]$AudioRankWeight = 0.1,
    [int]$AudioRankWarmupEpochs = 5,
    [int]$AudioRankRampEpochs = 5,
    [double]$SyncWeight = 0.0,
    [int]$SyncWarmupEpochs = 10,
    [string]$InitCheckpoint = "",
    [string]$ResumeCheckpoint = ""
)

$ErrorActionPreference = "Stop"
$env:PYTHONPATH = "$PWD\0325\src"
$env:PYTORCH_CUDA_ALLOC_CONF = "expandable_segments:True"

$arguments = @(
    "-m", "pose_aware_roi_generator.train_v8_audio_film",
    "--roi-root", "C:\LipSyncAnim_EC2_Restore\data\lipsync\processed\Image",
    "--geometry-root", "C:\LipSyncAnim_EC2_Restore\data\lipsync\processed\frontalized_facial81_with_only_trainsets",
    "--pose-root", "C:\LipSyncAnim_EC2_Restore\data\lipsync\processed\pose",
    "--audio-feature-root", "C:\LipSyncAnim_EC2_Restore\data\lipsync\processed\features_layer6",
    "--split-path", "0325\runs\roi_train_a3_arch_plus_independent_teeth_scalar\roi_av_clip_split_v1.json",
    "--out-dir", $OutDir,
    "--image-size", "192",
    "--base-channels", "48",
    "--audio-hidden-dim", "256",
    "--audio-contexts", "1,2,3",
    "--video-to-audio-scale", "1.6666667",
    "--source-swap-probability", "1.0",
    "--min-source-frame-gap", "8",
    "--lambda-audio-rank", $AudioRankWeight,
    "--audio-rank-warmup-epochs", $AudioRankWarmupEpochs,
    "--audio-rank-ramp-epochs", $AudioRankRampEpochs,
    "--lambda-sync", $SyncWeight,
    "--sync-warmup-epochs", $SyncWarmupEpochs,
    "--batch-size", $BatchSize,
    "--gradient-accumulation-steps", $GradientAccumulationSteps,
    "--num-workers", "4",
    "--epochs", $Epochs,
    "--lr", "0.0001",
    "--save-every", "1",
    "--amp",
    "--amp-dtype", "fp16",
    "--channels-last"
)
if ($SyncWeight -gt 0.0) {
    $arguments += @(
        "--sync-face-root", "C:\LipSyncAnim\data\processed\facial",
        "--sync-roi-metadata-root", "C:\LipSyncAnim\data\raw\Image",
        "--sync-audio-root", "C:\LipSyncAnim_EC2_Restore\data\lipsync\raw\audio",
        "--sync-mel-cache-dir", "0325\runs\latentsync_mel_cache",
        "--sync-checkpoint", "0325\checkpoints\latentsync\stable_syncnet.pt",
        "--sync-num-frames", "16",
        "--sync-source-fps", "29.97",
        "--sync-fps", "25",
        "--sync-clip-stride", "8",
        "--sync-gradient-checkpointing"
    )
}
if ($ResumeCheckpoint) {
    $arguments += @("--resume-checkpoint", $ResumeCheckpoint)
}
elseif ($InitCheckpoint -and (Test-Path -LiteralPath $InitCheckpoint)) {
    $arguments += @("--init-checkpoint", $InitCheckpoint)
}

python @arguments
