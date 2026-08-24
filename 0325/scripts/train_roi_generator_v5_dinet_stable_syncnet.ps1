param(
    [string]$OutDir = "0325\runs\pose_aware_roi_generator_v5_dinet_stable_syncnet",
    [string]$InitCheckpoint = "0325\runs\pose_aware_roi_generator_v5_dinet\checkpoint_best.pth",
    [int]$Epochs = 15,
    [int]$BatchSize = 1,
    [int]$GradientAccumulationSteps = 4,
    [double]$SyncWeight = 0.05,
    [string]$ResumeCheckpoint = ""
)

$ErrorActionPreference = "Stop"
$env:PYTHONPATH = "$PWD\0325\src"
$env:PYTORCH_CUDA_ALLOC_CONF = "expandable_segments:True"

$arguments = @(
    "-m", "pose_aware_roi_generator.train_v5_dinet",
    "--roi-root", "C:\LipSyncAnim_EC2_Restore\data\lipsync\processed\Image",
    "--geometry-root", "C:\LipSyncAnim_EC2_Restore\data\lipsync\processed\frontalized_facial81_with_only_trainsets",
    "--pose-root", "C:\LipSyncAnim_EC2_Restore\data\lipsync\processed\pose",
    "--split-path", "0325\runs\roi_train_a3_arch_plus_independent_teeth_scalar\roi_av_clip_split_v1.json",
    "--sync-face-root", "C:\LipSyncAnim\data\processed\facial",
    "--sync-roi-metadata-root", "C:\LipSyncAnim\data\raw\Image",
    "--sync-audio-root", "C:\LipSyncAnim_EC2_Restore\data\lipsync\raw\audio",
    "--sync-mel-cache-dir", "0325\runs\latentsync_mel_cache",
    "--sync-checkpoint", "0325\checkpoints\latentsync\stable_syncnet.pt",
    "--out-dir", $OutDir,
    "--image-size", "192",
    "--base-channels", "48",
    "--batch-size", $BatchSize,
    "--gradient-accumulation-steps", $GradientAccumulationSteps,
    "--num-workers", "2",
    "--epochs", $Epochs,
    "--lr", "0.00002",
    "--lambda-sync", $SyncWeight,
    "--sync-warmup-epochs", "3",
    "--sync-num-frames", "16",
    "--sync-source-fps", "29.97",
    "--sync-fps", "25",
    "--sync-clip-stride", "8",
    "--sync-gradient-checkpointing",
    "--save-every", "1",
    "--amp",
    "--amp-dtype", "fp16",
    "--channels-last"
)

if ($ResumeCheckpoint) {
    $arguments += @("--resume-checkpoint", $ResumeCheckpoint)
} elseif ($InitCheckpoint) {
    $arguments += @("--init-checkpoint", $InitCheckpoint)
}

python @arguments
