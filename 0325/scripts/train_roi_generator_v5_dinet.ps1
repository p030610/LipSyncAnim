param(
    [string]$OutDir = "0325\runs\pose_aware_roi_generator_v5_dinet",
    [int]$Epochs = 40,
    [int]$BatchSize = 8,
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
    "--out-dir", $OutDir,
    "--image-size", "192",
    "--base-channels", "48",
    "--batch-size", $BatchSize,
    "--num-workers", "4",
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
python @arguments
