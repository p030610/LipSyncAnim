param(
    [string]$RepoRoot = "C:\LipSyncAnim_EC2_Restore\LipSyncAnim",
    [string]$DataRoot = "C:\LipSyncAnim_HDTF_ProbeData",
    [string]$OutDir = "C:\LipSyncAnim_ColabBundle\v8_frontal2d_v2",
    [double]$ShardSizeGiB = 2.0,
    [string]$ResumeCheckpoint = (
        "0325\runs\pose_aware_roi_generator_v8_hdtf_frontal2d_v2\" +
        "checkpoint_last.pth"
    ),
    [switch]$NoResumeCheckpoint,
    [switch]$Sha256
)

$ErrorActionPreference = "Stop"
Set-Location -LiteralPath $RepoRoot

$arguments = @(
    "0325\scripts\prepare_colab_v8_bundle.py",
    "--repo-root", $RepoRoot,
    "--data-root", $DataRoot,
    "--out-dir", $OutDir,
    "--shard-size-gib", "$ShardSizeGiB",
    "--resume-checkpoint", $ResumeCheckpoint
)
if ($NoResumeCheckpoint) {
    $arguments += "--no-resume-checkpoint"
}
if ($Sha256) {
    $arguments += "--sha256"
}

python -u @arguments
