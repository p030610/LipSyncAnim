param(
    [string]$DatasetDir = "0325\runs\conditional_gfpgan_dataset_v2_pilot",
    [string]$OutDir = "0325\runs\conditional_gfpgan_enhancer_v2_pilot",
    [ValidateSet("adapters", "sft", "decoder_high")]
    [string]$Stage = "adapters",
    [int]$Epochs = 5,
    [int]$BatchSize = 1,
    [int]$GradientAccumulationSteps = 8,
    [int]$NumWorkers = 0,
    [int]$PrefetchFactor = 4,
    [int]$SyncNumWorkers = 2,
    [int]$SyncPrefetchFactor = 2,
    [int]$SyncFrameChunk = 4,
    [int]$TrainSamplesPerEpoch = 2500,
    [int]$ValSamples = 250,
    [double]$LearningRate = 0.0001,
    [int]$RankEvery = 2,
    [double]$RankMargin = 0.002,
    [double]$SyncWeight = 0.10,
    [double]$SyncRankWeight = 0.10,
    [double]$SyncInputRankWeight = 0.10,
    [double]$SyncReconstructionWeight = 1.0,
    [int]$SyncEvery = 8,
    [int]$SyncTrainClips = 2000,
    [int]$SyncValClips = 8,
    [int]$SyncClipStride = 8,
    [double]$SyncRankMargin = 0.05,
    [int]$SyncCounterfactualEvery = 4,
    [string]$SyncProbeRoot = "C:\LipSyncAnim_HDTF_ProbeData",
    [string]$SyncHdtfRoot = "D:\LipSyncAnim_HDTF",
    [string]$InitCheckpoint = "",
    [string]$ResumeCheckpoint = "",
    [switch]$NoAmp,
    [switch]$NoChannelsLast,
    [switch]$NoFusedOptimizer
)

$ErrorActionPreference = "Stop"
$env:PYTHONPATH = "$PWD\0325\src;$PWD\0325\vendor\videoretalking\GFPGAN"
$arguments = @(
    "--train-manifest", "$DatasetDir\manifest_train.jsonl",
    "--val-manifest", "$DatasetDir\manifest_val.jsonl",
    "--out-dir", $OutDir,
    "--vendor-root", "0325\vendor\videoretalking\GFPGAN",
    "--gfpgan-checkpoint", "C:\VideoRetalking\checkpoints\GFPGANv1.3.pth",
    "--geometry-probe-checkpoint", "0325\runs\hdtf_geometry_image_probe_frontal2d_v2\checkpoint_best.pth",
    "--stage", $Stage,
    "--epochs", $Epochs,
    "--batch-size", $BatchSize,
    "--gradient-accumulation-steps", $GradientAccumulationSteps,
    "--num-workers", $NumWorkers,
    "--prefetch-factor", $PrefetchFactor,
    "--sync-num-workers", $SyncNumWorkers,
    "--sync-prefetch-factor", $SyncPrefetchFactor,
    "--sync-frame-chunk", $SyncFrameChunk,
    "--train-samples-per-epoch", $TrainSamplesPerEpoch,
    "--val-samples", $ValSamples,
    "--lr", $LearningRate,
    "--rank-every", $RankEvery,
    "--rank-margin", $RankMargin,
    "--sync-checkpoint", "0325\checkpoints\latentsync\stable_syncnet.pt",
    "--sync-probe-root", $SyncProbeRoot,
    "--sync-hdtf-root", $SyncHdtfRoot,
    "--sync-every", $SyncEvery,
    "--sync-train-clips", $SyncTrainClips,
    "--sync-val-clips", $SyncValClips,
    "--sync-clip-stride", $SyncClipStride,
    "--sync-rank-margin", $SyncRankMargin,
    "--sync-counterfactual-every", $SyncCounterfactualEvery,
    "--lambda-sync", $SyncWeight,
    "--lambda-sync-rank", $SyncRankWeight,
    "--lambda-sync-input-rank", $SyncInputRankWeight,
    "--lambda-sync-recon", $SyncReconstructionWeight
)
if ($InitCheckpoint -and $ResumeCheckpoint) {
    throw "Use either InitCheckpoint for a new stage or ResumeCheckpoint for the same run, not both."
}
if ($InitCheckpoint) { $arguments += @("--init-checkpoint", $InitCheckpoint) }
if ($ResumeCheckpoint) { $arguments += @("--resume-checkpoint", $ResumeCheckpoint) }
if ($NoAmp) { $arguments += "--no-amp" }
if ($NoChannelsLast) { $arguments += "--no-channels-last" }
if ($NoFusedOptimizer) { $arguments += "--no-fused-optimizer" }

python -u -m conditional_gfpgan.train_v2 @arguments
exit $LASTEXITCODE
