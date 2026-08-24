param(
    [ValidateSet("all", "visual", "sync")]
    [string]$Phase = "all",
    [string]$DatasetDir = "0325\runs\conditional_gfpgan_dataset_v2_pilot10k_nvme",
    [string]$RunRoot = "0325\runs\conditional_gfpgan_v2_fast",
    [int]$VisualEpochs = 3,
    [int]$SyncEpochs = 2,
    [int]$TrainSamplesPerEpoch = 2500,
    [int]$ValSamples = 250,
    [int]$BatchSize = 3,
    [int]$GradientAccumulationSteps = 3,
    [int]$NumWorkers = 2,
    [int]$SyncNumWorkers = 2
)

$ErrorActionPreference = "Stop"
$visualOut = "${RunRoot}_stage_a_visual"
$syncOut = "${RunRoot}_stage_b_sync"
$visualBest = "$visualOut\checkpoint_best.pth"
$launcher = Join-Path $PSScriptRoot "train_conditional_gfpgan_v2.ps1"
$common = @{
    DatasetDir = $DatasetDir
    Stage = "adapters"
    BatchSize = $BatchSize
    GradientAccumulationSteps = $GradientAccumulationSteps
    NumWorkers = $NumWorkers
    PrefetchFactor = 4
    SyncNumWorkers = $SyncNumWorkers
    SyncPrefetchFactor = 2
    SyncFrameChunk = 4
    TrainSamplesPerEpoch = $TrainSamplesPerEpoch
    ValSamples = $ValSamples
    LearningRate = 0.0001
    SyncHdtfRoot = "C:\LipSyncAnim_HDTF_Cache"
    SyncTrainClips = 2000
    SyncValClips = 8
}

if ($Phase -in @("all", "visual")) {
    Write-Host "Stage A: visual/condition adapters, no 16-frame SyncNet"
    & $launcher @common `
        -OutDir $visualOut `
        -Epochs $VisualEpochs `
        -RankEvery 8 `
        -SyncWeight 0 `
        -SyncRankWeight 0 `
        -SyncInputRankWeight 0 `
        -SyncReconstructionWeight 0
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}

if ($Phase -in @("all", "sync")) {
    if (-not (Test-Path $visualBest)) {
        throw "Stage A checkpoint is missing: $visualBest"
    }
    Write-Host "Stage B: sparse 16-frame SyncNet fine-tuning"
    & $launcher @common `
        -OutDir $syncOut `
        -Epochs $SyncEpochs `
        -InitCheckpoint $visualBest `
        -RankEvery 8 `
        -SyncEvery 64 `
        -SyncCounterfactualEvery 16 `
        -SyncWeight 0.10 `
        -SyncRankWeight 0.10 `
        -SyncInputRankWeight 0.10 `
        -SyncReconstructionWeight 1.0
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}

Write-Host "Training workflow complete."
Write-Host "Visual checkpoint: $visualBest"
Write-Host "Final Sync checkpoint: $syncOut\checkpoint_best.pth"
