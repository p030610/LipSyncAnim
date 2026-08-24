param(
    [string]$InitCheckpoint = "0325\runs\pose_aware_roi_generator_v8_hdtf_voxceleb2_pilot3\checkpoint_epoch_024.pth",
    [string]$OutDir = "0325\runs\pose_aware_roi_generator_v8_hdtf_voxceleb2_sharpness_pilot",
    [int]$Epochs = 5,
    [int]$BatchSize = 6,
    [int]$GradientAccumulationSteps = 2,
    [int]$TrainSamplesPerEpoch = 60000,
    [int]$ValSamplesPerEpoch = 6000,
    [int]$NumWorkers = 4
)

$ErrorActionPreference = "Stop"
$script = Join-Path $PSScriptRoot "train_roi_generator_v8_hdtf_voxceleb2.ps1"

& $script `
    -InitCheckpoint $InitCheckpoint `
    -OutDir $OutDir `
    -Epochs $Epochs `
    -BatchSize $BatchSize `
    -GradientAccumulationSteps $GradientAccumulationSteps `
    -TrainSamplesPerEpoch $TrainSamplesPerEpoch `
    -ValSamplesPerEpoch $ValSamplesPerEpoch `
    -NumWorkers $NumWorkers `
    -QualityWeighted `
    -MouthGan `
    -FreezeMotionConditioning `
    -LambdaAdv 0.005 `
    -LambdaFeatureMatching 0.1 `
    -GanWarmupEpochs 2 `
    -DiscLr 0.00002

