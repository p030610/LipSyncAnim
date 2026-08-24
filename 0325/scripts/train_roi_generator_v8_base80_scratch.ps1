param(
    [string]$HdtfRoot = "C:\LipSyncAnim_HDTF_ProbeData",
    [string]$VoxRoot = "C:\LipSyncAnim_VoxCeleb2_Work",
    [string]$OutDir = "0325\runs\pose_aware_roi_generator_v8_base80_scratch",
    [string]$GeometryProbeCheckpoint = "0325\runs\hdtf_geometry_image_probe_frontal2d_v2\checkpoint_best.pth",
    [string]$ResumeCheckpoint = "",
    [int]$Epochs = 30,
    [int]$BatchSize = 12,
    [int]$GradientAccumulationSteps = 3,
    [int]$TrainSamplesPerEpoch = 60000,
    [int]$ValSamplesPerEpoch = 6000,
    [int]$NumWorkers = 4,
    [switch]$MouthGan
)

$ErrorActionPreference = "Stop"
$launcher = Join-Path $PSScriptRoot "train_roi_generator_v8_hdtf_voxceleb2.ps1"

if (-not (Test-Path -LiteralPath $launcher)) {
    throw "Mixed-domain V8 launcher not found: $launcher"
}
if ($ResumeCheckpoint -and -not (Test-Path -LiteralPath $ResumeCheckpoint)) {
    throw "Resume checkpoint not found: $ResumeCheckpoint"
}
if (-not $ResumeCheckpoint -and (Test-Path -LiteralPath "$OutDir\history.json")) {
    throw "Output already contains history.json. Use -ResumeCheckpoint or select a new -OutDir: $OutDir"
}

$parameters = @{
    HdtfRoot = $HdtfRoot
    VoxRoot = $VoxRoot
    OutDir = $OutDir
    GeometryProbeCheckpoint = $GeometryProbeCheckpoint
    InitCheckpoint = ""
    ResumeCheckpoint = $ResumeCheckpoint
    VoxFraction = 0.35
    Epochs = $Epochs
    BaseChannels = 80
    BatchSize = $BatchSize
    GradientAccumulationSteps = $GradientAccumulationSteps
    TrainSamplesPerEpoch = $TrainSamplesPerEpoch
    ValSamplesPerEpoch = $ValSamplesPerEpoch
    NumWorkers = $NumWorkers
    ReferenceCount = 5
    QualityWeighted = $true
    LearningRate = 0.00005
    LambdaAudioRank = 0.1
    AudioRankMaxSamples = 4
    AudioRankWarmupEpochs = 2
    AudioRankRampEpochs = 3
    LambdaGeometryCycle = 3.0
    GeometryCycleWarmupEpochs = 2
    GeometryCycleRampEpochs = 3
}

if ($MouthGan) {
    $parameters.MouthGan = $true
    $parameters.LambdaAdv = 0.003
    $parameters.LambdaFeatureMatching = 0.05
    $parameters.GanWarmupEpochs = 5
    $parameters.DiscLr = 0.00002
}

Write-Host "V8 base80 scratch training (12 GB profile)"
if ($ResumeCheckpoint) {
    Write-Host "Resume checkpoint: $ResumeCheckpoint"
} else {
    Write-Host "Random initialization: enabled"
}
Write-Host "Effective batch: $($BatchSize * $GradientAccumulationSteps)"
Write-Host "Mouth GAN: $($MouthGan.IsPresent)"
& $launcher @parameters
if ($LASTEXITCODE -ne 0) {
    exit $LASTEXITCODE
}
