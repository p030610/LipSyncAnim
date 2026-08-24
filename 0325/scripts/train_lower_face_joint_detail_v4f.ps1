param(
    [int]$Epochs = 2,
    [int]$SamplesPerEpoch = 10000,
    [int]$ValSamplesPerIdentity = 12,
    [int]$BatchSize = 2,
    [int]$NumWorkers = 2,
    [double]$DetailLearningRate = 0.0001,
    [double]$PretrainedLearningRate = 0.00002,
    [double]$PerceptualWeight = 0.04,
    [int]$PerceptualEvery = 4,
    [string]$OutputDir = "0325\runs\lower_face_joint_detail_v4f_pilot"
)

$ErrorActionPreference = "Stop"
$repo = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path
Set-Location $repo
$env:PYTHONPATH = "$repo\0325\src"
$env:PYTORCH_CUDA_ALLOC_CONF = "max_split_size_mb:128"

python 0325\scripts\train_lower_face_identity_detail_v4e.py `
    --detail-checkpoint 0325\runs\lower_face_identity_detail_v4e_pilot\checkpoint_best.pth `
    --epochs $Epochs `
    --samples-per-epoch $SamplesPerEpoch `
    --val-samples-per-identity $ValSamplesPerIdentity `
    --batch-size $BatchSize `
    --num-workers $NumWorkers `
    --learning-rate $DetailLearningRate `
    --pretrained-learning-rate $PretrainedLearningRate `
    --perceptual-weight $PerceptualWeight `
    --perceptual-every $PerceptualEvery `
    --output-dir $OutputDir

if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
