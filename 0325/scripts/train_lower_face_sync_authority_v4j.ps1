param(
    [int]$Epochs = 5,
    [int]$TrainSequences = 59,
    [int]$ValSequencesPerDomain = 10,
    [int]$BatchSize = 1,
    [int]$NumWorkers = 0,
    [int]$FrameChunk = 4,
    [string]$OutputDir = "0325\runs\lower_face_sync_authority_v4j_eligible_pilot",
    [string]$TrainCalibration = "0325\runs\lower_face_r7d_calibration\train.json",
    [string]$ValCalibration = "0325\runs\lower_face_r7d_calibration\val.json"
)

$ErrorActionPreference = "Stop"
$repo = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path
Set-Location $repo
$env:PYTHONPATH = "$repo\0325\src"
$env:PYTORCH_CUDA_ALLOC_CONF = "max_split_size_mb:128"

python 0325\scripts\train_lower_face_sync_authority_v4j.py `
    --epochs $Epochs --train-sequences $TrainSequences `
    --val-sequences-per-domain $ValSequencesPerDomain `
    --batch-size $BatchSize --num-workers $NumWorkers `
    --frame-chunk $FrameChunk --output-dir $OutputDir `
    --train-calibration $TrainCalibration --val-calibration $ValCalibration `
    --sync-weight 0.10 --sync-rank-weight 0.20

if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
