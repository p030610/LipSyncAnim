param(
    [ValidateSet("all", "base", "repair")]
    [string]$Phase = "all"
)

$ErrorActionPreference = "Stop"
$repo = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path
Set-Location $repo
$env:PYTHONPATH = "$repo\0325\src;$repo\0325\scripts"
$env:PYTORCH_CUDA_ALLOC_CONF = "max_split_size_mb:128"

$baseOut = "0325\runs\lower_face_temporal_authority_v4k_expanded"
$repairOut = "0325\runs\lower_face_temporal_authority_v4k_hdtf_repair"

if ($Phase -in @("all", "base")) {
    python 0325\scripts\train_lower_face_temporal_authority_v4k.py `
        --epochs 6 --train-sequences 173 --val-sequences-per-domain 10 `
        --base-channels 16 --frame-chunk 4 --learning-rate 0.00005 `
        --residual-scale 0.04 --reconstruction-weight 1.0 `
        --preservation-weight 0.5 --audio-rank-weight 2.0 `
        --temporal-weight 0.10 --sync-weight 0.07 --sync-rank-weight 0.10 `
        --output-dir $baseOut
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}

if ($Phase -in @("all", "repair")) {
    $resume = "$baseOut\checkpoint_last.pth"
    if (-not (Test-Path $resume)) { throw "Missing base-stage checkpoint: $resume" }
    python 0325\scripts\train_lower_face_temporal_authority_v4k.py `
        --epochs 5 --resume-checkpoint $resume `
        --train-sequences 173 --val-sequences-per-domain 10 --frame-chunk 4 `
        --learning-rate 0.00003 --reconstruction-weight 1.0 `
        --preservation-weight 0.75 --audio-rank-weight 2.0 `
        --temporal-weight 0.10 --sync-weight 0.10 --sync-rank-weight 0.30 `
        --hdtf-sync-multiplier 3.0 --output-dir $repairOut
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}
