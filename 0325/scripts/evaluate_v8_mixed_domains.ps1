param(
    [Parameter(Mandatory = $true)]
    [string]$Checkpoint,
    [string]$HdtfRoot = "C:\LipSyncAnim_HDTF_ProbeData",
    [string]$VoxRoot = "C:\LipSyncAnim_VoxCeleb2_Work",
    [string]$OutDir = "0325\runs\v8_mixed_domain_evaluation",
    [int]$ValSamplesPerEpoch = 6000,
    [int]$BatchSize = 6,
    [int]$NumWorkers = 4
)

$ErrorActionPreference = "Stop"
$env:PYTHONPATH = "$PWD\0325\src"
Remove-Item Env:PYTORCH_CUDA_ALLOC_CONF -ErrorAction SilentlyContinue

if (-not (Test-Path -LiteralPath $Checkpoint)) {
    throw "Checkpoint not found: $Checkpoint"
}

python -u -m pose_aware_roi_generator.train_v8_audio_film `
    --roi-root "$HdtfRoot\processed\Image" `
    --geometry-root "$HdtfRoot\processed\frontalized2d_geometry81_v2" `
    --pose-root "$HdtfRoot\processed\pose" `
    --audio-feature-root "$HdtfRoot\processed\features_layer6" `
    --mouth-projection-root "$HdtfRoot\processed\roi_metadata_frontal2d_v2" `
    --split-path "$HdtfRoot\splits\hdtf_identity_split_v1.json" `
    --secondary-dataset-name voxceleb2 `
    --secondary-roi-root "$VoxRoot\processed\Image" `
    --secondary-geometry-root "$VoxRoot\processed\frontalized2d_geometry81_v3" `
    --secondary-pose-root "$VoxRoot\processed\pose" `
    --secondary-audio-feature-root "$VoxRoot\processed\features_layer6" `
    --secondary-mouth-projection-root "$VoxRoot\processed\roi_metadata_frontal2d_v3" `
    --secondary-split-path "$VoxRoot\splits\voxceleb2_identity_split_v1.json" `
    --secondary-mix-fraction 0.35 `
    --secondary-rgb-quality-weighting `
    --require-mouth-projection `
    --no-require-mouth-alignment `
    --out-dir $OutDir `
    --eval-only `
    --eval-checkpoint $Checkpoint `
    --reference-count 5 `
    --audio-contexts 1,2,3 `
    --video-to-audio-scale 2.0 `
    --geometry-scale 0.6667 `
    --base-channels 48 `
    --val-samples-per-epoch $ValSamplesPerEpoch `
    --batch-size $BatchSize `
    --num-workers $NumWorkers `
    --lambda-geometry-cycle 0.0 `
    --lambda-audio-rank 0.0 `
    --lambda-perceptual 0.0 `
    --lambda-sync 0.0 `
    --amp `
    --amp-dtype fp16 `
    --channels-last
