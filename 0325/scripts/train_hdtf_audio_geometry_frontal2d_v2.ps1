param(
    [string]$DataRoot = "C:\LipSyncAnim_HDTF_ProbeData",
    [string]$OutDir = "0325\runs\hdtf_audio_geometry_frontal2d_v2",
    [int]$Epochs = 30,
    [int]$BatchSize = 512,
    [int]$TrainSamplesPerEpoch = 600000,
    [int]$ValSamplesPerEpoch = 50000,
    [int]$NumWorkers = 4,
    [string]$ResumeCheckpoint = ""
)

$ErrorActionPreference = "Stop"
$env:PYTHONPATH = "$PWD\0325\src"
$env:PYTORCH_CUDA_ALLOC_CONF = "expandable_segments:True"

$geometryMetadataRoot = "$DataRoot\processed\roi_metadata_frontal2d_v2"
$audioFeatureRoot = "$DataRoot\processed\features_layer6"
$splitPath = "$DataRoot\splits\hdtf_identity_split_v1.json"
foreach ($required in @($geometryMetadataRoot, $audioFeatureRoot, $splitPath)) {
    if (-not (Test-Path -LiteralPath $required)) {
        throw "Required v2 training input not found: $required"
    }
}

$arguments = @(
    "-m", "pose_aware_roi_generator.train_audio_geometry_v2",
    "--audio-feature-root", $audioFeatureRoot,
    "--geometry-metadata-root", $geometryMetadataRoot,
    "--split-path", $splitPath,
    "--out-dir", $OutDir,
    "--audio-contexts", "1,2,3",
    "--video-to-audio-scale", "2.0",
    "--audio-fusion", "learned_gate",
    "--batch-size", $BatchSize,
    "--train-samples-per-epoch", $TrainSamplesPerEpoch,
    "--val-samples-per-epoch", $ValSamplesPerEpoch,
    "--num-workers", $NumWorkers,
    "--epochs", $Epochs,
    "--lr", "0.0002",
    "--teeth-weight", "0.5",
    "--save-every", "2",
    "--amp",
    "--amp-dtype", "fp16"
)
if ($ResumeCheckpoint) {
    $arguments += @("--resume-checkpoint", $ResumeCheckpoint)
}

python -u @arguments
