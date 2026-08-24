param(
    [string]$Checkpoint = "0325\runs\pose_aware_roi_generator_v8_hdtf_pilot_20k_v2\checkpoint_best.pth",
    [string]$DataRoot = "C:\LipSyncAnim_HDTF_ProbeData",
    [string]$GeometryProbeCheckpoint = "0325\runs\hdtf_geometry_image_probe_v1\checkpoint_best.pth",
    [string]$OutDir = "0325\runs\pose_aware_roi_generator_v8_hdtf_pilot_20k_v2\audio_sensitivity_val",
    [ValidateSet("train", "val", "test")]
    [string]$Split = "val",
    [int]$Samples = 1024,
    [int]$BatchSize = 8,
    [int]$NumWorkers = 4,
    [int]$VisualSamples = 8
)

$ErrorActionPreference = "Stop"
$env:PYTHONPATH = "$PWD\0325\src"
$env:PYTORCH_CUDA_ALLOC_CONF = "expandable_segments:True"

$arguments = @(
    "-m", "pose_aware_roi_generator.evaluate_v8_audio_sensitivity",
    "--checkpoint", $Checkpoint,
    "--data-root", $DataRoot,
    "--geometry-probe-checkpoint", $GeometryProbeCheckpoint,
    "--out-dir", $OutDir,
    "--split-name", $Split,
    "--samples", $Samples,
    "--batch-size", $BatchSize,
    "--num-workers", $NumWorkers,
    "--visual-samples", $VisualSamples,
    "--amp",
    "--channels-last"
)

python -u @arguments
