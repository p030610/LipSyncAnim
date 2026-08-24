param(
    [string]$Checkpoint = "0325\runs\hdtf_geometry_image_probe_v1\checkpoint_best.pth",
    [string]$DataRoot = "C:\LipSyncAnim_HDTF_ProbeData",
    [string]$AlignmentRoot = "D:\LipSyncAnim_HDTF\processed\roi_metadata",
    [string]$OutDir = "0325\runs\hdtf_geometry_image_probe_v1\evaluation_test",
    [ValidateSet("train", "val", "test")]
    [string]$Split = "test",
    [int]$Samples = 12000,
    [int]$BatchSize = 96,
    [int]$NumWorkers = 4,
    [int]$VisualSamples = 8
)

$ErrorActionPreference = "Stop"
$env:PYTHONPATH = "$PWD\0325\src"
$env:PYTORCH_CUDA_ALLOC_CONF = "expandable_segments:True"

$arguments = @(
    "-m", "pose_aware_roi_generator.evaluate_geometry_image_probe",
    "--checkpoint", $Checkpoint,
    "--roi-root", "$DataRoot\processed\Image",
    "--geometry-root", "$DataRoot\processed\frontalized_facial81_with_only_trainsets",
    "--pose-root", "$DataRoot\processed\pose",
    "--split-path", "$DataRoot\splits\hdtf_identity_split_v1.json",
    "--alignment-root", $AlignmentRoot,
    "--split-name", $Split,
    "--out-dir", $OutDir,
    "--image-size", "192",
    "--samples", $Samples,
    "--batch-size", $BatchSize,
    "--num-workers", $NumWorkers,
    "--visual-samples", $VisualSamples,
    "--amp",
    "--channels-last"
)

python -u @arguments
