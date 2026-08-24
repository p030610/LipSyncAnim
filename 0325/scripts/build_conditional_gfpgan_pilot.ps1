param(
    [string]$OutDir = "0325\runs\conditional_gfpgan_dataset_v1",
    [string]$V8Checkpoint = "0325\runs\pose_aware_roi_generator_v8_base80_scratch\checkpoint_best.pth",
    [int]$TrainSamples = 2000,
    [int]$ValSamples = 200,
    [int]$BatchSize = 8,
    [switch]$Overwrite
)

$ErrorActionPreference = "Stop"
$env:PYTHONPATH = "$PWD\0325\src"
$common = @(
    "--probe-root", "C:\LipSyncAnim_HDTF_ProbeData",
    "--hdtf-root", "D:\LipSyncAnim_HDTF",
    "--v8-checkpoint", $V8Checkpoint,
    "--out-dir", $OutDir,
    "--batch-size", $BatchSize
)
if ($Overwrite) { $common += "--overwrite" }

python -u -m conditional_gfpgan.build_pilot @common --split train --samples $TrainSamples
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
python -u -m conditional_gfpgan.build_pilot @common --split val --samples $ValSamples
exit $LASTEXITCODE
