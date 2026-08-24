param(
    [string]$DatasetDir = "0325\runs\perioral_alignnet_dataset_v1",
    [string]$OutDir = "0325\runs\perioral_alignnet_v1",
    [int]$Epochs = 10,
    [int]$BatchSize = 8,
    [int]$GradientAccumulationSteps = 1,
    [int]$NumWorkers = 2,
    [int]$TrainSamplesPerEpoch = 20000,
    [int]$ValSamples = 1000,
    [int]$BaseChannels = 40,
    [string]$ResumeCheckpoint = "",
    [switch]$NoAmp,
    [switch]$NoPerceptual
)

$ErrorActionPreference = "Stop"
$env:PYTHONPATH = "$PWD\0325\src"
$arguments = @(
    "--train-manifest", "$DatasetDir\manifest_train.jsonl",
    "--val-manifest", "$DatasetDir\manifest_val.jsonl",
    "--out-dir", $OutDir,
    "--geometry-probe-checkpoint", "0325\runs\hdtf_geometry_image_probe_frontal2d_v2\checkpoint_best.pth",
    "--epochs", $Epochs,
    "--batch-size", $BatchSize,
    "--gradient-accumulation-steps", $GradientAccumulationSteps,
    "--num-workers", $NumWorkers,
    "--train-samples-per-epoch", $TrainSamplesPerEpoch,
    "--val-samples", $ValSamples,
    "--base-channels", $BaseChannels
)
if ($ResumeCheckpoint) { $arguments += @("--resume-checkpoint", $ResumeCheckpoint) }
if ($NoAmp) { $arguments += "--no-amp" }
if ($NoPerceptual) { $arguments += "--no-perceptual" }
python -u -m perioral_alignment.train @arguments
exit $LASTEXITCODE
