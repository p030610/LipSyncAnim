param(
    [string]$DatasetDir = "0325\runs\conditional_gfpgan_dataset_v1",
    [string]$OutDir = "0325\runs\conditional_gfpgan_enhancer_v1",
    [ValidateSet("adapters", "sft", "decoder_high")]
    [string]$Stage = "adapters",
    [int]$Epochs = 3,
    [int]$BatchSize = 1,
    [int]$GradientAccumulationSteps = 4,
    [int]$NumWorkers = 0,
    [double]$LearningRate = 0.0001,
    [string]$InitCheckpoint = "",
    [string]$ResumeCheckpoint = ""
)

$ErrorActionPreference = "Stop"
$env:PYTHONPATH = "$PWD\0325\src;$PWD\0325\vendor\videoretalking\GFPGAN"
$arguments = @(
    "--train-manifest", "$DatasetDir\manifest_train.jsonl",
    "--val-manifest", "$DatasetDir\manifest_val.jsonl",
    "--out-dir", $OutDir,
    "--vendor-root", "0325\vendor\videoretalking\GFPGAN",
    "--gfpgan-checkpoint", "C:\VideoRetalking\checkpoints\GFPGANv1.3.pth",
    "--geometry-probe-checkpoint", "0325\runs\hdtf_geometry_image_probe_frontal2d_v2\checkpoint_best.pth",
    "--stage", $Stage,
    "--epochs", $Epochs,
    "--batch-size", $BatchSize,
    "--gradient-accumulation-steps", $GradientAccumulationSteps,
    "--num-workers", $NumWorkers,
    "--lr", $LearningRate
)
if ($InitCheckpoint) { $arguments += @("--init-checkpoint", $InitCheckpoint) }
if ($ResumeCheckpoint) { $arguments += @("--resume-checkpoint", $ResumeCheckpoint) }

python -u -m conditional_gfpgan.train @arguments
exit $LASTEXITCODE
