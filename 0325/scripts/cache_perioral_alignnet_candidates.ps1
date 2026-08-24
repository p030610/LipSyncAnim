param(
    [string]$SourceDatasetDir = "0325\runs\conditional_gfpgan_dataset_v2_pilot10k_nvme",
    [string]$OutDir = "0325\runs\perioral_alignnet_dataset_v1",
    [string]$ConditionalCheckpoint = "0325\runs\conditional_gfpgan_v2_fast_stage_b_sync\checkpoint_best.pth",
    [int]$TrainSamples = 10000,
    [int]$ValSamples = 1000,
    [int]$BatchSize = 1
)

$ErrorActionPreference = "Stop"
$env:PYTHONPATH = "$PWD\0325\src;$PWD\0325\vendor\videoretalking\GFPGAN"
python -u -m perioral_alignment.cache_candidates `
    --manifest "$SourceDatasetDir\manifest_train.jsonl" `
    --checkpoint $ConditionalCheckpoint `
    --out-dir $OutDir `
    --max-samples $TrainSamples `
    --batch-size $BatchSize
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
python -u -m perioral_alignment.cache_candidates `
    --manifest "$SourceDatasetDir\manifest_val.jsonl" `
    --checkpoint $ConditionalCheckpoint `
    --out-dir $OutDir `
    --max-samples $ValSamples `
    --batch-size $BatchSize
exit $LASTEXITCODE
