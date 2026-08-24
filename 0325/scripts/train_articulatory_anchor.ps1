param(
    [int]$Epochs = 30,
    [int]$BatchSize = 512,
    [int]$NumWorkers = 2
)

$ErrorActionPreference = "Stop"
$ProjectRoot = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path
$env:PYTHONPATH = Join-Path $ProjectRoot "0325\src"
Set-Location $ProjectRoot

python -u -m perioral_alignment.train_articulatory_anchor `
  --train-manifest "0325\runs\perioral_alignnet_dataset_v1\manifest_train.jsonl" `
  --val-manifest "0325\runs\perioral_alignnet_dataset_v1\manifest_val.jsonl" `
  --out-dir "0325\runs\articulatory_anchor_v1" `
  --epochs $Epochs `
  --batch-size $BatchSize `
  --num-workers $NumWorkers
