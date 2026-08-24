param(
    [string]$SourceRoot = "D:\LipSyncAnim_HDTF",
    [string]$DestinationRoot = "C:\LipSyncAnim_HDTF_ProbeData",
    [int]$CopyThreads = 16,
    [int]$SpeedWorkers = 4
)

$ErrorActionPreference = "Stop"
$projectRoot = Split-Path (Split-Path $PSScriptRoot -Parent) -Parent

function Copy-Tree {
    param([string]$RelativePath)

    $source = Join-Path $SourceRoot $RelativePath
    $destination = Join-Path $DestinationRoot $RelativePath
    New-Item -ItemType Directory -Force -Path $destination | Out-Null
    $logName = ($RelativePath -replace '[\\/:*?"<>|]', '_') + "_v8.log"
    & robocopy $source $destination /E /COPY:DAT /DCOPY:DAT /R:2 /W:1 `
        /MT:$CopyThreads /XJ /NFL /NDL /NP `
        /LOG:"$(Join-Path $DestinationRoot $logName)"
    if ($LASTEXITCODE -ge 8) {
        throw "robocopy failed for $RelativePath with exit code $LASTEXITCODE"
    }
}

Copy-Tree "processed\features_layer6"
Copy-Tree "processed\roi_metadata"

$featureRoot = Join-Path $DestinationRoot "processed\features_layer6"
$speedRoot = Join-Path $DestinationRoot "processed\features_layer6_speed"
python "$PSScriptRoot\build_hdtf_audio_speed_cache.py" `
    --feature-root $featureRoot `
    --out-root $speedRoot `
    --workers $SpeedWorkers
if ($LASTEXITCODE -ne 0) {
    throw "Audio speed cache generation failed with exit code $LASTEXITCODE"
}

Write-Host "HDTF V8 SSD preparation complete: $DestinationRoot"
