param(
    [string]$SourceRoot = "D:\LipSyncAnim_HDTF",
    [string]$DestinationRoot = "C:\LipSyncAnim_HDTF_ProbeData",
    [int]$Threads = 32
)

$ErrorActionPreference = "Stop"
New-Item -ItemType Directory -Force -Path $DestinationRoot | Out-Null

function Copy-Tree {
    param(
        [string]$RelativePath,
        [string[]]$FileFilter = @()
    )

    $source = Join-Path $SourceRoot $RelativePath
    $destination = Join-Path $DestinationRoot $RelativePath
    New-Item -ItemType Directory -Force -Path $destination | Out-Null
    $logName = ($RelativePath -replace '[\\/:*?"<>|]', '_') + ".log"
    $arguments = @(
        $source,
        $destination
    )
    if ($FileFilter.Count -gt 0) {
        $arguments += $FileFilter
    }
    $arguments += @(
        "/E",
        "/COPY:DAT",
        "/DCOPY:DAT",
        "/R:2",
        "/W:1",
        "/MT:$Threads",
        "/XJ",
        "/NFL",
        "/NDL",
        "/NP",
        "/LOG:$(Join-Path $DestinationRoot $logName)"
    )
    Write-Host "Copying $RelativePath"
    & robocopy @arguments
    if ($LASTEXITCODE -ge 8) {
        throw "robocopy failed for $RelativePath with exit code $LASTEXITCODE"
    }
}

Copy-Tree "processed\Image"
Copy-Tree "processed\frontalized_facial81_with_only_trainsets"
Copy-Tree "processed\pose"
Copy-Tree "processed\roi_metadata" @("_COMPLETE.json")
Copy-Tree "splits" @("hdtf_identity_split_v1.json")

Write-Host "HDTF probe SSD copy complete: $DestinationRoot"
