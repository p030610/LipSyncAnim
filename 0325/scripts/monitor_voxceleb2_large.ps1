param(
    [string]$OutputRoot = "D:\LipSyncAnim_VoxCeleb2_Large",
    [int]$Tail = 15
)

$MetadataRoot = Join-Path $OutputRoot "metadata"
$PidPath = Join-Path $MetadataRoot "download_pid.txt"
$Manifest = Join-Path $MetadataRoot "large_manifest.jsonl"
$StatusLog = Join-Path $MetadataRoot "download_status.jsonl"
$StdoutLog = Join-Path $MetadataRoot "download_stdout.log"

$PidValue = if (Test-Path -LiteralPath $PidPath) {
    [int](Get-Content -LiteralPath $PidPath -Raw)
} else {
    0
}
$Running = $PidValue -gt 0 -and $null -ne (
    Get-Process -Id $PidValue -ErrorAction SilentlyContinue
)
$Requested = if (Test-Path -LiteralPath $Manifest) {
    (Get-Content -LiteralPath $Manifest | Measure-Object -Line).Lines
} else {
    0
}
$Clips = @(
    Get-ChildItem `
        (Join-Path $OutputRoot "raw_clips") `
        -Recurse `
        -File `
        -Filter "*.mp4" `
        -ErrorAction SilentlyContinue
)
$DownloadedBytes = ($Clips | Measure-Object Length -Sum).Sum
if ($null -eq $DownloadedBytes) {
    $DownloadedBytes = 0
}
$StatusRows = if (Test-Path -LiteralPath $StatusLog) {
    (Get-Content -LiteralPath $StatusLog | Measure-Object -Line).Lines
} else {
    0
}

[pscustomobject]@{
    Running = $Running
    PID = $PidValue
    Requested = $Requested
    StatusRows = $StatusRows
    AvailableClips = $Clips.Count
    DownloadedGB = [math]::Round($DownloadedBytes / 1GB, 3)
} | Format-List

if (Test-Path -LiteralPath $StdoutLog) {
    Write-Output "Recent output:"
    Get-Content -LiteralPath $StdoutLog -Tail $Tail
}
