param(
    [string]$OutputRoot = "D:\LipSyncAnim_VoxCeleb2_Pilot",
    [int]$Tail = 15
)

$PidFile = Join-Path $OutputRoot "metadata\download_pid.txt"
$StatusLog = Join-Path $OutputRoot "metadata\download_status.jsonl"
$StdoutLog = Join-Path $OutputRoot "metadata\download_stdout.log"
$Manifest = Join-Path $OutputRoot "metadata\pilot_manifest.jsonl"

$DownloaderPid = if (Test-Path -LiteralPath $PidFile) {
    [int](Get-Content -LiteralPath $PidFile)
} else {
    0
}
$Process = if ($DownloaderPid) {
    Get-Process -Id $DownloaderPid -ErrorAction SilentlyContinue
} else {
    $null
}
$Requested = if (Test-Path -LiteralPath $Manifest) {
    (Get-Content -LiteralPath $Manifest | Measure-Object -Line).Lines
} else {
    0
}
$StatusRows = if (Test-Path -LiteralPath $StatusLog) {
    @(Get-Content -LiteralPath $StatusLog | ForEach-Object { $_ | ConvertFrom-Json })
} else {
    @()
}
$Clips = @(
    Get-ChildItem -LiteralPath (Join-Path $OutputRoot "raw_clips") `
        -Filter "*.mp4" -File -Recurse -ErrorAction SilentlyContinue
)

[pscustomobject]@{
    Running = [bool]$Process
    PID = $DownloaderPid
    RequestedClips = $Requested
    ClipFiles = $Clips.Count
    AvailableSpeakers = @(
        $Clips | ForEach-Object { $_.Directory.Parent.Name } | Sort-Object -Unique
    ).Count
    DownloadedGB = [math]::Round(
        (($Clips | Measure-Object -Property Length -Sum).Sum / 1GB),
        3
    )
    StatusRows = $StatusRows.Count
    FailedAttempts = @($StatusRows | Where-Object { $_.status -match "failed" }).Count
} | Format-List

if (Test-Path -LiteralPath $StdoutLog) {
    Write-Output "[Latest downloader output]"
    Get-Content -LiteralPath $StdoutLog -Tail $Tail
}
