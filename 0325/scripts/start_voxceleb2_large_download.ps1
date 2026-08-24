param(
    [string]$OutputRoot = "D:\LipSyncAnim_VoxCeleb2_Large",
    [int]$Speakers = 1000,
    [int]$VideosPerSpeaker = 10,
    [int]$Workers = 6,
    [string]$CookiesFromBrowser = ""
)

$ErrorActionPreference = "Stop"
$Runner = Join-Path $PSScriptRoot "run_voxceleb2_large_download.ps1"
$MetadataRoot = Join-Path $OutputRoot "metadata"
$StdoutLog = Join-Path $MetadataRoot "download_stdout.log"
$StderrLog = Join-Path $MetadataRoot "download_stderr.log"
$PidPath = Join-Path $MetadataRoot "download_pid.txt"

New-Item -ItemType Directory -Force -Path $MetadataRoot | Out-Null

$Arguments = @(
    "-NoProfile",
    "-ExecutionPolicy", "Bypass",
    "-File", "`"$Runner`"",
    "-OutputRoot", "`"$OutputRoot`"",
    "-Speakers", $Speakers,
    "-VideosPerSpeaker", $VideosPerSpeaker,
    "-Workers", $Workers
)
if ($CookiesFromBrowser) {
    $Arguments += @("-CookiesFromBrowser", "`"$CookiesFromBrowser`"")
}

$Process = Start-Process `
    -FilePath "powershell.exe" `
    -ArgumentList $Arguments `
    -RedirectStandardOutput $StdoutLog `
    -RedirectStandardError $StderrLog `
    -WindowStyle Hidden `
    -PassThru

Set-Content -LiteralPath $PidPath -Value $Process.Id -Encoding ascii
Write-Output "Started VoxCeleb2 large download."
Write-Output "PID: $($Process.Id)"
Write-Output "stdout: $StdoutLog"
Write-Output "stderr: $StderrLog"
