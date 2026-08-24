param(
    [string]$OutputRoot = "D:\LipSyncAnim_VoxCeleb2_Large",
    [string]$MetadataZip = "D:\LipSyncAnim_VoxCeleb2_Pilot\metadata\vox2_dev_txt.zip",
    [int]$Speakers = 1000,
    [int]$VideosPerSpeaker = 10,
    [int]$Workers = 6,
    [string]$CookiesFromBrowser = ""
)

$ErrorActionPreference = "Stop"
$ProjectRoot = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path
$Script = Join-Path $PSScriptRoot "download_voxceleb2_pilot.py"
$MetadataRoot = Join-Path $OutputRoot "metadata"
$Manifest = Join-Path $MetadataRoot "large_manifest.jsonl"
$StatusLog = Join-Path $MetadataRoot "download_status.jsonl"

if (-not (Test-Path -LiteralPath $MetadataZip)) {
    throw "VoxCeleb2 metadata ZIP does not exist: $MetadataZip"
}

New-Item -ItemType Directory -Force -Path $MetadataRoot | Out-Null

if (-not (Test-Path -LiteralPath $Manifest)) {
    python $Script prepare `
        --metadata-zip $MetadataZip `
        --output-root $OutputRoot `
        --manifest $Manifest `
        --speakers $Speakers `
        --videos-per-speaker $VideosPerSpeaker `
        --seed 325 `
        --fps 25 `
        --min-seconds 3 `
        --max-seconds 12
    if ($LASTEXITCODE -ne 0) {
        throw "VoxCeleb2 large manifest preparation failed."
    }
}

$DownloadArgs = @(
    $Script,
    "download",
    "--manifest", $Manifest,
    "--output-root", $OutputRoot,
    "--status-log", $StatusLog,
    "--workers", $Workers
)
if ($CookiesFromBrowser) {
    $DownloadArgs += @("--cookies-from-browser", $CookiesFromBrowser)
}

Set-Location $ProjectRoot
python @DownloadArgs
exit $LASTEXITCODE
