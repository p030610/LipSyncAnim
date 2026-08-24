param(
    [string]$OutputRoot = "D:\LipSyncAnim_VoxCeleb2_Pilot",
    [int]$Speakers = 100,
    [int]$VideosPerSpeaker = 5,
    [int]$Workers = 6,
    [string]$CookiesFromBrowser = ""
)

$ErrorActionPreference = "Stop"
$ProjectRoot = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path
$Script = Join-Path $PSScriptRoot "download_voxceleb2_pilot.py"
$MetadataZip = Join-Path $OutputRoot "metadata\vox2_dev_txt.zip"
$Manifest = Join-Path $OutputRoot "metadata\pilot_manifest.jsonl"
$StatusLog = Join-Path $OutputRoot "metadata\download_status.jsonl"

if (-not (Test-Path -LiteralPath $MetadataZip)) {
    throw "Metadata ZIP does not exist: $MetadataZip"
}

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
        throw "VoxCeleb2 pilot manifest preparation failed."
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
