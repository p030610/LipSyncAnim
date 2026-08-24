param(
    [string]$Source = "0325\docs\LOWER_FACE_EXPERIMENT_REPORT_TO_PROFESSOR_KR.md",
    [string]$OutputDir = "0325\docs\obsidian_lower_face_experiment_report"
)

$ErrorActionPreference = "Stop"

$projectRoot = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path
$sourcePath = [System.IO.Path]::GetFullPath((Join-Path $projectRoot $Source))
$outputPath = [System.IO.Path]::GetFullPath((Join-Path $projectRoot $OutputDir))
$mediaPath = Join-Path $outputPath "media"

if (-not (Test-Path -LiteralPath $sourcePath)) {
    throw "Source report not found: $sourcePath"
}

$sourceDirectory = Split-Path $sourcePath
$text = [System.IO.File]::ReadAllText($sourcePath, [System.Text.Encoding]::UTF8)
$copied = @{}

$allowedOutputRoot = [System.IO.Path]::GetFullPath(
    (Join-Path $projectRoot "0325\docs")
).TrimEnd([System.IO.Path]::DirectorySeparatorChar) + [System.IO.Path]::DirectorySeparatorChar
if (-not ($outputPath + [System.IO.Path]::DirectorySeparatorChar).StartsWith(
    $allowedOutputRoot,
    [System.StringComparison]::OrdinalIgnoreCase
)) {
    throw "Output directory must remain under $allowedOutputRoot"
}
if (Test-Path -LiteralPath $outputPath) {
    Remove-Item -LiteralPath $outputPath -Recurse -Force
}
New-Item -ItemType Directory -Force -Path $mediaPath | Out-Null

function Copy-ReportMedia {
    param([string]$RelativeTarget)

    $decoded = [System.Uri]::UnescapeDataString($RelativeTarget)
    $absolute = [System.IO.Path]::GetFullPath((Join-Path $sourceDirectory $decoded))
    if (-not (Test-Path -LiteralPath $absolute)) {
        throw "Referenced media not found: $RelativeTarget -> $absolute"
    }
    if ($copied.ContainsKey($absolute)) {
        return $copied[$absolute]
    }

    $parent = Split-Path (Split-Path $absolute) -Leaf
    $name = Split-Path $absolute -Leaf
    $safeParent = $parent -replace '[^A-Za-z0-9._-]', '_'
    $destinationName = "${safeParent}__${name}"
    $destination = Join-Path $mediaPath $destinationName
    $counter = 1
    while ((Test-Path -LiteralPath $destination) -and
           ((Get-FileHash -Algorithm SHA256 $absolute).Hash -ne
            (Get-FileHash -Algorithm SHA256 $destination).Hash)) {
        $stem = [System.IO.Path]::GetFileNameWithoutExtension($destinationName)
        $extension = [System.IO.Path]::GetExtension($destinationName)
        $destinationName = "${stem}_${counter}${extension}"
        $destination = Join-Path $mediaPath $destinationName
        $counter++
    }
    Copy-Item -LiteralPath $absolute -Destination $destination -Force
    $copied[$absolute] = $destinationName
    return $destinationName
}

# Convert Markdown image links to native Obsidian embeds and retain captions.
$imagePattern = [regex]'!\[([^\]]*)\]\(([^)]+\.(?:jpg|jpeg|png|webp|gif))\)'
$text = $imagePattern.Replace($text, {
    param($match)
    $caption = $match.Groups[1].Value
    $name = Copy-ReportMedia $match.Groups[2].Value
    if ([string]::IsNullOrWhiteSpace($caption)) {
        return "![[media/$name]]"
    }
    return "![[media/$name]]`r`n`r`n*$caption*"
})

# Convert video links to inline Obsidian video players.
$videoPattern = [regex]'(?<!!)\[([^\]]+)\]\(([^)]+\.(?:mp4|webm|mov|m4v))\)'
$text = $videoPattern.Replace($text, {
    param($match)
    $label = $match.Groups[1].Value
    $name = Copy-ReportMedia $match.Groups[2].Value
    return "**$label**`r`n`r`n![[media/$name]]"
})

$outputReport = Join-Path $outputPath "LOWER_FACE_EXPERIMENT_REPORT_TO_PROFESSOR_KR_OBSIDIAN.md"
[System.IO.File]::WriteAllText(
    $outputReport,
    $text,
    [System.Text.UTF8Encoding]::new($false)
)

$readme = @"
# Obsidian import

Copy this entire folder into an Obsidian vault. Do not move only the Markdown
file: its `media` directory contains the embedded videos and figures.

Open `LOWER_FACE_EXPERIMENT_REPORT_TO_PROFESSOR_KR_OBSIDIAN.md` in Reading view.
The `![[media/...]]` entries are native Obsidian image/video embeds.
"@
[System.IO.File]::WriteAllText(
    (Join-Path $outputPath "README.md"),
    $readme,
    [System.Text.UTF8Encoding]::new($false)
)

$zipPath = "${outputPath}.zip"
if (Test-Path -LiteralPath $zipPath) {
    Remove-Item -LiteralPath $zipPath -Force
}
Compress-Archive -Path (Join-Path $outputPath "*") -DestinationPath $zipPath -CompressionLevel Optimal

$mediaFiles = @(Get-ChildItem -LiteralPath $mediaPath -File)
$videoFiles = @($mediaFiles | Where-Object Extension -In ".mp4", ".webm", ".mov", ".m4v")
$imageFiles = @($mediaFiles | Where-Object Extension -In ".jpg", ".jpeg", ".png", ".webp", ".gif")

[PSCustomObject]@{
    Report = $outputReport
    MediaFiles = $mediaFiles.Count
    Videos = $videoFiles.Count
    Images = $imageFiles.Count
    BundleBytes = ($mediaFiles | Measure-Object Length -Sum).Sum
    Zip = $zipPath
}
