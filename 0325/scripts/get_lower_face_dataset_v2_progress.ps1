param(
    [string]$OutputRoot = "C:\LipSyncAnim_LowerFace_V2",
    [int]$HdtfExpectedFrames = 1427622,
    [int]$VoxExpectedFrames = 779701
)

$rows = foreach ($domain in @("hdtf", "voxceleb2")) {
    $root = Join-Path $OutputRoot $domain
    $markers = Get-ChildItem $root -Recurse -Filter "_COMPLETE.json" -File -ErrorAction SilentlyContinue
    $completedFrames = 0L
    foreach ($marker in $markers) {
        try { $completedFrames += [long](Get-Content $marker.FullName -Raw | ConvertFrom-Json).frame_count } catch {}
    }
    $writtenFrames = 0L
    Get-ChildItem $root -Recurse -Directory -Filter "crops" -ErrorAction SilentlyContinue | ForEach-Object {
        $writtenFrames += [long](Get-ChildItem $_.FullName -File -Filter "*.jpg" -ErrorAction SilentlyContinue).Count
    }
    $expected = if ($domain -eq "hdtf") { $HdtfExpectedFrames } else { $VoxExpectedFrames }
    [pscustomobject]@{
        Domain = $domain
        CompletedClips = $markers.Count
        CompletedFrames = $completedFrames
        WrittenFrames = $writtenFrames
        WrittenPercent = if ($expected -gt 0) { [math]::Round(100.0 * $writtenFrames / $expected, 2) } else { 0 }
        ManifestReady = Test-Path (Join-Path $OutputRoot "manifest_$domain.jsonl")
    }
}

$rows | Format-Table -AutoSize
$builders = @(Get-CimInstance Win32_Process | Where-Object {
    $_.Name -eq "python.exe" -and $_.CommandLine -like "*prepare_lower_face_dataset_v2.py*"
})
Write-Host "Active builder roots: $($builders.Count)"
Write-Host "C: free: $([math]::Round((Get-PSDrive C).Free / 1GB, 1)) GB"
