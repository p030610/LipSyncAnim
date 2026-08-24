param(
    [int]$Frames = 250,
    [string]$OutRoot = "0325\runs\hdtf_latest_square_crossdrive_5samples",
    [int]$SquareDilation = 8,
    [int]$SquareFeather = 5,
    [double]$SquareTemporalEma = 0.85
)

$ErrorActionPreference = "Stop"
$runner = Join-Path $PSScriptRoot "run_latest_hdtf_cross_drive.ps1"
$pairs = @(
    @{ Source = "AnnMarieBuerkle_0"; Driver = "BillCassidy0_0" },
    @{ Source = "DanKildee1_0"; Driver = "JohnThune_0" },
    @{ Source = "JohnKasich3_0"; Driver = "KevinBrady3_0" },
    @{ Source = "MarkWarner_0"; Driver = "MichaelSteele_1" },
    @{ Source = "MittRomney_0"; Driver = "Radio2_0" }
)

foreach ($pair in $pairs) {
    $name = "$($pair.Source)_by_$($pair.Driver)"
    Write-Host "`n=== $name ===" -ForegroundColor Cyan
    & $runner `
        -SourceClip $pair.Source `
        -DriverClip $pair.Driver `
        -OutDir (Join-Path $OutRoot $name) `
        -Frames $Frames `
        -SquareDilation $SquareDilation `
        -SquareFeather $SquareFeather `
        -SquareTemporalEma $SquareTemporalEma
    if ($LASTEXITCODE -ne 0) { throw "$name failed with exit code $LASTEXITCODE" }
}
