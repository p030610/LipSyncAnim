param(
  [string]$RunDir = "0325\runs\lower_face_v5_cache_full",
  [string]$OutputRoot = "C:\LipSyncAnim_LowerFace_V5"
)

$ProjectRoot = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
Set-Location $ProjectRoot
$StatePath = Join-Path $RunDir "process.json"
if (-not (Test-Path -LiteralPath $StatePath)) {
  throw "Missing V5.2 process state: $StatePath"
}

$State = Get-Content -LiteralPath $StatePath -Raw | ConvertFrom-Json
$Process = Get-Process -Id $State.pid -ErrorAction SilentlyContinue
$Accepted = @(Get-ChildItem "$OutputRoot\cache" -Recurse -Filter contract_v5.json -ErrorAction SilentlyContinue)
$Rejected = @(Get-ChildItem "$OutputRoot\cache" -Recurse -Filter _QA_REJECTED.json -ErrorAction SilentlyContinue)
$Failed = @(Get-ChildItem "$OutputRoot\cache" -Recurse -Filter _ERROR.json -ErrorAction SilentlyContinue)
$Chunks = @(Get-ChildItem "$OutputRoot\cache" -Recurse -Filter chunk_*.npz -ErrorAction SilentlyContinue)
$AcceptedFrames = 0L
foreach ($Contract in $Accepted) {
  try {
    $AcceptedFrames += [int64]((Get-Content -LiteralPath $Contract.FullName -Raw | ConvertFrom-Json).frame_count)
  } catch {}
}

[pscustomobject]@{
  Running = [bool]$Process
  ParentPID = $State.pid
  AcceptedClips = $Accepted.Count
  QARejectedClips = $Rejected.Count
  FailedClips = $Failed.Count
  AcceptedFrames = $AcceptedFrames
  ChunkFiles = $Chunks.Count
  CacheGB = [math]::Round(($Chunks | Measure-Object Length -Sum).Sum / 1GB, 3)
  FreeCGB = [math]::Round((Get-PSDrive C).Free / 1GB, 1)
  FinalSummaryPresent = Test-Path "$OutputRoot\summary_v5.json"
} | Format-List

Write-Host "`nLatest global progress:"
Get-Content -LiteralPath $State.stderr -Tail 8 -ErrorAction SilentlyContinue
if (-not $Process -and (Test-Path "$OutputRoot\summary_v5.json")) {
  Write-Host "`nFinal summary:"
  Get-Content "$OutputRoot\summary_v5.json"
}
