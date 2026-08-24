param(
    [Parameter(Mandatory = $true)]
    [string]$OutputDir,
    [Parameter(Mandatory = $true)]
    [string]$EvidenceDir,
    [string]$Checkpoint = "0325\runs\lower_face_lnet_v1_qa\final_review_safe_checkpoint\checkpoint_last.pth",
    [Parameter(Mandatory = $true)]
    [string]$CheckpointSha256,
    [string]$SyncNetCheckpoint = "0325\checkpoints\latentsync\stable_syncnet.pt",
    [Parameter(Mandatory = $true)]
    [string]$SyncNetCheckpointSha256,
    [switch]$WithTests,
    [switch]$CapacityOnly
)

$ErrorActionPreference = 'Stop'
$arguments = @(
    '-u', '0325/scripts/smoke_lower_face_lnet_v1.py',
    '--output-dir', $OutputDir,
    '--evidence-dir', $EvidenceDir,
    '--checkpoint', $Checkpoint,
    '--checkpoint-sha256', $CheckpointSha256,
    '--syncnet-checkpoint', $SyncNetCheckpoint,
    '--syncnet-checkpoint-sha256', $SyncNetCheckpointSha256
)
if ($WithTests) { $arguments += '--with-tests' }
if ($CapacityOnly) { $arguments += '--capacity-only' }
& python @arguments
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
