param(
    [Parameter(Mandatory = $true)]
    [ValidateSet("residual_only", "strong_variance")]
    [string]$Variant,
    [int]$Epochs = 10,
    [int]$BatchSize = 64
)

$ErrorActionPreference = "Stop"
if ($Variant -eq "residual_only") {
    .\0325\scripts\train_lower_face_audio_motion_v11_50.ps1 `
      -Epochs $Epochs `
      -BatchSize $BatchSize `
      -NumWorkers 0 `
      -IdentityConditioning $false `
      -VarianceWeight 0.05 `
      -OutDir "0325\runs\lower_face_audio_motion_v11_50_residual_only"
} else {
    .\0325\scripts\train_lower_face_audio_motion_v11_50.ps1 `
      -Epochs $Epochs `
      -BatchSize $BatchSize `
      -NumWorkers 0 `
      -IdentityConditioning $true `
      -VarianceWeight 0.20 `
      -OutDir "0325\runs\lower_face_audio_motion_v11_50_strong_variance"
}

if ($LASTEXITCODE -ne 0) { throw "Ablation $Variant failed: $LASTEXITCODE" }
