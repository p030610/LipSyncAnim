param(
    [string]$Checkpoint = "0325\runs\lower_face_audio_motion_v11_50\checkpoint_best.pth",
    [string]$Out = "0325\runs\lower_face_audio_motion_v11_50\evaluation_best.json"
)

$ErrorActionPreference = "Stop"
$split = Get-Content "0325\runs\lower_face_50_identity\split.json" -Raw | ConvertFrom-Json
$valClips = $split.validation_clips -join ","

python 0325\scripts\evaluate_lower_face_audio_motion.py `
  --checkpoint $Checkpoint `
  --clips $valClips `
  --prosody-root C:\LipSyncAnim_HDTF_ProbeData\processed\prosody50_v11_50 `
  --lower-face-root C:\LipSyncAnim_HDTF_ProbeData\processed\lower_face_v11_50 `
  --motion-probe 0325\runs\lower_face_motion_probe_v11_50\lower_face_motion_probe_v1.npz `
  --out $Out

if ($LASTEXITCODE -ne 0) { throw "Audio-motion V1.1 50-identity evaluation failed: $LASTEXITCODE" }
