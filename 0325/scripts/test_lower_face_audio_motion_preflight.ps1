$ErrorActionPreference = "Stop"
$env:PYTHONPATH = "$PWD\0325\src"

python -m pytest `
  0325\tests\test_lower_face_prosody.py `
  0325\tests\test_lower_face_audio_motion.py `
  0325\tests\test_lower_face_motion_representation.py `
  -q
if ($LASTEXITCODE -ne 0) { throw "Audio-motion unit tests failed" }

.\0325\scripts\cache_hdtf_lower_face_prosody_pilot.ps1
if ($LASTEXITCODE -ne 0) { throw "Prosody pilot cache failed" }

.\0325\scripts\train_lower_face_audio_motion_smoke.ps1
if ($LASTEXITCODE -ne 0) { throw "Audio-motion smoke training failed" }

python 0325\scripts\evaluate_lower_face_audio_motion.py `
  --checkpoint 0325\runs\lower_face_audio_motion_v1_smoke\checkpoint_best.pth `
  --out 0325\runs\lower_face_audio_motion_v1_smoke\evaluation.json
if ($LASTEXITCODE -ne 0) { throw "Audio-motion smoke evaluation failed" }

Write-Host "Preflight complete. Research gates are reported, not enforced, for the five-batch smoke checkpoint." -ForegroundColor Green
