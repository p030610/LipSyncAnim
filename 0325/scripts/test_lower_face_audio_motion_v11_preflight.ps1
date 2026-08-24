$ErrorActionPreference = "Stop"
$env:PYTHONPATH = "$PWD\0325\src"

python -m pytest `
  0325\tests\test_lower_face_audio_motion_v11.py `
  0325\tests\test_lower_face_audio_motion.py `
  -q
if ($LASTEXITCODE -ne 0) { throw "Audio-motion V1.1 tests failed" }

.\0325\scripts\train_lower_face_audio_motion_v11_smoke.ps1
if ($LASTEXITCODE -ne 0) { throw "Audio-motion V1.1 smoke failed" }

python 0325\scripts\evaluate_lower_face_audio_motion.py `
  --checkpoint 0325\runs\lower_face_audio_motion_v11_smoke\checkpoint_best.pth `
  --out 0325\runs\lower_face_audio_motion_v11_smoke\evaluation.json
if ($LASTEXITCODE -ne 0) { throw "Audio-motion V1.1 evaluation failed" }

Write-Host "Audio-motion V1.1 preflight complete." -ForegroundColor Green
