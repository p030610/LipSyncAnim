$ErrorActionPreference = "Stop"
$env:PYTHONPATH = "$PWD\0325\src"

python -u 0325\scripts\cache_hdtf_lower_face_prosody.py
if ($LASTEXITCODE -ne 0) { throw "Prosody pilot caching failed: $LASTEXITCODE" }
