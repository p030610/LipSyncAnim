$ErrorActionPreference = "Stop"
$scriptPath = Join-Path $PSScriptRoot "infer_lower_face_lnet_v1.py"
& python $scriptPath @args
exit $LASTEXITCODE

