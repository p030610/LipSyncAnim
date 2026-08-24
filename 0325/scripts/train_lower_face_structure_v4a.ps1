param([int]$Steps=500,[int]$EvalEvery=50,[string]$OutputDir="0325\runs\lower_face_structure_v4a_overfit",[string]$Initialize="")
$ErrorActionPreference="Stop"
$Root=(Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path
Set-Location $Root
$env:PYTHONPATH="$Root\0325\src"
$arguments=@("0325\scripts\train_lower_face_structure_v4a.py","--steps",$Steps,"--eval-every",$EvalEvery,"--output-dir",$OutputDir)
if($Initialize){$arguments+=@("--initialize",$Initialize)}
python @arguments
if($LASTEXITCODE -ne 0){exit $LASTEXITCODE}
