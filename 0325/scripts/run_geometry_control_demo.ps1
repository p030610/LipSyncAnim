param(
    [string]$HostAddress = "127.0.0.1",
    [int]$Port = 7865
)

$ErrorActionPreference = "Stop"
$ProjectRoot = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path
$ExistingListener = Get-NetTCPConnection `
    -LocalPort $Port `
    -State Listen `
    -ErrorAction SilentlyContinue |
    Select-Object -First 1

if ($null -ne $ExistingListener) {
    $ExistingPid = $ExistingListener.OwningProcess
    $ExistingProcess = Get-CimInstance `
        Win32_Process `
        -Filter "ProcessId=$ExistingPid" `
        -ErrorAction SilentlyContinue
    $IsGeometryDemo = (
        $null -ne $ExistingProcess -and
        $ExistingProcess.CommandLine -match "geometry_control_demo[\\/]server\.py"
    )
    if ($IsGeometryDemo) {
        Write-Output "Geometry Control Lab is already running."
        Write-Output "PID: $ExistingPid"
        Write-Output "URL: http://${HostAddress}:$Port"
        exit 0
    }
    throw (
        "Port $Port is already used by PID $ExistingPid. " +
        "Choose another port: " +
        ".\0325\scripts\run_geometry_control_demo.ps1 -Port 7866"
    )
}

Set-Location $ProjectRoot
$env:PYTHONPATH = "$ProjectRoot\0325\src"
$env:PYTHONUNBUFFERED = "1"

python 0325\apps\geometry_control_demo\server.py `
    --host $HostAddress `
    --port $Port

exit $LASTEXITCODE
