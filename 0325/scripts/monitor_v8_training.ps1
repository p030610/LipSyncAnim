param(
    [string]$OutDir = "0325\runs\pose_aware_roi_generator_v8_hdtf_pilot_20k_v2",
    [int]$TrainingProcessId = 0,
    [int]$RefreshSeconds = 5
)

$ErrorActionPreference = "SilentlyContinue"
$historyPath = Join-Path $OutDir "history.json"

function Get-TrainingProcess {
    if ($TrainingProcessId -gt 0) {
        return Get-Process -Id $TrainingProcessId -ErrorAction SilentlyContinue
    }
    $candidate = Get-CimInstance Win32_Process |
        Where-Object {
            $_.Name -eq "python.exe" -and
            $_.CommandLine -match "pose_aware_roi_generator\.train_v8_audio_film" -and
            $_.CommandLine -like "*$OutDir*"
        } |
        Select-Object -First 1
    if ($null -eq $candidate) {
        return $null
    }
    return Get-Process -Id $candidate.ProcessId -ErrorAction SilentlyContinue
}

while ($true) {
    Clear-Host
    $process = Get-TrainingProcess
    $now = Get-Date

    Write-Host "V8 HDTF Training Monitor" -ForegroundColor Cyan
    Write-Host "Time:     $($now.ToString('yyyy-MM-dd HH:mm:ss'))"
    Write-Host "Out dir:  $OutDir"
    Write-Host ""

    if ($null -ne $process) {
        $elapsed = $now - $process.StartTime
        Write-Host "Status:   RUNNING" -ForegroundColor Green
        Write-Host "PID:      $($process.Id)"
        Write-Host "Elapsed:  $($elapsed.ToString('hh\:mm\:ss'))"
    } else {
        Write-Host "Status:   FINISHED OR STOPPED" -ForegroundColor Yellow
    }

    Write-Host ""
    Write-Host "GPU"
    & nvidia-smi `
        --query-gpu=name,memory.used,memory.total,utilization.gpu,temperature.gpu,power.draw `
        --format=csv,noheader

    Write-Host ""
    Write-Host "Latest completed epoch"
    if (Test-Path -LiteralPath $historyPath) {
        $history = Get-Content -LiteralPath $historyPath -Raw |
            ConvertFrom-Json
        $latest = $history | Select-Object -Last 1
        if ($null -ne $latest) {
            [pscustomobject]@{
                Epoch = $latest.epoch
                TrainPSNR = "{0:N3}" -f [double]$latest.train.psnr
                ValPSNR = "{0:N3}" -f [double]$latest.val.psnr
                ValLoss = "{0:N5}" -f [double]$latest.val.loss
                AudioAdvantage = "{0:N5}" -f (
                    [double]$latest.val.audio_rank_wrong -
                    [double]$latest.val.audio_rank_correct
                )
                AudioEffect = "{0:N5}" -f [double]$latest.val.audio_effect
                GeometryCycle = "{0:N5}" -f [double]$latest.val.geometry_cycle
            } | Format-List
        }
    } else {
        Write-Host "history.json not found"
    }

    Write-Host "Refresh: every $RefreshSeconds seconds. Close this window to stop monitoring."
    if ($null -eq $process) {
        break
    }
    Start-Sleep -Seconds $RefreshSeconds
}

Write-Host ""
Write-Host "Training process is no longer running. Press Enter to close."
[void](Read-Host)
