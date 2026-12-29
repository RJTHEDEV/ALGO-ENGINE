<#
.SYNOPSIS
    Launches Algo-Engine 24/7 on Windows with sleep prevention and auto-restart crash supervision.
.EXAMPLE
    .\scripts\run_overnight.ps1
    .\scripts\run_overnight.ps1 -Strategy supertrend -Mode paper
#>
param(
    [ValidateSet("live", "paper")]
    [string]$Mode = "live",
    [ValidateSet("multipod", "supertrend", "chandelier", "ensemble", "liq_sniper", "microflow", "mtf", "pullback", "starter", "scalper", "scalper_v2")]
    [string]$Strategy = "multipod",
    [switch]$NoMaker,
    [switch]$MetaFilter,
    [switch]$L2ScalperSleeve,
    [switch]$NoAutoRestart,
    [int]$RestartDelaySeconds = 15
)

$ErrorActionPreference = "Stop"
Set-Location (Split-Path -Parent $PSScriptRoot)

# Prevent Windows system sleep while this PowerShell process is active
Add-Type -TypeDefinition @"
using System;
using System.Runtime.InteropServices;
public static class PowerUtil {
    [DllImport("kernel32.dll", CharSet = CharSet.Auto, SetLastError = true)]
    public static extern uint SetThreadExecutionState(uint esFlags);
    public const uint ES_CONTINUOUS = 0x80000000;
    public const uint ES_SYSTEM_REQUIRED = 0x00000001;
}
"@

Write-Host "========================================================================" -ForegroundColor Cyan
Write-Host " Algo-Engine 24/7 Launcher (Sleep Prevention: ON | Auto-Restart: $(-not $NoAutoRestart))" -ForegroundColor Cyan
Write-Host " Mode: $Mode | Strategy: $Strategy | Maker: $(-not $NoMaker) | Meta: $([bool]$MetaFilter)" -ForegroundColor Cyan
Write-Host " Logs: logs\algo_engine.log | Press Ctrl+C for graceful shutdown" -ForegroundColor Cyan
Write-Host "========================================================================" -ForegroundColor Cyan

# Interactive human confirmation once at launcher startup for live mode
$liveConfirmed = $false
if ($Mode -eq "live") {
    $ack = Read-Host "LIVE MODE SAFETY CHECK — Type 'CONFIRM LIVE' to start supervised session"
    if ($ack.Trim() -ne "CONFIRM LIVE") {
        Write-Host "Confirmation failed. Aborting." -ForegroundColor Red
        exit 1
    }
    $liveConfirmed = $true
}

[PowerUtil]::SetThreadExecutionState([PowerUtil]::ES_CONTINUOUS -bor [PowerUtil]::ES_SYSTEM_REQUIRED) | Out-Null

$attempt = 0
try {
    while ($true) {
        $attempt++
        $argsList = @("main.py", "--mode", $Mode, "--strategy", $Strategy)
        if ($NoMaker) {
            $argsList += "--taker"
        }
        if ($MetaFilter) {
            $argsList += "--meta-filter"
        } else {
            $argsList += "--no-meta-filter"
        }
        if ($L2ScalperSleeve) {
            $argsList += "--l2-scalper-sleeve"
        }

        if ($liveConfirmed) {
            "CONFIRM LIVE" | & ".\.venv\Scripts\python.exe" @argsList
        } else {
            & ".\.venv\Scripts\python.exe" @argsList
        }
        $exitCode = $LASTEXITCODE

        if ($exitCode -eq 0 -or $NoAutoRestart) {
            Write-Host "Algo-Engine exited cleanly (code=$exitCode)." -ForegroundColor Green
            break
        }

        Write-Host "[SUPERVISOR] Algo-Engine exited unexpectedly (code=$exitCode, attempt=$attempt). Restarting in ${RestartDelaySeconds}s..." -ForegroundColor Yellow
        Start-Sleep -Seconds $RestartDelaySeconds
    }
}
finally {
    [PowerUtil]::SetThreadExecutionState([PowerUtil]::ES_CONTINUOUS) | Out-Null
    Write-Host "Windows normal sleep policy restored." -ForegroundColor Yellow
}
