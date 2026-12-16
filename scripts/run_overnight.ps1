<#
.SYNOPSIS
    Launches Algo-Engine live overnight while preventing Windows from entering sleep mode.
.EXAMPLE
    .\scripts\run_overnight.ps1
    .\scripts\run_overnight.ps1 -Strategy mtf -Mode paper
#>
param(
    [ValidateSet("live", "paper")]
    [string]$Mode = "live",
    [ValidateSet("chandelier", "supertrend", "ensemble", "microflow", "mtf", "pullback", "starter")]
    [string]$Strategy = "supertrend",
    [switch]$NoMaker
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

Write-Host "================================================================" -ForegroundColor Cyan
Write-Host " Algo-Engine Overnight Launcher (Windows Sleep Prevention: ON)" -ForegroundColor Cyan
Write-Host " Mode: $Mode | Strategy: $Strategy | Maker: $(-not $NoMaker)" -ForegroundColor Cyan
Write-Host " Logs: logs\algo_engine.log | Press Ctrl+C for graceful shutdown" -ForegroundColor Cyan
Write-Host "================================================================" -ForegroundColor Cyan

[PowerUtil]::SetThreadExecutionState([PowerUtil]::ES_CONTINUOUS -bor [PowerUtil]::ES_SYSTEM_REQUIRED) | Out-Null

try {
    $argsList = @("main.py", "--mode", $Mode, "--strategy", $Strategy)
    if ($NoMaker) {
        $argsList += "--taker"
    }
    & ".\.venv\Scripts\python.exe" @argsList
}
finally {
    # Restore default Windows power policy cleanly on exit
    [PowerUtil]::SetThreadExecutionState([PowerUtil]::ES_CONTINUOUS) | Out-Null
    Write-Host "Windows normal sleep policy restored." -ForegroundColor Yellow
}
