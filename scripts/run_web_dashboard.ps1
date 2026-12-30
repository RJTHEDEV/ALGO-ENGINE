<#
.SYNOPSIS
    Launches the Read-Only Institutional Web / Desktop-App Cockpit on http://127.0.0.1:8501.
.DESCRIPTION
    Starts scripts/web_dashboard.py and opens a sleek frameless Edge/Chrome desktop app window
    with real-time SSE streaming, TradingView Lightweight Charts candlesticks, R-multiple position
    progress bars, and sortable/filterable 55-pair Hot-Mover radar. Strictly read-only: stopping
    or restarting this cockpit never affects the running trading engine.
#>
param(
    [int]$Port = 8501,
    [double]$Refresh = 2.5,
    [double]$Goal = 250.0,
    [switch]$BrowserTab,
    [switch]$NoOpen
)

$ErrorActionPreference = "Stop"
Set-Location (Split-Path -Parent $PSScriptRoot)

$py = ".\.venv\Scripts\python.exe"
if (-not (Test-Path $py)) {
    Write-Error "Virtual environment not found at $py. Activate or create .venv first."
    exit 1
}

$cliArgs = @("scripts\web_dashboard.py", "--port", "$Port", "--refresh", "$Refresh", "--goal", "$Goal")
if (-not $NoOpen) {
    $cliArgs += "--open"
}
if ($BrowserTab) {
    $cliArgs += "--browser-tab"
}

& $py @cliArgs
