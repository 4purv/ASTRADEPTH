param([int]$Port = 8000)
$ErrorActionPreference = 'Stop'
Set-Location $PSScriptRoot
if (-not (Test-Path '.venv\Scripts\python.exe')) { throw 'Run setup.ps1 first.' }
if (-not (Test-Path 'frontend\dist\index.html')) { throw 'Build the frontend: cd frontend; npm ci; npm run build' }
if ($Port -lt 1 -or $Port -gt 65535) { throw 'Port must be between 1 and 65535.' }
$probe = [System.Net.Sockets.TcpClient]::new()
$alreadyRunning = $false
try { $probe.Connect('127.0.0.1', $Port); $alreadyRunning = $true } catch { } finally { $probe.Dispose() }
if ($alreadyRunning) {
    Write-Host "Port $Port already has a running server. Open http://127.0.0.1:$Port or use .\start.ps1 -Port 8001."
    return
}
Write-Host "ASTRADEPTH website: http://127.0.0.1:$Port  (Ctrl+C stops the server)"
& '.\.venv\Scripts\python.exe' -m uvicorn backend.main:app --host 127.0.0.1 --port $Port
