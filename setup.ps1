param([switch]$Cuda, [string]$Python = 'python', [string]$TorchIndex = '')
$ErrorActionPreference = 'Stop'
Set-Location $PSScriptRoot
& $Python -c "import sys; assert sys.version_info[:2] == (3,14), 'Use Python 3.14 for the pinned environment'"
if ($LASTEXITCODE -ne 0) { throw 'Python 3.14 is required for this setup.' }
Get-Command npm -ErrorAction Stop | Out-Null
if (-not (Test-Path '.venv')) {
    & $Python -m venv .venv
    if ($LASTEXITCODE -ne 0) { throw 'Virtual environment creation failed.' }
}
& '.\.venv\Scripts\python.exe' -m pip install --upgrade pip
if ($LASTEXITCODE -ne 0) { throw 'pip upgrade failed.' }
if (-not $TorchIndex) { $TorchIndex = if ($Cuda) {'https://download.pytorch.org/whl/cu130'} else {'https://download.pytorch.org/whl/cpu'} }
& '.\.venv\Scripts\python.exe' -m pip install --force-reinstall --no-deps 'torch==2.14.1' --index-url $TorchIndex
if ($LASTEXITCODE -ne 0) { throw 'PyTorch installation failed. Check Python/platform and the selected wheel index.' }
& '.\.venv\Scripts\python.exe' -m pip install -r requirements.txt
if ($LASTEXITCODE -ne 0) { throw 'Python dependency installation failed.' }
& '.\.venv\Scripts\python.exe' scripts\init_settings.py
if ($LASTEXITCODE -ne 0) { throw 'Local configuration initialization failed.' }
Push-Location frontend
try {
    npm ci
    if ($LASTEXITCODE -ne 0) { throw 'Frontend dependency installation failed.' }
    npm run build
    if ($LASTEXITCODE -ne 0) { throw 'Frontend build failed.' }
} finally { Pop-Location }
& '.\.venv\Scripts\python.exe' scripts\download_model.py
if ($LASTEXITCODE -ne 0) { throw 'Model download failed.' }
Write-Host 'Ready. Run .\start.ps1'
