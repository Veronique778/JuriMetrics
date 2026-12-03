param(
    [switch]$SkipInstall
)

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root

$pythonLauncher = Get-Command py -ErrorAction SilentlyContinue
if ($pythonLauncher) {
    $pythonCommand = $pythonLauncher.Source
    $pythonArguments = @("-3")
} else {
    $pythonExecutable = Get-Command python -ErrorAction SilentlyContinue
    if (-not $pythonExecutable) {
        throw "Python 3.11 or newer was not found. Install Python and add python or py to PATH."
    }
    $pythonCommand = $pythonExecutable.Source
    $pythonArguments = @()
}

if (-not (Test-Path ".\.venv\Scripts\python.exe")) {
    & $pythonCommand @pythonArguments -m venv .venv
    if ($LASTEXITCODE -ne 0) { throw "Creating the virtual environment failed." }
}

if (-not $SkipInstall) {
    & ".\.venv\Scripts\python.exe" -m pip install --upgrade pip
    if ($LASTEXITCODE -ne 0) { throw "Upgrading pip failed." }
    & ".\.venv\Scripts\python.exe" -m pip install -r requirements.txt
    if ($LASTEXITCODE -ne 0) { throw "Installing Python requirements failed." }
}

Write-Output "Python environment is ready. Activate it with .\.venv\Scripts\Activate.ps1"
