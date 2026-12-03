$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root
$python = Join-Path $root ".venv\Scripts\python.exe"
if (-not (Test-Path $python)) {
    throw "Virtual environment not found. Run .\scripts\setup.ps1 first."
}

& $python manage.py check
if ($LASTEXITCODE -ne 0) { throw "Django system check failed." }
& $python manage.py migrate
if ($LASTEXITCODE -ne 0) { throw "Database migration failed." }
& $python manage.py runserver 127.0.0.1:8000
