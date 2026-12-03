$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
$python = Join-Path $root ".venv\Scripts\python.exe"
$service = Join-Path $root "services\jurimetrics-analytics"
if (-not (Test-Path $python)) {
    throw "Virtual environment not found. Run .\scripts\setup.ps1 first."
}
$maven = Get-Command mvn -ErrorAction SilentlyContinue

Set-Location $root
& $python manage.py check
if ($LASTEXITCODE -ne 0) { throw "Django system check failed." }
& $python manage.py makemigrations --check --dry-run
if ($LASTEXITCODE -ne 0) { throw "Django migration check failed." }
& $python manage.py test
if ($LASTEXITCODE -ne 0) { throw "Django tests failed." }

if (-not $maven) {
    throw "Django checks and tests passed, but Java verification was skipped because Maven 3.9+ was not found."
}

Set-Location $service
mvn verify
if ($LASTEXITCODE -ne 0) { throw "Java verification failed." }
