$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
$powershell = (Get-Command powershell.exe -ErrorAction Stop).Source
$javaScript = Join-Path $PSScriptRoot "run_java.ps1"
$djangoScript = Join-Path $PSScriptRoot "run_django.ps1"

Start-Process -FilePath $powershell -ArgumentList @(
    "-NoExit", "-ExecutionPolicy", "Bypass", "-File", "`"$javaScript`""
) -WorkingDirectory $root
Start-Process -FilePath $powershell -ArgumentList @(
    "-NoExit", "-ExecutionPolicy", "Bypass", "-File", "`"$djangoScript`""
) -WorkingDirectory $root
Write-Output "Java and Django started in separate PowerShell windows. Django: http://127.0.0.1:8000/"
