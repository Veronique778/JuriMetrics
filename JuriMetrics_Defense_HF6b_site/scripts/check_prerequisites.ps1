param(
    [switch]$PythonOnly
)

$ErrorActionPreference = "Stop"
$pythonLauncher = Get-Command py -ErrorAction SilentlyContinue
$pythonExecutable = Get-Command python -ErrorAction SilentlyContinue
$tools = @()
if ($pythonLauncher) {
    $pythonCommand = $pythonLauncher.Source
    $pythonArguments = @("-3")
    $tools += "py"
} elseif ($pythonExecutable) {
    $pythonCommand = $pythonExecutable.Source
    $pythonArguments = @()
    $tools += "python"
} else {
    $tools += "python"
}
if (-not $PythonOnly) {
    $tools += "java"
    $serviceJar = Join-Path $PSScriptRoot "..\services\jurimetrics-analytics\target\jurimetrics-analytics-1.0.0.jar"
    if ((Get-Command mvn -ErrorAction SilentlyContinue) -or -not (Test-Path $serviceJar)) {
        $tools += "mvn"
    }
}
$missing = @()

foreach ($tool in $tools) {
    if (Get-Command $tool -ErrorAction SilentlyContinue) {
        Write-Output "$tool`: found"
    } else {
        Write-Output "$tool`: not found"
        $missing += $tool
    }
}

if ($missing.Count -gt 0) {
    $requirements = "Python 3.11+."
    if (-not $PythonOnly) {
        $requirements += " Java 21+ and Maven 3.9+ when no packaged analytics JAR is available."
    }
    throw "Missing prerequisites: $($missing -join ', '). Required: $requirements"
}

if (-not $missing.Contains("python") -and -not $missing.Contains("py")) {
    & $pythonCommand @pythonArguments --version
}
if (-not $PythonOnly) {
    java -version
    if (Get-Command mvn -ErrorAction SilentlyContinue) {
        mvn -version
    } else {
        Write-Output "mvn: not found (optional; a packaged analytics JAR is available)"
    }
}
