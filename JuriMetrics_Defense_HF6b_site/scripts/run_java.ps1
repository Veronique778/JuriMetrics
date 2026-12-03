$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
$service = Join-Path $root "services\jurimetrics-analytics"
if (-not (Get-Command java -ErrorAction SilentlyContinue)) {
    throw "Java 21+ was not found. Install a JDK and add java to PATH."
}

Set-Location $service
if (Get-Command mvn -ErrorAction SilentlyContinue) {
    mvn spring-boot:run
} else {
    $jar = Join-Path $service "target\jurimetrics-analytics-1.0.0.jar"
    if (-not (Test-Path $jar)) {
        throw "Maven is unavailable and the built analytics JAR was not found at $jar."
    }
    java -jar $jar
}
if ($LASTEXITCODE -ne 0) { throw "The analytics service stopped with an error." }
