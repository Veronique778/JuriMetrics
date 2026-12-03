param(
    [string]$DjangoBaseUrl = "http://127.0.0.1:8000",
    [string]$JavaBaseUrl = "http://127.0.0.1:8081"
)

$ErrorActionPreference = "Stop"
$failures = @()

try {
    $djangoResponse = Invoke-WebRequest -UseBasicParsing -Uri "$($DjangoBaseUrl.TrimEnd('/'))/" -TimeoutSec 5
    if ($djangoResponse.StatusCode -ne 200) {
        $failures += "Django returned HTTP $($djangoResponse.StatusCode)."
    } else {
        Write-Output "Django: HTTP 200 at $DjangoBaseUrl/"
    }
} catch {
    $failures += "Django is unavailable at $DjangoBaseUrl/: $($_.Exception.Message)"
}

try {
    $health = Invoke-RestMethod -Uri "$($JavaBaseUrl.TrimEnd('/'))/api/v1/health" -TimeoutSec 5
    if ($health.status -ne "ok" -or -not $health.serviceVersion -or -not $health.methodologyVersion) {
        $failures += "Java health endpoint returned an invalid response."
    } else {
        Write-Output "Java: $($health.status), service $($health.serviceVersion), methodology $($health.methodologyVersion)"
    }
} catch {
    $failures += "Java is unavailable at $JavaBaseUrl/api/v1/health: $($_.Exception.Message)"
}

if ($failures.Count -gt 0) {
    $failures | ForEach-Object { Write-Error $_ }
    exit 1
}

Write-Output "Both services are reachable."
