[CmdletBinding()]
param(
    [string]$ApiBaseUrl = "http://localhost:5000",
    [ValidateRange(0, 300)]
    [int]$DelaySeconds = 10,
    [ValidateRange(1, 60)]
    [int]$HealthTimeoutSeconds = 5,
    [ValidateRange(1, 600)]
    [int]$PullTimeoutSeconds = 60,
    [string]$LogPath = (Join-Path $PSScriptRoot "..\..\state\live-capture-poller.log"),
    [switch]$DryRun
)

$ErrorActionPreference = "Stop"
$mutex = $null
$lockTaken = $false
$exitCode = 0
$stage = "startup"

function Write-Log {
    param([string]$Message)

    $timestamp = [DateTime]::UtcNow.ToString("yyyy-MM-ddTHH:mm:ss.fffZ")
    $line = "$timestamp $Message"
    Write-Host $line
    Add-Content -LiteralPath $LogPath -Value $line -Encoding UTF8
}

try {
    $logDirectory = Split-Path -Parent $LogPath
    if ($logDirectory) {
        New-Item -ItemType Directory -Path $logDirectory -Force | Out-Null
    }

    $baseUrl = $ApiBaseUrl.TrimEnd("/")
    $apiUri = [System.Uri]$baseUrl
    $apiDisplay = "$($apiUri.Scheme)://$($apiUri.Host):$($apiUri.Port)"

    $mutex = New-Object System.Threading.Mutex($false, "Local\MarketScreenerMlLiveCapturePull")
    try {
        $lockTaken = $mutex.WaitOne(0)
    }
    catch [System.Threading.AbandonedMutexException] {
        $lockTaken = $true
    }

    if (-not $lockTaken) {
        Write-Log "SKIPPED reason=already_running"
    }
    else {
        Write-Log "START api=$apiDisplay delay_seconds=$DelaySeconds dry_run=$($DryRun.IsPresent)"
        if ($DelaySeconds -gt 0) {
            Start-Sleep -Seconds $DelaySeconds
        }

        $stage = "health"
        $health = Invoke-RestMethod `
            -Uri "$baseUrl/health" `
            -Method Get `
            -TimeoutSec $HealthTimeoutSeconds
        if ($health.status -ne "UP") {
            throw "Unexpected health status: $($health.status)"
        }

        $stage = "ready"
        $ready = Invoke-RestMethod `
            -Uri "$baseUrl/ready" `
            -Method Get `
            -TimeoutSec $HealthTimeoutSeconds
        if ($ready.status -ne "READY") {
            throw "Unexpected readiness status: $($ready.status)"
        }

        if ($DryRun) {
            Write-Log "DRY_RUN_OK health=UP ready=READY pull_sent=no"
        }
        else {
            $stage = "pull"
            $response = Invoke-RestMethod `
                -Uri "$baseUrl/predict/pull" `
                -Method Post `
                -ContentType "application/json" `
                -Body "{}" `
                -TimeoutSec $PullTimeoutSeconds

            $diagnostic = if ($response.diagnostic_code) { $response.diagnostic_code } else { "none" }
            $count = if ($null -ne $response.count) { $response.count } else { "none" }
            $rejected = @($response.results | Where-Object { $_.status -eq "REJECTED" }).Count
            Write-Log ("SUCCESS http=200 status={0} diagnostic={1} count={2} rejected={3} trace_id={4}" -f
                $response.status, $diagnostic, $count, $rejected, $response.trace_id)
        }
    }
}
catch {
    $detail = "error=$($_.Exception.Message)"
    if ($_.Exception.Response -and $_.Exception.Response.StatusCode) {
        $statusCode = [int]$_.Exception.Response.StatusCode
        $detail = "http=$statusCode"
    }
    elseif ($_.Exception -is [System.Net.WebException]) {
        $detail = "web_status=$($_.Exception.Status)"
    }

    try {
        Write-Log "FAILED stage=$stage $detail"
    }
    catch {
        Write-Host "FAILED stage=$stage $detail"
    }
    $exitCode = 1
}
finally {
    if ($lockTaken) {
        $mutex.ReleaseMutex()
    }
    if ($mutex) {
        $mutex.Dispose()
    }
}

exit $exitCode
