param(
    [switch]$Trace
)

$ErrorActionPreference = "Stop"
$projectRoot = $PSScriptRoot
$python = Join-Path $projectRoot ".venv\Scripts\python.exe"

if (-not (Test-Path -LiteralPath $python -PathType Leaf)) {
    Write-Error "Project Python was not found at '$python'. Create the virtual environment and install the project dependencies first."
    exit 1
}

function Get-ProjectPythonProcesses {
    $targets = @("uvicorn app.api:app", "streamlit run src/app/ui.py")
    $pythonProcesses = @(Get-CimInstance Win32_Process | Where-Object {
        $_.Name -like "python*.exe"
    })
    $roots = @($pythonProcesses | Where-Object {
        $process = $_
        $process.Name -like "python*.exe" -and
        $process.CommandLine -and
        @($targets | Where-Object {
            $process.CommandLine.IndexOf($_, [System.StringComparison]::OrdinalIgnoreCase) -ge 0
        }).Count -gt 0
    })
    $tracked = @{}
    foreach ($root in $roots) {
        $tracked[[string]$root.ProcessId] = $root
    }

    $added = $true
    while ($added) {
        $added = $false
        foreach ($process in $pythonProcesses) {
            $processId = [string]$process.ProcessId
            $parentId = [string]$process.ParentProcessId
            if (-not $tracked.ContainsKey($processId) -and $tracked.ContainsKey($parentId)) {
                $tracked[$processId] = $process
                $added = $true
            }
        }
    }

    $tracked.Values | Sort-Object { [datetime]$_.CreationDate } -Descending
}

function Stop-ProjectProcesses {
    $processes = @(Get-ProjectPythonProcesses)
    if ($processes.Count -eq 0) {
        Write-Host "No existing project backend or UI processes found."
        return
    }

    foreach ($process in $processes) {
        try {
            Stop-Process -Id $process.ProcessId -Force -ErrorAction Stop
            Write-Host "Stopped project Python PID $($process.ProcessId): $($process.CommandLine)"
        }
        catch {
            $remaining = Get-CimInstance Win32_Process -Filter "ProcessId = $($process.ProcessId)" -ErrorAction SilentlyContinue
            if ($remaining) {
                Write-Error "Could not stop project Python PID $($process.ProcessId): $($_.Exception.Message)"
                exit 1
            }
            Write-Host "Project Python PID $($process.ProcessId) exited during cleanup."
        }
    }
}

function Get-ListeningConnections([int]$port) {
    @(Get-NetTCPConnection -State Listen -LocalPort $port -ErrorAction SilentlyContinue)
}

function Stop-IfPortOccupied([int]$port) {
    $connections = @(Get-ListeningConnections $port)
    if ($connections.Count -eq 0) {
        return $true
    }

    Write-Host "Port $port is still in use:"
    foreach ($connection in $connections) {
        $owner = Get-CimInstance Win32_Process -Filter "ProcessId = $($connection.OwningProcess)" -ErrorAction SilentlyContinue
        if ($owner) {
            Write-Host "  PID $($owner.ProcessId) ($($owner.Name)): $($owner.CommandLine)"
        }
        else {
            Write-Host "  PID $($connection.OwningProcess) (process details unavailable)"
        }
    }
    return $false
}

Set-Location -LiteralPath $projectRoot
Stop-ProjectProcesses

$portsAvailable = $true
foreach ($port in @(8000, 8501)) {
    if (-not (Stop-IfPortOccupied $port)) {
        $portsAvailable = $false
    }
}
if (-not $portsAvailable) {
    exit 1
}

$backendCommand = "`$env:PYTHONPATH = 'src'; "
if ($Trace) {
    $backendCommand += "`$env:DEBUG_TRACE = '1'; "
}
else {
    $backendCommand += "Remove-Item Env:\DEBUG_TRACE -ErrorAction SilentlyContinue; "
}
$backendCommand += ".\.venv\Scripts\python.exe -m uvicorn app.api:app --reload --reload-dir src --port 8000"

Start-Process -FilePath "powershell.exe" `
    -WorkingDirectory $projectRoot `
    -ArgumentList @("-NoExit", "-Command", $backendCommand) | Out-Null

$backendReady = $false
$deadline = (Get-Date).AddSeconds(90)
while ((Get-Date) -lt $deadline) {
    try {
        $response = Invoke-WebRequest -Uri "http://127.0.0.1:8000/docs" -UseBasicParsing -TimeoutSec 2
        if ($response.StatusCode -eq 200) {
            $backendReady = $true
            break
        }
        Start-Sleep -Seconds 2
    }
    catch {
        Start-Sleep -Seconds 2
    }
}

if (-not $backendReady) {
    Write-Error "Backend did not answer at http://127.0.0.1:8000/docs within 90 seconds. Check the backend PowerShell window for errors."
    exit 1
}

$uiCommand = "`$env:PYTHONPATH = 'src'; Remove-Item Env:\DEBUG_TRACE -ErrorAction SilentlyContinue; .\.venv\Scripts\python.exe -m streamlit run src/app/ui.py"
Start-Process -FilePath "powershell.exe" `
    -WorkingDirectory $projectRoot `
    -ArgumentList @("-NoExit", "-Command", $uiCommand) | Out-Null

Start-Process "http://localhost:8501"
Write-Host ""
Write-Host "Backend: http://127.0.0.1:8000"
Write-Host "UI:      http://localhost:8501"
Write-Host "Close the two windows or run .\stop.ps1 to stop."
