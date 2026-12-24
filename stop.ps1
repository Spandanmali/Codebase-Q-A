$ErrorActionPreference = "Stop"

function Get-ProjectPythonProcesses {
    $targets = @("uvicorn app.api:app", "streamlit run src/app/ui.py")
    $pythonProcesses = @(Get-CimInstance Win32_Process | Where-Object {
        $_.Name -like "python*.exe"
    })
    $roots = @($pythonProcesses | Where-Object {
        $process = $_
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

$processes = @(Get-ProjectPythonProcesses)
if ($processes.Count -eq 0) {
    Write-Host "No project backend or UI processes were running."
    exit 0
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
