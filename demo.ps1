# One-command demo: start mock SAP, run detector + agent on one unit, show SAP work orders, stop SAP.
# Usage:  powershell -ExecutionPolicy Bypass -File demo.ps1 [-Unit 12] [-Yes]
param(
    [int]$Unit = 12,
    [switch]$Yes   # auto-approve instead of asking in the terminal
)

$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

if (-not (Test-Path "data/raw/train_FD001.txt")) {
    Write-Host "Missing data/raw/train_FD001.txt (NASA C-MAPSS). See README > Setup." -ForegroundColor Red
    exit 1
}
if (-not (Test-Path "detector/artifacts/detector.joblib")) { python -m detector.train }
if (-not (Test-Path "rag/chroma")) { python -m rag.ingest }

Write-Host "Starting mock SAP service on http://127.0.0.1:8000 ..."
$sap = Start-Process python -ArgumentList "-m", "uvicorn", "mock_sap.api:app", "--port", "8000" -PassThru -WindowStyle Hidden
try {
    $ready = $false
    for ($i = 0; $i -lt 30 -and -not $ready; $i++) {
        try { Invoke-RestMethod "http://127.0.0.1:8000/odata/EquipmentSet" | Out-Null; $ready = $true }
        catch { Start-Sleep -Seconds 1 }
    }
    if (-not $ready) { throw "Mock SAP did not start" }

    $runArgs = @("-m", "agent.run", "--unit", $Unit)
    if ($Yes) { $runArgs += "--yes" }
    python @runArgs

    Write-Host "`nWork orders now in SAP (GET /odata/WorkOrderSet):"
    (Invoke-RestMethod "http://127.0.0.1:8000/odata/WorkOrderSet").d.results |
        Select-Object WorkOrderId, EquipmentId, Priority, Status, ReviewedBy | Format-Table -AutoSize
}
finally {
    Stop-Process -Id $sap.Id -ErrorAction SilentlyContinue
    Write-Host "Mock SAP stopped."
}
