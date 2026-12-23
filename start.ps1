# Installs what is missing, builds the frontend and runs RepoIntel at http://127.0.0.1:8000
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot
$python = "backend\.venv\Scripts\python.exe"

function Invoke-Step([scriptblock]$Step) {
    & $Step
    if ($LASTEXITCODE -ne 0) { throw "Failed: $Step" }
}

if (-not (Test-Path $python)) {
    Invoke-Step { python -m venv backend\.venv }
    Invoke-Step { & $python -m pip install -r backend\requirements.txt }
}
if (-not (Test-Path "frontend\node_modules")) { Invoke-Step { npm --prefix frontend ci } }
if (-not (Test-Path "frontend\dist")) { Invoke-Step { npm --prefix frontend run build } }
if (-not (Test-Path ".env")) { Copy-Item ".env.example" ".env" }

& $python -m uvicorn app.main:app --app-dir backend --port 8000
