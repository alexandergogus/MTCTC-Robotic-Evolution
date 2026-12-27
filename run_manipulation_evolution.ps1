$ErrorActionPreference = "Stop"

# Load the existing .env without displaying its contents.
if (-not $env:GROQ_API_KEY -and (Test-Path ".env")) {
    $keyLine = Get-Content ".env" | Where-Object { $_ -match '^\s*GROQ_API_KEY\s*=' } | Select-Object -First 1
    if ($keyLine) {
        $env:GROQ_API_KEY = ($keyLine -replace '^\s*GROQ_API_KEY\s*=\s*', '').Trim().Trim('"').Trim("'")
    }
}

if (-not $env:GROQ_API_KEY) {
    throw "GROQ_API_KEY was not found in the environment or .env file."
}

python install_manipulation_evolution.py
if ($LASTEXITCODE -ne 0) { throw "Integration patch failed." }

python -m py_compile manipulation_program.py evaluate_manipulation.py install_manipulation_evolution.py diagnose_full_stacking.py
if ($LASTEXITCODE -ne 0) { throw "Python syntax check failed." }

openevolve-run manipulation_program.py evaluate_manipulation.py `
    --config manipulation_config.yaml `
    --iterations 10 `
    --output openevolve_manipulation_output
