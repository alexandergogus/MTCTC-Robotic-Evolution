param(
    [ValidateRange(1, 1000)]
    [int]$EvolutionIterations = 15,

    [ValidateRange(1, 10000)]
    [int]$TestSeeds = 10,

    [ValidateRange(0, 2147483647)]
    [int]$StartTestSeed = 100,

    [ValidateRange(0, 100)]
    [int]$VideoThresholdPct = 45,

    [string]$ModelPath = "runs/segment/runs/mtctc/yolo11s_seg_gpu/weights/best.pt"
)

$ErrorActionPreference = "Stop"

# ============================================================
# PROJECT INITIALIZATION
# ============================================================

$ProjectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $ProjectRoot

$Python = (Get-Command python -ErrorAction Stop).Source

# ============================================================
# ENVIRONMENT AND DEVICE CONFIGURATION
# ============================================================

if (-not $env:GROQ_API_KEY) {
    throw "xKiro API key is missing. Set it in GROQ_API_KEY before running."
}

if (Test-Path ".\.env") {
    throw "Remove the old .env file containing the previously exposed API key."
}

# Prevent Windows CP1252 logging errors.
$env:PYTHONUTF8 = "1"
$env:PYTHONIOENCODING = "utf-8"

# Detect CUDA using the active virtual environment.
$CudaProbe = & $Python -c "import torch; print('1' if torch.cuda.is_available() else '0')"

if ($LASTEXITCODE -ne 0) {
    throw "Could not determine PyTorch CUDA availability."
}

if ($CudaProbe.Trim() -eq "1") {

    if (-not $env:MTCTC_DEVICE) {
        $env:MTCTC_DEVICE = "0"
    }

    Write-Host "CUDA available. YOLO device: $env:MTCTC_DEVICE" -ForegroundColor Green

}
else {

    # Force CPU even if an old environment variable contains "0".
    $env:MTCTC_DEVICE = "cpu"

    Write-Host "CUDA unavailable. Forcing YOLO inference to CPU." -ForegroundColor Yellow
}

# Explicitly export the selected model and device to child processes.
if ([System.IO.Path]::IsPathRooted($ModelPath)) {
    $ResolvedModelPath = [System.IO.Path]::GetFullPath($ModelPath)
}
else {
    $ResolvedModelPath = [System.IO.Path]::GetFullPath(
        (Join-Path $ProjectRoot $ModelPath)
    )
}

if (-not (Test-Path -LiteralPath $ResolvedModelPath -PathType Leaf)) {
    throw "YOLO model not found: $ResolvedModelPath"
}

$env:MTCTC_YOLO_MODEL = $ResolvedModelPath

Write-Host "Python: $Python"
Write-Host "YOLO model: $ResolvedModelPath"
Write-Host "YOLO inference device: $env:MTCTC_DEVICE"

# ============================================================
# CONFIGURATION VALIDATION
# ============================================================

$ConfigPath = Join-Path $ProjectRoot "config_final_evolve.yaml"

if (-not (Test-Path -LiteralPath $ConfigPath)) {
    throw "Missing config_final_evolve.yaml"
}

$ConfigText = [System.IO.File]::ReadAllText($ConfigPath)

if ($ConfigText -notmatch 'https://api\.xkiro\.com/v1') {
    throw "config_final_evolve.yaml does not point to the xKiro API."
}

if ($ConfigText -notmatch 'qwen/qwen3\.8-max:free') {
    throw "config_final_evolve.yaml does not select Qwen3.8 Max Free."
}

# Never archive a config containing the literal API key.
if ($ConfigText.Contains($env:GROQ_API_KEY)) {
    throw "Do not put the literal API key in YAML. Use api_key: ${GROQ_API_KEY}"
}

# Training and test seeds must remain separate.
$TrainSeedsArray = @(0, 7, 17, 42)

$TestSeedArray = @(
    $StartTestSeed..($StartTestSeed + $TestSeeds - 1)
)

$OverlappingSeeds = @(
    $TrainSeedsArray | Where-Object { $_ -in $TestSeedArray }
)

if ($OverlappingSeeds.Count -gt 0) {
    throw "Training and testing seeds overlap: $($OverlappingSeeds -join ', ')"
}

# ============================================================
# EXPERIMENT DIRECTORIES
# ============================================================

$Stamp = Get-Date -Format "yyyyMMdd_HHmmss"

$RunRoot = Join-Path $ProjectRoot (
    Join-Path "final_experiments" "general_training_$Stamp"
)

$EvolutionOutput = Join-Path $RunRoot "openevolve"
$BaselineOutput = Join-Path $RunRoot "baseline_policy"
$BestOutput = Join-Path $RunRoot "best_policy"
$SourceSnapshot = Join-Path $RunRoot "source_snapshot"

New-Item -ItemType Directory -Force -Path $RunRoot | Out-Null

$TranscriptPath = Join-Path $RunRoot "run_transcript.txt"
$ResultsZip = "$RunRoot.zip"

$TranscriptStarted = $false
$RunFailed = $false
$FailureMessage = $null

# ============================================================
# HELPER: CHECK PYTHON EXIT CODE
# ============================================================

function Invoke-PythonChecked {

    param(
        [Parameter(Mandatory = $true)]
        [string[]]$Arguments,

        [Parameter(Mandatory = $true)]
        [string]$FailureMessage
    )

    & $Python @Arguments

    $ExitCode = $LASTEXITCODE

    if ($ExitCode -ne 0) {
        throw "$FailureMessage (exit code $ExitCode)"
    }
}

# ============================================================
# HELPER: CHECK OPENEvolve TRAINING RESULTS
# ============================================================

function Assert-TrainingResults {

    param(
        [Parameter(Mandatory = $true)]
        [string]$TrainingOutput
    )

    $ResultPath = Join-Path $TrainingOutput "training_result.json"
    $BestProgram = Join-Path $TrainingOutput "best_program.py"

    if (-not (Test-Path -LiteralPath $ResultPath)) {
        throw "Missing training_result.json"
    }

    if (-not (Test-Path -LiteralPath $BestProgram)) {
        throw "OpenEvolve did not produce best_program.py"
    }

    if ((Get-Item $BestProgram).Length -eq 0) {
        throw "best_program.py is empty."
    }

    $Result = Get-Content -LiteralPath $ResultPath -Raw |
        ConvertFrom-Json

    if (-not $Result.best_program_saved) {
        throw "OpenEvolve did not confirm that its best program was saved."
    }

    if ($null -eq $Result.best_metrics) {
        throw "OpenEvolve returned no best_metrics."
    }

    $ErrorCount = 0

    if ($null -ne $Result.best_metrics.error_count) {
        $ErrorCount = [int]$Result.best_metrics.error_count
    }

    if ($ErrorCount -gt 0) {
        throw "OpenEvolve candidate has $ErrorCount evaluation errors. Refusing to continue with invalid fitness."
    }

    Write-Host "Training result validation passed." -ForegroundColor Green

    return $BestProgram
}

# ============================================================
# HELPER: CHECK FINAL BENCHMARK RESULTS
# ============================================================

function Assert-BenchmarkResults {

    param(
        [Parameter(Mandatory = $true)]
        [string]$BenchmarkOutput
    )

    $ManifestPath = Join-Path $BenchmarkOutput "manifest.json"
    $EpisodesPath = Join-Path $BenchmarkOutput "episodes.json"
    $SummaryPath = Join-Path $BenchmarkOutput "summary.json"

    foreach ($Path in @($ManifestPath, $EpisodesPath, $SummaryPath)) {

        if (-not (Test-Path -LiteralPath $Path)) {
            throw "Missing benchmark result file: $Path"
        }
    }

    $Manifest = Get-Content $ManifestPath -Raw |
        ConvertFrom-Json

    if ([int]$Manifest.episode_errors -gt 0) {
        throw "Benchmark contains $($Manifest.episode_errors) failed episodes."
    }

    if ([int]$Manifest.episodes_completed -ne [int]$Manifest.episodes_planned) {
        throw "Benchmark is incomplete: $($Manifest.episodes_completed)/$($Manifest.episodes_planned) episodes."
    }

    Write-Host "Benchmark validation passed: $($Manifest.episodes_completed) episodes." -ForegroundColor Green
}

# ============================================================
# START TRANSCRIPT
# ============================================================

try {

    Start-Transcript -Path $TranscriptPath -Force | Out-Null
    $TranscriptStarted = $true

    Write-Host ""
    Write-Host "============================================" -ForegroundColor Cyan
    Write-Host " MTCTC GENERAL OPENEvolve EXPERIMENT" -ForegroundColor Cyan
    Write-Host "============================================" -ForegroundColor Cyan

    Write-Host "Run root: $RunRoot"
    Write-Host "Python: $Python"
    Write-Host "Model: $ResolvedModelPath"
    Write-Host "Device: $env:MTCTC_DEVICE"

    Write-Host "Training iterations: $EvolutionIterations"
    Write-Host "Training seeds: 0,7,17,42"
    Write-Host "Training k: 1,2,3"

    Write-Host "Test seeds: $TestSeeds"
    Write-Host "First test seed: $StartTestSeed"
    Write-Host "Test k: 1,2,3,4"

    Write-Host "Video threshold: > $VideoThresholdPct percent"

    # ========================================================
    # SOURCE SNAPSHOT
    # ========================================================

    New-Item -ItemType Directory -Force -Path $SourceSnapshot |
        Out-Null

    $SourceFiles = @(
        ".\config_final_evolve.yaml",
        ".\config.yaml",
        ".\robot_initial_program.py",
        ".\evolve_robot.py",
        ".\evaluate_policy_benchmark.py",
        ".\benchmark_mtctc.py",
        ".\mujoco_env.py",
        ".\preflight_experiment.py",
        ".\run_final_experiment.ps1",
        ".\requirements.txt",
        ".\requirements-experiment.txt"
    )

    foreach ($File in $SourceFiles) {

        if (-not (Test-Path -LiteralPath $File -PathType Leaf)) {
            throw "Required source file is missing: $File"
        }
    }

    Copy-Item -Path $SourceFiles -Destination $SourceSnapshot

    if (-not (Test-Path ".\mtctc" -PathType Container)) {
        throw "Missing mtctc source directory."
    }

    Copy-Item ".\mtctc" -Destination $SourceSnapshot -Recurse

    # Sanitize API-key configuration lines in archived YAML copies.
    foreach ($ConfigName in @("config.yaml", "config_final_evolve.yaml")) {

        $SnapshotConfig = Join-Path $SourceSnapshot $ConfigName
        $SnapshotText = [System.IO.File]::ReadAllText($SnapshotConfig)

        $Sanitizer = [System.Text.RegularExpressions.MatchEvaluator]{
            param($Match)
            return $Match.Groups[1].Value + '${GROQ_API_KEY}'
        }

        $SnapshotText = [regex]::Replace(
            $SnapshotText,
            '(?m)^(\s*api_key\s*:\s*).*$',
            $Sanitizer
        )

        [System.IO.File]::WriteAllText(
            $SnapshotConfig,
            $SnapshotText,
            (New-Object System.Text.UTF8Encoding($false))
        )
    }

    Write-Host "Source snapshot saved." -ForegroundColor Green

    # ========================================================
    # PREFLIGHT
    # ========================================================

    Write-Host ""
    Write-Host "[1/5] Running preflight..." -ForegroundColor Cyan

    Invoke-PythonChecked `
        -Arguments @(".\preflight_experiment.py") `
        -FailureMessage "Preflight failed"

    # ========================================================
    # OPENEvolve TRAINING
    # ========================================================

    Write-Host ""
    Write-Host "[2/5] Starting OpenEvolve..." -ForegroundColor Cyan

    $EvolutionArguments = @(
        ".\evolve_robot.py",
        "--iterations", "$EvolutionIterations",
        "--model", "$ResolvedModelPath",
        "--seeds", "0,7,17,42",
        "--k-values", "1,2,3",
        "--output-dir", "$EvolutionOutput",
        "--config", ".\config_final_evolve.yaml"
    )

    Invoke-PythonChecked `
        -Arguments $EvolutionArguments `
        -FailureMessage "OpenEvolve training failed"

    # Validate that the training produced real metrics.
    $BestProgram = Assert-TrainingResults -TrainingOutput $EvolutionOutput

    # ========================================================
    # BASELINE BENCHMARK
    # ========================================================

    Write-Host ""
    Write-Host "[3/5] Evaluating initial baseline policy..." -ForegroundColor Cyan

    $BaselineArguments = @(
        ".\evaluate_policy_benchmark.py",
        "--program", ".\robot_initial_program.py",
        "--seeds", "$TestSeeds",
        "--start-seed", "$StartTestSeed",
        "--k-values", "1", "2", "3", "4",
        "--model", "$ResolvedModelPath",
        "--output-dir", "$BaselineOutput",
        "--save-videos-over", "$VideoThresholdPct"
    )

    Invoke-PythonChecked `
        -Arguments $BaselineArguments `
        -FailureMessage "Baseline benchmark failed"

    Assert-BenchmarkResults -BenchmarkOutput $BaselineOutput

    # ========================================================
    # EVOLVED POLICY BENCHMARK
    # ========================================================

    Write-Host ""
    Write-Host "[4/5] Evaluating evolved policy..." -ForegroundColor Cyan

    $BestArguments = @(
        ".\evaluate_policy_benchmark.py",
        "--program", "$BestProgram",
        "--seeds", "$TestSeeds",
        "--start-seed", "$StartTestSeed",
        "--k-values", "1", "2", "3", "4",
        "--model", "$ResolvedModelPath",
        "--output-dir", "$BestOutput",
        "--save-videos-over", "$VideoThresholdPct"
    )

    Invoke-PythonChecked `
        -Arguments $BestArguments `
        -FailureMessage "Evolved-policy benchmark failed"

    Assert-BenchmarkResults -BenchmarkOutput $BestOutput

    # ========================================================
    # ENVIRONMENT AND REPRODUCIBILITY METADATA
    # ========================================================

    Write-Host ""
    Write-Host "[5/5] Saving experiment metadata..." -ForegroundColor Cyan

    $EnvironmentPath = Join-Path $RunRoot "environment.json"
    $env:MTCTC_ENVIRONMENT_JSON = $EnvironmentPath

    $EnvironmentCode = @'
import hashlib
import json
import os
import platform
import subprocess
import sys
from pathlib import Path

model_path = Path(os.environ["MTCTC_YOLO_MODEL"])

data = {
    "python": sys.version,
    "platform": platform.platform(),
    "mtctc_device": os.environ.get("MTCTC_DEVICE"),
    "yolo_model": str(model_path),
    "yolo_model_sha256": hashlib.sha256(model_path.read_bytes()).hexdigest(),
    "pip_freeze": subprocess.check_output(
        [sys.executable, "-m", "pip", "freeze"],
        text=True,
    ),
}

Path(os.environ["MTCTC_ENVIRONMENT_JSON"]).write_text(
    json.dumps(data, indent=2, ensure_ascii=False),
    encoding="utf-8",
)
'@

    $EnvironmentCode | & $Python -

    if ($LASTEXITCODE -ne 0) {
        throw "Could not save environment metadata."
    }

    Remove-Item Env:MTCTC_ENVIRONMENT_JSON -ErrorAction SilentlyContinue

    # ========================================================
    # EXPERIMENT COMPLETED
    # ========================================================

    $RunFailed = $false

    Write-Host ""
    Write-Host "============================================" -ForegroundColor Green
    Write-Host " EXPERIMENT COMPLETED SUCCESSFULLY" -ForegroundColor Green
    Write-Host "============================================" -ForegroundColor Green

    Write-Host "Results: $RunRoot"
    Write-Host "Baseline: $BaselineOutput"
    Write-Host "Evolved: $BestOutput"
    Write-Host "Videos: baseline_policy/videos and best_policy/videos"

}
catch {

    $RunFailed = $true
    $FailureMessage = $_ | Out-String

    Write-Host ""
    Write-Host "EXPERIMENT FAILED" -ForegroundColor Red
    Write-Host $FailureMessage -ForegroundColor Red

    $FailurePath = Join-Path $RunRoot "FAILED.txt"

    $FailureMessage |
        Set-Content -Path $FailurePath -Encoding UTF8
}
finally {

    Remove-Item Env:MTCTC_ENVIRONMENT_JSON -ErrorAction SilentlyContinue

    if ($TranscriptStarted) {

        try {
            Stop-Transcript | Out-Null
        }
        catch {
            Write-Host "Warning: Could not close transcript cleanly." -ForegroundColor Yellow
        }

        $TranscriptStarted = $false
    }
}

# ============================================================
# ARCHIVE RESULTS AFTER TRANSCRIPT HAS CLOSED
# ============================================================

$ZipFailed = $false

try {

    if (Test-Path -LiteralPath $ResultsZip) {
        Remove-Item -LiteralPath $ResultsZip -Force
    }

    if (Test-Path -LiteralPath $RunRoot) {

        Compress-Archive `
            -Path (Join-Path $RunRoot "*") `
            -DestinationPath $ResultsZip `
            -CompressionLevel Optimal `
            -Force

        Write-Host ""
        Write-Host "Results archive created:" -ForegroundColor Green
        Write-Host $ResultsZip
    }
}
catch {

    $ZipFailed = $true

    Write-Host "WARNING: Could not create results ZIP." -ForegroundColor Red
    Write-Host $_
}

# ============================================================
# FINAL EXIT STATUS
# ============================================================

if ($RunFailed -or $ZipFailed) {

    throw "Experiment did not finish cleanly. Inspect the run directory: $RunRoot"
}

Write-Host ""
Write-Host "All experiment stages completed successfully." -ForegroundColor Green