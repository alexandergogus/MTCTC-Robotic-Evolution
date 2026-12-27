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

# Six training seeds: more variation than the original four-seed setup.
# Test seeds (100-109 by default) remain completely separate.
$TrainSeedsArray = @(0, 7, 17, 42, 55, 66)
$TrainSeedsCsv = $TrainSeedsArray -join ","
$TrainKValuesCsv = "1,2,3"
$TestKValues = @(1, 2, 3, 4)

# ============================================================
# API KEY COMPATIBILITY
# ============================================================

# Existing Python files still read GROQ_API_KEY. Accept the newer,
# clearer XKIRO_API_KEY variable and map it to the legacy name.
if ($env:XKIRO_API_KEY) {
    $env:GROQ_API_KEY = $env:XKIRO_API_KEY
}

if (-not $env:GROQ_API_KEY) {
    throw "xKiro API key is missing. Set XKIRO_API_KEY (or GROQ_API_KEY) in this PowerShell session."
}

# Do not allow the old .env containing the previously exposed key into a run.
if (Test-Path -LiteralPath (Join-Path $ProjectRoot ".env")) {
    throw "A .env file is still present. Remove the old compromised .env file before running."
}

# ============================================================
# UTF-8 AND DEVICE CONFIGURATION
# ============================================================

$env:PYTHONUTF8 = "1"
$env:PYTHONIOENCODING = "utf-8"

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
    # Force CPU, overriding stale values such as device 0.
    $env:MTCTC_DEVICE = "cpu"
    Write-Host "CUDA unavailable. Forcing YOLO inference to CPU." -ForegroundColor Yellow
}

# Resolve and export the exact model path for all child Python processes.
if ([System.IO.Path]::IsPathRooted($ModelPath)) {
    $ResolvedModelPath = [System.IO.Path]::GetFullPath($ModelPath)
}
else {
    $ResolvedModelPath = [System.IO.Path]::GetFullPath((Join-Path $ProjectRoot $ModelPath))
}

if (-not (Test-Path -LiteralPath $ResolvedModelPath -PathType Leaf)) {
    throw "YOLO model not found: $ResolvedModelPath"
}
$env:MTCTC_YOLO_MODEL = $ResolvedModelPath

# ============================================================
# CONFIGURATION VALIDATION
# ============================================================

$ConfigPath = Join-Path $ProjectRoot "config_final_evolve.yaml"
if (-not (Test-Path -LiteralPath $ConfigPath -PathType Leaf)) {
    throw "Missing config_final_evolve.yaml"
}

$ConfigText = [System.IO.File]::ReadAllText($ConfigPath)
if ($ConfigText -notmatch 'https://api\.xkiro\.com/v1') {
    throw "config_final_evolve.yaml must use https://api.xkiro.com/v1."
}
if ($ConfigText -notmatch 'qwen/qwen3\.8-max:free') {
    throw "config_final_evolve.yaml must select qwen/qwen3.8-max:free."
}
if ($ConfigText.Contains($env:GROQ_API_KEY)) {
    throw 'Do not put the literal API key in YAML. Use api_key: ${GROQ_API_KEY}.'
}

# Verify training/test seeds do not overlap.
$TestSeedArray = @(
    for ($i = 0; $i -lt $TestSeeds; $i++) {
        $StartTestSeed + $i
    }
)
$OverlappingSeeds = @($TrainSeedsArray | Where-Object { $_ -in $TestSeedArray })
if ($OverlappingSeeds.Count -gt 0) {
    throw "Training and test seeds overlap: $($OverlappingSeeds -join ', ')"
}

# ============================================================
# RUN DIRECTORIES
# ============================================================

$Stamp = Get-Date -Format "yyyyMMdd_HHmmss"
$RunRoot = Join-Path $ProjectRoot (Join-Path "final_experiments" "general_training_$Stamp")
$EvolutionOutput = Join-Path $RunRoot "openevolve"
$BaselineOutput = Join-Path $RunRoot "baseline_policy"
$BestOutput = Join-Path $RunRoot "best_policy"
$SourceSnapshot = Join-Path $RunRoot "source_snapshot"
$TranscriptPath = Join-Path $RunRoot "run_transcript.txt"
$ResultsZip = "$RunRoot.zip"

New-Item -ItemType Directory -Force -Path $RunRoot | Out-Null

$TranscriptStarted = $false
$RunFailed = $false
$ZipFailed = $false
$FailureMessage = $null

# ============================================================
# HELPER: RUN PYTHON AND CHECK EXIT CODE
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
# HELPER: VALIDATE OPENEvolve RESULTS
# ============================================================

function Assert-TrainingResults {
    param(
        [Parameter(Mandatory = $true)]
        [string]$TrainingOutput
    )

    $ResultPath = Join-Path $TrainingOutput "training_result.json"
    $BestProgram = Join-Path $TrainingOutput "best_program.py"

    if (-not (Test-Path -LiteralPath $ResultPath -PathType Leaf)) {
        throw "OpenEvolve did not create training_result.json."
    }
    if (-not (Test-Path -LiteralPath $BestProgram -PathType Leaf)) {
        throw "OpenEvolve did not create best_program.py."
    }
    if ((Get-Item -LiteralPath $BestProgram).Length -eq 0) {
        throw "best_program.py is empty."
    }

    $Result = Get-Content -LiteralPath $ResultPath -Raw | ConvertFrom-Json
    if (-not [bool]$Result.best_program_saved) {
        throw "training_result.json does not confirm that best_program was saved."
    }
    if ($null -eq $Result.best_metrics) {
        throw "training_result.json contains no best_metrics."
    }

    $EpisodeCountProperty = $Result.best_metrics.PSObject.Properties["episode_count"]
    if ($null -eq $EpisodeCountProperty) {
        throw "best_metrics has no episode_count field; cannot validate candidate evaluation coverage."
    }
    $ExpectedTrainingEpisodes = $TrainSeedsArray.Count * 3
    if ([int]$EpisodeCountProperty.Value -ne $ExpectedTrainingEpisodes) {
        throw "Best candidate was evaluated on $($EpisodeCountProperty.Value) episodes; expected $ExpectedTrainingEpisodes."
    }

    $ErrorProperty = $Result.best_metrics.PSObject.Properties["error_count"]
    if ($null -eq $ErrorProperty) {
        throw "best_metrics has no error_count field; cannot validate candidate fitness."
    }
    if ([double]$ErrorProperty.Value -gt 0) {
        throw "Best candidate has $($ErrorProperty.Value) evaluation errors. Refusing to benchmark invalid fitness."
    }

    Write-Host "OpenEvolve result validation passed: $ExpectedTrainingEpisodes training episodes, zero errors." -ForegroundColor Green
    return $BestProgram
}

# ============================================================
# HELPER: VALIDATE FINAL BENCHMARK RESULTS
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

        if (-not (Test-Path -LiteralPath $Path -PathType Leaf)) {
            throw "Missing benchmark result file: $Path"
        }
    }

    # Let Python validate JSON arrays.
    # This avoids PowerShell pipeline array-enumeration issues.

    $ValidationCode = @'
import json
import sys
from pathlib import Path

manifest_path = Path(sys.argv[1])
episodes_path = Path(sys.argv[2])
summary_path = Path(sys.argv[3])

try:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8-sig"))
    episodes = json.loads(episodes_path.read_text(encoding="utf-8-sig"))
    summary = json.loads(summary_path.read_text(encoding="utf-8-sig"))

    if not isinstance(episodes, list):
        raise ValueError(
            f"episodes.json must contain a list, got {type(episodes).__name__}"
        )

    planned = int(manifest.get("episodes_planned", -1))
    completed = int(manifest.get("episodes_completed", -1))
    errors = int(manifest.get("episode_errors", -1))

    actual = len(episodes)

    print(f"Planned episodes: {planned}")
    print(f"Completed episodes: {completed}")
    print(f"JSON episode records: {actual}")
    print(f"Episode errors: {errors}")
    print(f"Summary type: {type(summary).__name__}")

    if planned <= 0:
        raise ValueError("Invalid episodes_planned value")

    if actual != planned:
        raise ValueError(
            f"episodes.json contains {actual} entries; expected {planned}"
        )

    if completed != planned:
        raise ValueError(
            f"Only {completed}/{planned} episodes completed"
        )

    if errors != 0:
        raise ValueError(f"Benchmark contains {errors} errors")

    print("BENCHMARK VALIDATION PASSED")

except Exception as exc:
    print(f"BENCHMARK VALIDATION FAILED: {exc}")
    sys.exit(1)
'@

    $ValidationCode | & $Python - `
        $ManifestPath `
        $EpisodesPath `
        $SummaryPath

    if ($LASTEXITCODE -ne 0) {
        throw "Benchmark validation failed: $BenchmarkOutput"
    }

    Write-Host "Benchmark validation passed." -ForegroundColor Green
}

# ============================================================
# MAIN EXPERIMENT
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
    Write-Host "LLM: qwen/qwen3.8-max:free via xKiro"
    Write-Host "YOLO model: $ResolvedModelPath"
    Write-Host "YOLO device: $env:MTCTC_DEVICE"
    Write-Host "Evolution iterations: $EvolutionIterations"
    Write-Host "Training seeds: $TrainSeedsCsv"
    Write-Host "Training k values: $TrainKValuesCsv"
    Write-Host "Episodes per candidate: $($TrainSeedsArray.Count * 3)"
    Write-Host "Test seeds: $TestSeeds starting at $StartTestSeed"
    Write-Host "Test k values: 1,2,3,4"
    Write-Host "Final benchmark episodes per policy: $($TestSeeds * 4)"
    Write-Host "Video retention: final placement > $VideoThresholdPct percent"

    # --------------------------------------------------------
    # SOURCE SNAPSHOT
    # --------------------------------------------------------

    New-Item -ItemType Directory -Force -Path $SourceSnapshot | Out-Null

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

    Copy-Item -Path $SourceFiles -Destination $SourceSnapshot -Force

    if (-not (Test-Path -LiteralPath ".\mtctc" -PathType Container)) {
        throw "Missing mtctc source directory."
    }
    Copy-Item -LiteralPath ".\mtctc" -Destination $SourceSnapshot -Recurse -Force

    # Replace API-key values in the archived YAML copies with the variable name.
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

    # --------------------------------------------------------
    # PREFLIGHT
    # --------------------------------------------------------

    Write-Host ""
    Write-Host "[1/5] Running preflight..." -ForegroundColor Cyan
    Invoke-PythonChecked `
        -Arguments @(".\preflight_experiment.py") `
        -FailureMessage "Preflight failed"

    # --------------------------------------------------------
    # OPENEvolve TRAINING
    # --------------------------------------------------------

    Write-Host ""
    Write-Host "[2/5] Starting OpenEvolve..." -ForegroundColor Cyan

    $EvolutionArguments = @(
        ".\evolve_robot.py",
        "--iterations", "$EvolutionIterations",
        "--model", "$ResolvedModelPath",
        "--seeds", "$TrainSeedsCsv",
        "--k-values", "$TrainKValuesCsv",
        "--output-dir", "$EvolutionOutput",
        "--config", ".\config_final_evolve.yaml"
    )

    Invoke-PythonChecked `
        -Arguments $EvolutionArguments `
        -FailureMessage "OpenEvolve training failed"

    $BestProgram = Assert-TrainingResults -TrainingOutput $EvolutionOutput

    # --------------------------------------------------------
    # BASELINE BENCHMARK
    # --------------------------------------------------------

    $ExpectedEpisodes = $TestSeeds * 4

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

    Assert-BenchmarkResults -BenchmarkOutput $BaselineOutput -ExpectedEpisodes $ExpectedEpisodes

    # --------------------------------------------------------
    # EVOLVED POLICY BENCHMARK
    # --------------------------------------------------------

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

    Assert-BenchmarkResults -BenchmarkOutput $BestOutput -ExpectedEpisodes $ExpectedEpisodes

    # --------------------------------------------------------
    # REPRODUCIBILITY METADATA (NO API KEYS)
    # --------------------------------------------------------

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
project_root = Path.cwd()
source_files = [
    "config_final_evolve.yaml",
    "robot_initial_program.py",
    "evolve_robot.py",
    "evaluate_policy_benchmark.py",
    "run_final_experiment.ps1",
]
source_hashes = {}
for name in source_files:
    path = project_root / name
    if path.is_file():
        source_hashes[name] = hashlib.sha256(path.read_bytes()).hexdigest()

data = {
    "python": sys.version,
    "platform": platform.platform(),
    "mtctc_device": os.environ.get("MTCTC_DEVICE"),
    "llm_provider": "xKiro OpenAI-compatible API",
    "llm_model": "qwen/qwen3.8-max:free",
    "training_seeds": [0, 7, 17, 42, 55, 66],
    "training_k_values": [1, 2, 3],
    "test_start_seed": int(os.environ.get("MTCTC_TEST_START_SEED", "100")),
    "test_seed_count": int(os.environ.get("MTCTC_TEST_SEED_COUNT", "10")),
    "yolo_model": str(model_path),
    "yolo_model_sha256": hashlib.sha256(model_path.read_bytes()).hexdigest(),
    "source_sha256": source_hashes,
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

    $env:MTCTC_TEST_START_SEED = "$StartTestSeed"
    $env:MTCTC_TEST_SEED_COUNT = "$TestSeeds"
    $EnvironmentCode | & $Python -
    if ($LASTEXITCODE -ne 0) {
        throw "Could not save environment metadata."
    }

    Remove-Item Env:MTCTC_ENVIRONMENT_JSON -ErrorAction SilentlyContinue
    Remove-Item Env:MTCTC_TEST_START_SEED -ErrorAction SilentlyContinue
    Remove-Item Env:MTCTC_TEST_SEED_COUNT -ErrorAction SilentlyContinue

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
    $FailureMessage | Set-Content -Path $FailurePath -Encoding UTF8
}
finally {
    Remove-Item Env:MTCTC_ENVIRONMENT_JSON -ErrorAction SilentlyContinue
    Remove-Item Env:MTCTC_TEST_START_SEED -ErrorAction SilentlyContinue
    Remove-Item Env:MTCTC_TEST_SEED_COUNT -ErrorAction SilentlyContinue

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
# ARCHIVE ONLY AFTER TRANSCRIPT HAS CLOSED
# ============================================================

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
    Write-Host ($_ | Out-String)
}

# ============================================================
# FINAL EXIT STATUS
# ============================================================

if ($RunFailed -or $ZipFailed) {
    throw "Experiment did not finish cleanly. Inspect: $RunRoot"
}

Write-Host ""
Write-Host "All experiment stages completed successfully." -ForegroundColor Green
