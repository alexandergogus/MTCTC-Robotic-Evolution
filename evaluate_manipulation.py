from __future__ import annotations

import importlib.util
import os
from pathlib import Path
import re
import subprocess
import sys
import time

PROJECT_ROOT = Path(__file__).resolve().parent
DIAGNOSTIC_SCRIPT = PROJECT_ROOT / "diagnose_full_stacking.py"
EVALUATION_SEEDS = (0, 1, 2, 7, 42)
MAX_CUBES_PER_COLOR = 2
EPISODE_TIMEOUT_SECONDS = 1200

PARAMETER_BOUNDS = {
    "GRASP_Z_OFFSET": (-0.022, -0.012),
    "APPROACH_HEIGHT": (0.08, 0.16),
    "LIFT_HEIGHT": (0.12, 0.18),
    "MIN_TRANSIT_HEIGHT": (0.46, 0.55),
    "TRANSIT_CLEARANCE": (0.005, 0.04),
    "TRANSIT_RETRY_STEP": (0.01, 0.04),
    "MOVE_STEPS": (300, 600),
    "GRIPPER_STEPS": (150, 240),
    "GRASP_WAIT_STEPS": (50, 200),
    "RELEASE_WAIT_STEPS": (150, 350),
    "STABILITY_WAIT_STEPS": (150, 350),
}


def load_candidate(program_path: str):
    path = Path(program_path).resolve()
    spec = importlib.util.spec_from_file_location("candidate_manipulation", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load candidate: {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    for name in ("get_motion_parameters", "choose_grasp_orientation"):
        if not callable(getattr(module, name, None)):
            raise TypeError(f"Candidate must define {name}().")

    params = module.get_motion_parameters()
    if not isinstance(params, dict):
        raise TypeError("get_motion_parameters() must return a dictionary.")
    for name, value in params.items():
        if name not in PARAMETER_BOUNDS:
            raise ValueError(f"Unknown parameter: {name}")
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise TypeError(f"{name} must be numeric.")
        low, high = PARAMETER_BOUNDS[name]
        if not low <= float(value) <= high:
            raise ValueError(f"{name}={value} outside [{low}, {high}].")
    return module



def parse_episode(stdout: str, returncode: int, elapsed: float):
    def extract(pattern, default=0):
        match = re.search(pattern, stdout)
        return int(match.group(1)) if match else default

    requested = extract(
        r"Requested placements:\s*(\d+)",
        3 * MAX_CUBES_PER_COLOR,
    )
    successful = extract(
        r"Successful placements:\s*(\d+)",
        0,
    )
    failed = extract(
        r"Failed placements:\s*(\d+)",
        requested,
    )
    remaining = extract(
        r"Not successfully placed:\s*(\d+)",
        requested,
    )

    geometry_ok = bool(
        re.search(r"Final geometry check:\s*True", stdout)
    )

    complete = (
        returncode == 0
        and geometry_ok
        and "ALL REQUESTED STACKING OPERATIONS SUCCESSFUL." in stdout
        and successful == requested
        and failed == 0
        and remaining == 0
    )

    # Raw placement performance: geometry is evaluated separately.
    fraction = successful / requested if requested else 0.0

    return {
        "requested": requested,
        "successful": successful,
        "complete": complete,
        "geometry_ok": geometry_ok,
        "fraction": fraction,
        "elapsed": elapsed,
    }


def run_seed(program_path: str, seed: int):
    env = os.environ.copy()
    env["MTCTC_EVOLVED_POLICY"] = str(Path(program_path).resolve())
    env["PYTHONIOENCODING"] = "utf-8"
    old = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = str(PROJECT_ROOT) + (os.pathsep + old if old else "")

    command = [
        sys.executable, str(DIAGNOSTIC_SCRIPT),
        "--seed", str(seed),
        "--max-cubes-per-color", str(MAX_CUBES_PER_COLOR),
    ]
    started = time.perf_counter()
    try:
        result = subprocess.run(
            command,
            cwd=str(PROJECT_ROOT),
            env=env,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=EPISODE_TIMEOUT_SECONDS,
            check=False,
        )
        return parse_episode(
            result.stdout, result.returncode, time.perf_counter() - started
        )
    except subprocess.TimeoutExpired:
        return {
            "requested": 3 * MAX_CUBES_PER_COLOR,
            "successful": 0,
            "complete": False,
            "geometry_ok": False,
            "fraction": 0.0,
            "elapsed": time.perf_counter() - started,
        }


def evaluate(program_path: str, **kwargs):
    if not DIAGNOSTIC_SCRIPT.is_file():
        return {"combined_score": 0.0}
    source = DIAGNOSTIC_SCRIPT.read_text(encoding="utf-8")
    if "MTCTC_EVOLUTION_HOOK_V1" not in source:
        return {"combined_score": 0.0}
    try:
        load_candidate(program_path)
    except Exception:
        return {"combined_score": 0.0}

    results = [run_seed(program_path, seed) for seed in EVALUATION_SEEDS]
    mean_fraction = sum(x["fraction"] for x in results) / len(results)
    complete_rate = sum(float(x["complete"]) for x in results) / len(results)
    geometry_rate = sum(float(x["geometry_ok"]) for x in results) / len(results)
    mean_runtime = sum(x["elapsed"] for x in results) / len(results)

    score = 0.65 * mean_fraction + 0.30 * complete_rate + 0.05 * geometry_rate
    return {
        "combined_score": float(score),
        "mean_placement_fraction": float(mean_fraction),
        "complete_rate": float(complete_rate),
        "geometry_rate": float(geometry_rate),
        "mean_runtime_seconds": float(mean_runtime),
        "completed_seeds": float(sum(x["complete"] for x in results)),
        "total_seeds": float(len(results)),
        "placements_successful": float(sum(x["successful"] for x in results)),
        "placements_requested": float(sum(x["requested"] for x in results)),
    }


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("Usage: python evaluate_manipulation.py manipulation_program.py")
    print(evaluate(sys.argv[1]))
