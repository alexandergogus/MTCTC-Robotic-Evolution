from __future__ import annotations

import argparse
import importlib.util
import hashlib
import json
import math
import os
import platform
import statistics
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _load_candidate(path: str | Path):
    candidate_path = Path(path).resolve()
    spec = importlib.util.spec_from_file_location(
        f"mtctc_evolved_candidate_{candidate_path.stem}", candidate_path
    )
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load candidate: {candidate_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if not callable(getattr(module, "solve", None)):
        raise ValueError("Candidate must define solve(robot, task=None)")
    return module


class EvolutionRobot:
    """Narrow API facade: public geometry + RGB scan + action methods."""
    __slots__ = (
        "cfg", "_scan_fn", "_move_fn", "_gripper_fn", "_wait_fn",
        "_debug_dir", "_scan_count", "_seed", "_k",
    )

    def __init__(self, env, agent, debug_dir=None, seed=0, k=1):
        self.cfg = env.cfg
        self._scan_fn = agent.scan
        self._move_fn = env.move_ee
        self._gripper_fn = env.set_gripper
        self._wait_fn = env.wait
        self._debug_dir = Path(debug_dir) if debug_dir else None
        self._scan_count = 0
        self._seed = int(seed)
        self._k = int(k)

    def scan(self):
        if self._debug_dir is None:
            return self._scan_fn()
        self._scan_count += 1
        self._debug_dir.mkdir(parents=True, exist_ok=True)
        filename = self._debug_dir / (
            f"k{self._k}_seed{self._seed}_scan{self._scan_count}.png"
        )
        return self._scan_fn(debug_filename=str(filename))

    def move_ee(self, position, steps=360, orientation_wxyz=None):
        return self._move_fn(
            position, steps=steps, orientation_wxyz=orientation_wxyz
        )

    def set_gripper(self, opened, steps=180):
        return self._gripper_fn(opened, steps=steps)

    def wait(self, steps=100):
        return self._wait_fn(steps=steps)


def _csv_ints(value: str, name: str) -> list[int]:
    try:
        parsed = [int(x.strip()) for x in value.split(",") if x.strip()]
    except ValueError as exc:
        raise ValueError(f"{name} must be comma-separated integers") from exc
    if not parsed:
        raise ValueError(f"{name} cannot be empty")
    if len(set(parsed)) != len(parsed):
        raise ValueError(f"{name} must not contain duplicates")
    return parsed


def _episode_metrics(evaluation: dict[str, Any], env) -> dict[str, float | bool]:
    placements = evaluation.get("placements", []) or []
    total = max(1, len(placements))
    valid = 0
    for item in placements:
        if (
            bool(item.get("inside_table", False))
            and item.get("actual_table") == item.get("target_table")
            and float(item.get("xy_error", math.inf)) <= 0.045
        ):
            valid += 1
    placement_rate = valid / total

    flags = {
        "assignment_ok": bool(evaluation.get("assignment_ok", False)),
        "correct_tables": bool(evaluation.get("correct_tables", False)),
        "horizontal_alignment_ok": bool(
            evaluation.get("horizontal_alignment_ok", False)
        ),
        "vertical_alignment_ok": bool(
            evaluation.get("vertical_alignment_ok", False)
        ),
        "upright_ok": bool(evaluation.get("upright_ok", False)),
        "stable": bool(evaluation.get("stable", False)),
    }
    # Tower geometry and stability are scored directly; merely reaching a
    # table centre cannot earn a high score if vertical stacking is invalid.
    quality = (
        0.40 * placement_rate
        + 0.10 * float(flags["assignment_ok"])
        + 0.10 * float(flags["correct_tables"])
        + 0.10 * float(flags["horizontal_alignment_ok"])
        + 0.10 * float(flags["vertical_alignment_ok"])
        + 0.10 * float(flags["upright_ok"])
        + 0.10 * float(flags["stable"])
    )
    sim_steps = float(env.metrics().get("sim_steps", 0.0))
    efficiency = math.exp(-sim_steps / 60000.0)
    combined = 0.98 * quality + 0.02 * efficiency
    return {
        "combined_score": float(combined),
        "quality_score": float(quality),
        "placement_rate": float(placement_rate),
        "correctly_placed": float(valid),
        "total_cubes": float(total),
        "task_success": bool(evaluation.get("success", False)),
        **flags,
        "simulation_steps": sim_steps,
        "efficiency": float(efficiency),
    }


def evaluate(program_path: str | Path) -> dict[str, Any]:
    """OpenEvolve evaluator entry point; all hidden state remains evaluator-only."""
    started = time.perf_counter()
    try:
        from mtctc.config import MTCTCConfig
        from mtctc.env import MTCTCEnv
        from mtctc.agent import MTCTCAgent
        from mtctc.evaluator import evaluate as evaluate_mtctc

        # OpenEvolve runs this evaluator in a separate process. Remove provider
        # credentials before importing or executing LLM-generated candidate code.
        for env_name in list(os.environ):
            upper = env_name.upper()
            if ("API_KEY" in upper or "APIKEY" in upper
                    or upper in {"GROQ_API_KEY", "OPENAI_API_KEY"}):
                os.environ.pop(env_name, None)

        candidate = _load_candidate(program_path)
        seeds = _csv_ints(os.getenv("MTCTC_EVOLVE_SEEDS", "0,7,17,42"), "seeds")
        k_values = _csv_ints(os.getenv("MTCTC_EVOLVE_K_VALUES", "1,2,3"), "k values")
        if any(k < 1 for k in k_values):
            raise ValueError("Every k value must be >= 1")

        episodes: list[dict[str, Any]] = []
        for k in k_values:
            for seed in seeds:
                env = None
                try:
                    cfg = MTCTCConfig(seed=seed, cubes_per_color=k)
                    env = MTCTCEnv(cfg=cfg, render=False)
                    env.reset(seed=seed)
                    initial_state = env.oracle_state()
                    agent = MTCTCAgent(env)
                    debug_dir = os.getenv("MTCTC_EVOLVE_DEBUG_DIR")
                    robot = EvolutionRobot(
                        env, agent, debug_dir=debug_dir, seed=seed, k=k
                    )
                    policy_result = candidate.solve(
                        robot,
                        task={"family": "mtctc", "seed": seed,
                              "cubes_per_color": k},
                    )
                    if not isinstance(policy_result, dict):
                        raise TypeError("solve() must return a dictionary")
                    evaluation = evaluate_mtctc(env, initial_state, policy_result)
                    metrics = _episode_metrics(evaluation, env)
                    episode = {
                        "seed": seed,
                        "k": k,
                        **metrics,
                        "expected_assignment": evaluation.get("expected_assignment"),
                        "predicted_assignment": evaluation.get("assignment"),
                        "stack_height_errors": evaluation.get("stack_height_errors"),
                        "tower_spreads": evaluation.get("tower_spreads"),
                        "agent_completed": int(policy_result.get("completed", 0)),
                        "agent_attempted": int(policy_result.get("attempted", 0)),
                        "agent_failure_count": len(policy_result.get("failures", []) or []),
                    }
                    episodes.append(episode)
                    print(
                        f"[OpenEvolve eval] k={k} seed={seed} "
                        f"score={metrics['combined_score']:.4f} "
                        f"placement={metrics['placement_rate']:.1%} "
                        f"task_success={metrics['task_success']}",
                        flush=True,
                    )
                except Exception as exc:
                    episodes.append({
                        "seed": seed, "k": k, "combined_score": 0.0,
                        "quality_score": 0.0, "placement_rate": 0.0,
                        "task_success": False,
                        "error": f"{type(exc).__name__}: {exc}",
                    })
                    print(f"[OpenEvolve eval] k={k} seed={seed} ERROR: {exc}", flush=True)
                finally:
                    if env is not None:
                        env.close()

        scores = [float(x.get("combined_score", 0.0)) for x in episodes]
        if not scores:
            raise RuntimeError("Evaluator produced no episodes")
        mean = lambda key: statistics.mean(
            float(x.get(key, 0.0)) for x in episodes
        )
        success_rate = sum(bool(x.get("task_success", False)) for x in episodes) / len(episodes)
        result = {
            "combined_score": statistics.mean(scores),
            "quality_score": mean("quality_score"),
            "placement_rate": mean("placement_rate"),
            "task_success_rate": success_rate,
            "simulation_steps": mean("simulation_steps"),
            "episode_count": len(episodes),
            "error_count": sum("error" in x for x in episodes),
            "evaluation_seconds": time.perf_counter() - started,
            "train_k_values": k_values,
            "train_seeds": seeds,
            "episode_details": episodes,
        }
        print("\nROBOT POLICY FITNESS\n" + json.dumps(result, indent=2, ensure_ascii=False))
        return result
    except Exception as exc:
        result = {
            "combined_score": 0.0,
            "quality_score": 0.0,
            "placement_rate": 0.0,
            "task_success_rate": 0.0,
            "error_count": 1,
            "evaluation_error": f"{type(exc).__name__}: {exc}",
        }
        print(json.dumps(result, indent=2, ensure_ascii=False))
        return result


def main() -> None:
    parser = argparse.ArgumentParser(description="General MTCTC RGB-only OpenEvolve training")
    parser.add_argument("--iterations", type=int, default=15)
    parser.add_argument("--model", default="runs/segment/runs/mtctc/yolo11s_seg_gpu/weights/best.pt")
    parser.add_argument("--seeds", default="0,7,17,42", help="Comma-separated training seeds")
    parser.add_argument("--k-values", default="1,2,3", help="Comma-separated cubes-per-color values")
    parser.add_argument("--output-dir", default="openevolve_robot_output")
    parser.add_argument("--config", default=str(ROOT / "config_final_evolve.yaml"))
    args = parser.parse_args()

    if args.iterations < 1:
        raise SystemExit("--iterations must be >= 1")
    model_path = Path(args.model)
    if not model_path.is_absolute():
        model_path = (ROOT / model_path).resolve()
    if not model_path.is_file():
        raise SystemExit(f"YOLO weights not found: {model_path}")
    if not os.getenv("GROQ_API_KEY"):
        raise SystemExit(
            "GROQ_API_KEY is not set. Revoke the previously exposed key and "
            "set a fresh key in this PowerShell session."
        )

    seeds = _csv_ints(args.seeds, "seeds")
    k_values = _csv_ints(args.k_values, "k values")
    if any(k < 1 for k in k_values):
        raise SystemExit("Every k value must be >= 1")

    os.environ["MTCTC_YOLO_MODEL"] = str(model_path)
    os.environ["MTCTC_EVOLVE_SEEDS"] = ",".join(map(str, seeds))
    os.environ["MTCTC_EVOLVE_K_VALUES"] = ",".join(map(str, k_values))
    os.environ.setdefault("MTCTC_DEVICE", "0")

    try:
        from openevolve import run_evolution
    except ImportError as exc:
        raise SystemExit("OpenEvolve missing. Install it with: pip install openevolve") from exc

    output_dir = Path(args.output_dir)
    if not output_dir.is_absolute():
        output_dir = ROOT / output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    os.environ["MTCTC_EVOLVE_DEBUG_DIR"] = str(output_dir / "debug_frames")

    sha256 = lambda path: hashlib.sha256(Path(path).read_bytes()).hexdigest()
    metadata = {
        "started_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "iterations_requested": args.iterations,
        "train_seeds": seeds,
        "train_k_values": k_values,
        "episodes_per_candidate": len(seeds) * len(k_values),
        "yolo_model": str(model_path),
        "yolo_model_sha256": sha256(model_path),
        "initial_program_sha256": sha256(ROOT / "robot_initial_program.py"),
        "config_sha256": sha256(Path(args.config).resolve()),
        "python": sys.version,
        "platform": platform.platform(),
        "api_key_source": "GROQ_API_KEY environment variable (value not saved)",
    }
    (output_dir / "training_manifest.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (output_dir / "initial_program.py").write_text(
        (ROOT / "robot_initial_program.py").read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    (output_dir / "evaluator_source.py").write_text(
        Path(__file__).read_text(encoding="utf-8"), encoding="utf-8"
    )
    (output_dir / "config_snapshot.yaml").write_text(
        Path(args.config).resolve().read_text(encoding="utf-8"), encoding="utf-8"
    )

    result = run_evolution(
        initial_program=str(ROOT / "robot_initial_program.py"),
        evaluator=str(Path(__file__).resolve()),
        config=str(Path(args.config).resolve()),
        iterations=args.iterations,
        output_dir=str(output_dir),
        cleanup=False,
    )

    if result.best_code:
        (output_dir / "best_program.py").write_text(result.best_code, encoding="utf-8")
        (output_dir / "best_program_info.json").write_text(
            json.dumps({
                "best_score": getattr(result, "best_score", None),
                "best_metrics": getattr(result, "metrics", None),
                "program_sha256": hashlib.sha256(result.best_code.encode("utf-8")).hexdigest(),
            }, indent=2, ensure_ascii=False, default=str),
            encoding="utf-8",
        )
    final = {
        **metadata,
        "finished_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "best_score": getattr(result, "best_score", None),
        "best_metrics": getattr(result, "metrics", None),
        "best_program_saved": bool(result.best_code),
    }
    (output_dir / "training_result.json").write_text(
        json.dumps(final, indent=2, ensure_ascii=False, default=str), encoding="utf-8"
    )
    print("\nOPENEVOLVE TRAINING FINISHED")
    print(json.dumps(final, indent=2, ensure_ascii=False, default=str))


if __name__ == "__main__":
    main()
