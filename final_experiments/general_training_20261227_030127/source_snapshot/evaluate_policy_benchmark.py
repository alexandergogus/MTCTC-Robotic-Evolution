from __future__ import annotations

import argparse
import contextlib
import csv
import importlib.util
import io
import json
import math
import os
import platform
import statistics
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from evolve_robot import EvolutionRobot, _episode_metrics, _load_candidate
import benchmark_mtctc as bm


class EpisodeVideoRecorder:
    """Record RGB frames during MuJoCo stepping; keep only qualifying episodes."""

    def __init__(self, env, temporary_path: Path, fps: int = 20, frame_stride: int = 24):
        import mujoco
        import imageio.v2 as imageio

        self.env = env
        self.mujoco = mujoco
        self.temporary_path = temporary_path
        self.temporary_path.parent.mkdir(parents=True, exist_ok=True)
        self.fps = int(fps)
        self.frame_stride = max(1, int(frame_stride))
        self.step_count = 0
        self.writer = None
        self.original_mj_step = mujoco.mj_step
        self.video_error = None
        self._closed = False
        try:
            self.writer = imageio.get_writer(
                str(temporary_path),
                fps=self.fps,
                codec="libx264",
                quality=7,
                macro_block_size=1,
            )
            self._append_frame()

            def wrapped_mj_step(model, data):
                result = self.original_mj_step(model, data)
                if data is self.env.data:
                    self.step_count += 1
                    if self.step_count % self.frame_stride == 0:
                        self._append_frame()
                return result

            mujoco.mj_step = wrapped_mj_step
        except Exception as exc:
            self.video_error = f"{type(exc).__name__}: {exc}"
            self._restore_patch()
            if self.writer is not None:
                try:
                    self.writer.close()
                except Exception:
                    pass
                self.writer = None

    def _append_frame(self):
        if self.writer is None:
            return
        frame = np.asarray(self.env.observe_rgb(), dtype=np.uint8)
        if frame.ndim != 3 or frame.shape[2] != 3:
            raise ValueError(f"Unexpected RGB frame shape: {frame.shape}")
        self.writer.append_data(frame)

    def _restore_patch(self):
        if self.original_mj_step is not None:
            self.mujoco.mj_step = self.original_mj_step
            self.original_mj_step = None

    def finish(self, destination: Path | None) -> tuple[bool, str | None]:
        if self._closed:
            return False, self.video_error
        self._closed = True
        try:
            if self.writer is not None:
                self._append_frame()
                self.writer.close()
                self.writer = None
        except Exception as exc:
            self.video_error = f"{type(exc).__name__}: {exc}"
        finally:
            self._restore_patch()

        if destination is not None and self.video_error is None and self.temporary_path.exists():
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.parent.joinpath(destination.name).parent.mkdir(
                parents=True, exist_ok=True
            )
            os.replace(self.temporary_path, destination)
            return True, None

        try:
            self.temporary_path.unlink(missing_ok=True)
        except OSError:
            pass
        return False, self.video_error


def _mean(values: list[float]) -> float | None:
    return statistics.mean(values) if values else None


def _safe_float(value: Any) -> float | None:
    try:
        parsed = float(value)
        return parsed if math.isfinite(parsed) else None
    except (TypeError, ValueError):
        return None


def _one_episode(
    *,
    candidate,
    program_path: Path,
    seed: int,
    k: int,
    output_dir: Path,
    save_videos_over: float,
    record_video: bool,
    frame_stride: int,
    model_path: Path,
    verbose: bool,
) -> dict[str, Any]:
    from mtctc.config import MTCTCConfig
    from mtctc.env import MTCTCEnv
    from mtctc.agent import MTCTCAgent
    from mtctc.evaluator import evaluate as evaluate_mtctc

    started = time.perf_counter()
    env = None
    recorder = None
    temporary_video = output_dir / "videos" / f"_temporary_k{k}_seed{seed}.mp4"
    captured = io.StringIO()
    record: dict[str, Any] = {
        "seed": int(seed), "k": int(k), "status": "error",
        "video_saved": False, "video_path": None,
    }
    video_destination = None
    try:
        cfg = MTCTCConfig(seed=int(seed), cubes_per_color=int(k))
        env = MTCTCEnv(cfg=cfg, render=False)
        env.reset(seed=int(seed))
        initial_state = env.oracle_state()  # evaluator-only snapshot
        agent = MTCTCAgent(env)
        robot = EvolutionRobot(
            env,
            agent,
            debug_dir=output_dir / "debug_frames",
            seed=seed,
            k=k,
        )

        if record_video:
            recorder = EpisodeVideoRecorder(
                env, temporary_video, fps=20, frame_stride=frame_stride
            )

        def execute_policy():
            result = candidate.solve(
                robot,
                task={"family": "mtctc", "seed": int(seed),
                      "cubes_per_color": int(k)},
            )
            if not isinstance(result, dict):
                raise TypeError("Candidate solve() must return a dictionary")
            return result

        if verbose:
            agent_log = execute_policy()
        else:
            with contextlib.redirect_stdout(captured):
                agent_log = execute_policy()

        evaluation = evaluate_mtctc(env, initial_state, agent_log)
        trace_getter = getattr(env, "get_debug_pick_place_trace", None)
        trace = trace_getter() if callable(trace_getter) else []
        detections = agent_log.get("detections", []) or []
        vision_metrics = bm.calculate_vision_metrics(
            initial_state=initial_state,
            detections=detections,
            table_centers=cfg.table_centers,
            expected_cube_count=3 * int(k),
        )
        mechanical_metrics = bm.calculate_mechanical_metrics(
            k=int(k), agent_log=agent_log, evaluation=evaluation, trace=trace
        )
        placement_pct = _safe_float(
            mechanical_metrics.get("final_placement_success_pct")
        ) or 0.0

        record = {
            "seed": int(seed),
            "k": int(k),
            "status": "ok",
            "evaluation": evaluation,
            "vision": vision_metrics,
            "mechanics": mechanical_metrics,
            "agent": agent_log,
            "debug_trace": trace,
            "captured_console": captured.getvalue(),
            "duration_seconds": time.perf_counter() - started,
            "placement_success_pct": placement_pct,
            "video_saved": False,
            "video_path": None,
        }
        if recorder is not None and placement_pct > save_videos_over:
            safe_name = f"k{k}_seed{seed}_placed_{placement_pct:.1f}pct.mp4"
            video_destination = output_dir / "videos" / safe_name
        record["video_threshold_pct"] = float(save_videos_over)
        record["video_trigger_metric"] = "mechanics.final_placement_success_pct"

    except Exception as exc:
        record.update({
            "status": "error",
            "error": f"{type(exc).__name__}: {exc}",
            "captured_console": captured.getvalue(),
            "duration_seconds": time.perf_counter() - started,
        })
    finally:
        if recorder is not None:
            try:
                saved, video_error = recorder.finish(video_destination)
                record["video_saved"] = bool(saved)
                if saved and video_destination is not None:
                    record["video_path"] = str(video_destination.relative_to(output_dir))
                if video_error:
                    record["video_error"] = video_error
            except Exception as exc:
                record["video_saved"] = False
                record["video_error"] = f"{type(exc).__name__}: {exc}"
        if env is not None:
            env.close()

    return record


def _aggregate(episodes: list[dict[str, Any]], k_values: list[int]) -> list[dict[str, Any]]:
    aggregates = []
    for k in k_values:
        selected = [x for x in episodes if x.get("k") == k]
        ok = [x for x in selected if x.get("status") == "ok"]
        if not ok:
            aggregates.append({"k": k, "episodes": len(selected), "successful_runs": 0})
            continue

        def collect(section: str, metric: str):
            vals = []
            for ep in ok:
                val = _safe_float((ep.get(section) or {}).get(metric))
                if val is not None:
                    vals.append(val)
            return {
                "mean": _mean(vals),
                "std": statistics.stdev(vals) if len(vals) > 1 else 0.0 if vals else None,
                "n": len(vals),
            }

        successes = sum(bool(x.get("evaluation", {}).get("success")) for x in ok)
        aggregates.append({
            "k": k,
            "cubes_per_episode": 3 * k,
            "episodes": len(selected),
            "completed_runs": len(ok),
            "error_runs": len(selected) - len(ok),
            "full_task_success_count": successes,
            "full_task_success_pct": 100.0 * successes / len(ok),
            "vision": {
                metric: collect("vision", metric) for metric in (
                    "detection_precision_pct", "detection_recall_pct",
                    "detection_f1_pct", "color_accuracy_pct",
                    "table_mapping_accuracy_pct", "mean_world_position_error_m",
                )
            },
            "mechanics": {
                metric: collect("mechanics", metric) for metric in (
                    "final_placement_success_pct", "stacking_success_pct",
                    "grasp_success_pct", "lift_success_pct",
                    "transport_retention_pct", "release_completion_pct",
                    "mean_final_xy_error_m", "mean_final_z_error_m",
                )
            },
            "videos_saved": sum(bool(x.get("video_saved")) for x in ok),
        })
    return aggregates


def _save_results(output_dir: Path, episodes: list[dict[str, Any]], aggregates: list[dict[str, Any]]) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "episodes.json").write_text(
        json.dumps(bm.json_safe(episodes), indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    (output_dir / "summary.json").write_text(
        json.dumps(bm.json_safe(aggregates), indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    fields = [
        "k", "seed", "status", "duration_seconds", "task_success",
        "placement_success_pct", "stacking_success_pct",
        "detection_precision_pct", "detection_recall_pct",
        "mean_world_position_error_m", "sim_steps", "video_saved",
        "video_path", "error",
    ]
    with (output_dir / "episodes.csv").open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for ep in episodes:
            evaluation = ep.get("evaluation", {}) or {}
            vision = ep.get("vision", {}) or {}
            mechanics = ep.get("mechanics", {}) or {}
            writer.writerow({
                "k": ep.get("k"),
                "seed": ep.get("seed"),
                "status": ep.get("status"),
                "duration_seconds": ep.get("duration_seconds"),
                "task_success": evaluation.get("success"),
                "placement_success_pct": mechanics.get("final_placement_success_pct"),
                "stacking_success_pct": mechanics.get("stacking_success_pct"),
                "detection_precision_pct": vision.get("detection_precision_pct"),
                "detection_recall_pct": vision.get("detection_recall_pct"),
                "mean_world_position_error_m": vision.get("mean_world_position_error_m"),
                "sim_steps": evaluation.get("sim_steps"),
                "video_saved": ep.get("video_saved"),
                "video_path": ep.get("video_path"),
                "error": ep.get("error"),
            })

    lines = [
        "# MTCTC evolved-policy benchmark",
        "",
        f"Generated: {datetime.now().astimezone().isoformat(timespec='seconds')}",
        "Success criterion: independent mtctc.evaluator.evaluate() success flag.",
        "Video criterion: final_placement_success_pct strictly greater than configured threshold.",
        "",
    ]
    for item in aggregates:
        lines += [
            f"## k={item['k']} ({item.get('cubes_per_episode', 3 * item['k'])} cubes)",
            f"Episodes: {item['episodes']}; errors: {item.get('error_runs', 0)}; "
            f"full task success: {item.get('full_task_success_count', 0)}/"
            f"{item.get('completed_runs', 0)} "
            f"({item.get('full_task_success_pct', 0.0):.2f}%)",
            f"Mean final placement: {item.get('mechanics', {}).get('final_placement_success_pct', {}).get('mean')}",
            f"Mean stacking: {item.get('mechanics', {}).get('stacking_success_pct', {}).get('mean')}",
            f"Videos saved: {item.get('videos_saved', 0)}",
            "",
        ]
    (output_dir / "report.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark an evolved MTCTC robot policy over k and seeds")
    parser.add_argument("--program", required=True, help="Python file defining solve(robot, task=None)")
    parser.add_argument("--seeds", type=int, default=10, help="Number of consecutive test seeds per k")
    parser.add_argument("--start-seed", type=int, default=100)
    parser.add_argument("--k-values", type=int, nargs="+", default=[1, 2, 3, 4])
    parser.add_argument("--model", default="runs/segment/runs/mtctc/yolo11s_seg_gpu/weights/best.pt")
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--save-videos-over", type=float, default=45.0,
                        help="Keep MP4 only when final cube placement success is strictly above this percent")
    parser.add_argument("--no-video", action="store_true")
    parser.add_argument("--frame-stride", type=int, default=24)
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()

    if args.seeds < 1 or args.start_seed < 0:
        raise SystemExit("--seeds must be positive and --start-seed non-negative")
    if not args.k_values or any(k < 1 for k in args.k_values):
        raise SystemExit("--k-values must contain positive integers")
    if not 0 <= args.save_videos_over <= 100:
        raise SystemExit("--save-videos-over must be between 0 and 100")

    program_path = Path(args.program).resolve()
    if not program_path.is_file():
        raise SystemExit(f"Policy not found: {program_path}")
    model_path = Path(args.model)
    if not model_path.is_absolute():
        model_path = (ROOT / model_path).resolve()
    if not model_path.is_file():
        raise SystemExit(f"YOLO weights not found: {model_path}")
    os.environ["MTCTC_YOLO_MODEL"] = str(model_path)
    os.environ.setdefault("MTCTC_DEVICE", "0")

    # The final policy is generated code. Benchmarking needs no provider key,
    # so remove credentials before importing/executing that code.
    for env_name in list(os.environ):
        upper = env_name.upper()
        if "API_KEY" in upper or "APIKEY" in upper:
            os.environ.pop(env_name, None)

    candidate = _load_candidate(program_path)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = Path(args.output_dir) if args.output_dir else ROOT / "final_experiments" / f"policy_benchmark_{timestamp}"
    if not output_dir.is_absolute():
        output_dir = (ROOT / output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "policy_under_test.py").write_text(program_path.read_text(encoding="utf-8"), encoding="utf-8")

    seeds = list(range(args.start_seed, args.start_seed + args.seeds))
    metadata = {
        "started_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "program": str(program_path),
        "program_sha256": __import__("hashlib").sha256(program_path.read_bytes()).hexdigest(),
        "yolo_model": str(model_path),
        "seeds": seeds,
        "k_values": args.k_values,
        "episodes_planned": len(seeds) * len(args.k_values),
        "video_threshold_pct": args.save_videos_over,
        "video_trigger_metric": "mechanics.final_placement_success_pct",
        "record_video": not args.no_video,
        "python": sys.version,
        "platform": platform.platform(),
    }
    (output_dir / "manifest.json").write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")

    episodes: list[dict[str, Any]] = []
    total = len(seeds) * len(args.k_values)
    index = 0
    for k in args.k_values:
        for seed in seeds:
            index += 1
            print(f"[{index}/{total}] policy={program_path.name} k={k} seed={seed}", flush=True)
            episode = _one_episode(
                candidate=candidate,
                program_path=program_path,
                seed=seed,
                k=k,
                output_dir=output_dir,
                save_videos_over=args.save_videos_over,
                record_video=not args.no_video,
                frame_stride=args.frame_stride,
                model_path=model_path,
                verbose=args.verbose,
            )
            episodes.append(episode)
            if episode.get("status") == "ok":
                print(
                    "  result: task_success={}; placed={:.1f}%; stacking={}; video={}".format(
                        episode.get("evaluation", {}).get("success"),
                        episode.get("mechanics", {}).get("final_placement_success_pct", 0.0) or 0.0,
                        episode.get("mechanics", {}).get("stacking_success_pct"),
                        episode.get("video_path") or "not saved",
                    ), flush=True,
                )
            else:
                print(f"  ERROR: {episode.get('error')}", flush=True)
            aggregates = _aggregate(episodes, args.k_values)
            _save_results(output_dir, episodes, aggregates)

    metadata["finished_at"] = datetime.now().astimezone().isoformat(timespec="seconds")
    metadata["episodes_completed"] = len(episodes)
    metadata["episode_errors"] = sum(x.get("status") != "ok" for x in episodes)
    (output_dir / "manifest.json").write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nBenchmark complete. Results: {output_dir}", flush=True)


if __name__ == "__main__":
    main()
