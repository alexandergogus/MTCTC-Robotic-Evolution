from __future__ import annotations

import argparse
import contextlib
import csv
import io
import json
import math
import statistics
import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

from mtctc.config import MTCTCConfig
from mtctc.env import MTCTCEnv
from mtctc.agent import MTCTCAgent
from mtctc.evaluator import evaluate
from mtctc.scene import COLOR_ORDER


# ------------------------------------------------------------
# Configuration
# ------------------------------------------------------------

DEFAULT_K_VALUES = [2, 3, 4, 5, 6]

# Maximum distance between a predicted cube position and a
# ground-truth cube position for detection matching.
DETECTION_MATCH_TOLERANCE = 0.055

# Evaluator-style placement tolerance.
PLACEMENT_XY_TOLERANCE = 0.045
PLACEMENT_Z_TOLERANCE = 0.018

OUTPUT_ROOT = Path("benchmark_results")


# ------------------------------------------------------------
# General helpers
# ------------------------------------------------------------

def safe_float(value: Any) -> float | None:
    try:
        result = float(value)
        if math.isfinite(result):
            return result
    except (TypeError, ValueError):
        pass
    return None


def percentage(numerator: int, denominator: int) -> float | None:
    if denominator <= 0:
        return None
    return 100.0 * numerator / denominator


def mean_or_none(values: list[float]) -> float | None:
    clean = []

    for value in values:
        parsed = safe_float(value)
        if parsed is not None:
            clean.append(parsed)

    return statistics.mean(clean) if clean else None


def std_or_none(values: list[float]) -> float | None:
    clean = []

    for value in values:
        parsed = safe_float(value)
        if parsed is not None:
            clean.append(parsed)

    return statistics.stdev(clean) if len(clean) >= 2 else None


def nearest_table(position, table_centers) -> int:
    xy = np.asarray(position, dtype=float)[:2]
    centers = np.asarray(table_centers, dtype=float)[:, :2]

    distances = np.linalg.norm(
        centers - xy[None, :],
        axis=1,
    )

    return int(np.argmin(distances))


def json_safe(value: Any):
    """Convert NumPy values and non-finite floats to JSON-safe values."""

    if isinstance(value, dict):
        return {
            str(k): json_safe(v)
            for k, v in value.items()
        }

    if isinstance(value, (list, tuple)):
        return [
            json_safe(v)
            for v in value
        ]

    if isinstance(value, np.ndarray):
        return json_safe(value.tolist())

    if isinstance(value, (np.bool_, bool)):
        return bool(value)

    if isinstance(value, np.integer):
        return int(value)

    if isinstance(value, (np.floating, float)):
        number = float(value)
        return number if math.isfinite(number) else None

    return value


# ------------------------------------------------------------
# Vision metrics
# ------------------------------------------------------------

def greedy_position_matching(
    ground_truth: list[dict],
    predictions: list[dict],
    tolerance: float,
):
    """
    One-to-one matching based on 3D world position.

    Color is deliberately ignored here. This lets us measure
    color classification separately from object detection.
    """

    candidates = []

    for gt_index, gt in enumerate(ground_truth):
        gt_position = np.asarray(
            gt["position"],
            dtype=float,
        )[:3]

        for pred_index, pred in enumerate(predictions):
            if "position" not in pred:
                continue

            pred_position = np.asarray(
                pred["position"],
                dtype=float,
            )[:3]

            if (
                pred_position.shape != (3,)
                or not np.all(np.isfinite(pred_position))
            ):
                continue

            distance = float(
                np.linalg.norm(gt_position - pred_position)
            )

            if distance <= tolerance:
                candidates.append(
                    (distance, gt_index, pred_index)
                )

    candidates.sort(key=lambda item: item[0])

    used_gt = set()
    used_predictions = set()
    matches = []

    for distance, gt_index, pred_index in candidates:
        if gt_index in used_gt:
            continue

        if pred_index in used_predictions:
            continue

        used_gt.add(gt_index)
        used_predictions.add(pred_index)

        matches.append({
            "gt_index": gt_index,
            "prediction_index": pred_index,
            "distance": distance,
        })

    return matches


def calculate_vision_metrics(
    initial_state: list[dict],
    detections: list[dict],
    table_centers,
    expected_cube_count: int,
):
    """
    Compare RGB-derived detections with evaluator-only initial state.

    The ground-truth state is used here only for scoring.
    It is never passed into MTCTCAgent.
    """

    ground_truth = [
        {
            "color": str(cube["color"]).lower(),
            "position": list(cube["position"]),
            "table": int(
                cube.get(
                    "table",
                    nearest_table(
                        cube["position"],
                        table_centers,
                    ),
                )
            ),
        }
        for cube in initial_state
    ]

    predictions = [
        detection
        for detection in detections
        if (
            isinstance(detection, dict)
            and detection.get("position") is not None
        )
    ]

    matches = greedy_position_matching(
        ground_truth,
        predictions,
        DETECTION_MATCH_TOLERANCE,
    )

    true_detections = len(matches)
    prediction_count = len(predictions)
    ground_truth_count = len(ground_truth)

    precision = percentage(
        true_detections,
        prediction_count,
    )

    recall = percentage(
        true_detections,
        ground_truth_count,
    )

    if (
        precision is not None
        and recall is not None
        and precision + recall > 0
    ):
        f1 = (
            2.0 * precision * recall
            / (precision + recall)
        )
    else:
        f1 = 0.0

    color_correct = 0
    table_correct = 0
    position_errors = []

    for match in matches:
        gt = ground_truth[match["gt_index"]]
        pred = predictions[match["prediction_index"]]

        predicted_color = str(
            pred.get("color", "")
        ).lower()

        if predicted_color == gt["color"]:
            color_correct += 1

        predicted_table = nearest_table(
            pred["position"],
            table_centers,
        )

        actual_table = int(gt["table"])

        if predicted_table == actual_table:
            table_correct += 1

        position_errors.append(
            float(match["distance"])
        )

    color_accuracy = percentage(
        color_correct,
        true_detections,
    )

    table_mapping_accuracy = percentage(
        table_correct,
        true_detections,
    )

    # Diagnostic only. This is not a bounding-box accuracy score.
    bbox_count = sum(
        1
        for detection in predictions
        if detection.get("bbox") is not None
    )

    # Current YOLOPerception.detect() does not return masks,
    # and the environment does not currently provide GT image masks.
    segmentation_iou = None
    bbox_map50 = None

    return {
        "ground_truth_objects": ground_truth_count,
        "expected_cube_count": expected_cube_count,
        "predicted_objects": prediction_count,
        "matched_objects": true_detections,

        "detection_precision_pct": precision,
        "detection_recall_pct": recall,
        "detection_f1_pct": f1,

        "color_accuracy_pct": color_accuracy,
        "table_mapping_accuracy_pct": table_mapping_accuracy,

        "mean_world_position_error_m": mean_or_none(
            position_errors
        ),

        "predictions_with_bbox": bbox_count,
        "bbox_output_coverage_pct": percentage(
            bbox_count,
            prediction_count,
        ),

        "segmentation_mean_iou_pct": segmentation_iou,
        "bbox_map50_pct": bbox_map50,

        "detection_match_tolerance_m": (
            DETECTION_MATCH_TOLERANCE
        ),
    }


# ------------------------------------------------------------
# Mechanical metrics
# ------------------------------------------------------------

def _trace_stage_map(trace: list[dict]) -> dict:
    """
    Group stage checkpoints by task job.

    Expected job fields:
        color, table, level

    Expected checkpoint stages:
        before_grasp, after_close, after_lift,
        after_transport, after_release
    """

    grouped = defaultdict(dict)

    for record in trace or []:
        if not isinstance(record, dict):
            continue

        job = record.get("job") or {}

        color = job.get(
            "color",
            record.get("color"),
        )

        table = job.get(
            "table",
            record.get("table"),
        )

        level = job.get(
            "level",
            record.get("level"),
        )

        if (
            color is None
            or table is None
            or level is None
        ):
            continue

        key = (
            str(color),
            int(table),
            int(level),
        )

        stage = record.get("stage")

        if stage:
            grouped[key][str(stage)] = record

    return grouped


def _record_position(record: dict | None):
    if not record:
        return None

    position = record.get("position")

    if position is None:
        position = record.get("cube_position")

    if position is None:
        return None

    try:
        result = np.asarray(
            position,
            dtype=float,
        )[:3]

        if (
            result.shape == (3,)
            and np.all(np.isfinite(result))
        ):
            return result

    except (TypeError, ValueError):
        pass

    return None


def _record_both_fingers(record: dict | None):
    if not record:
        return False

    if "both_contact_now" in record:
        return bool(record["both_contact_now"])

    left = record.get(
        "left_contact_now",
        record.get("left_contact", False),
    )

    right = record.get(
        "right_contact_now",
        record.get("right_contact", False),
    )

    return bool(left and right)


def _record_any_finger(record: dict | None):
    if not record:
        return False

    if "any_contact_now" in record:
        return bool(record["any_contact_now"])

    return bool(
        record.get(
            "left_contact_now",
            record.get("left_contact", False),
        )
        or record.get(
            "right_contact_now",
            record.get("right_contact", False),
        )
    )


def calculate_mechanical_metrics(
    k: int,
    agent_log: dict,
    evaluation: dict,
    trace: list[dict],
):
    expected_total = 3 * k

    grouped = _trace_stage_map(trace)

    grasp_successes = 0
    lift_successes = 0
    transport_retention_successes = 0
    release_successes = 0

    stage_records_available = bool(grouped)

    for stages in grouped.values():
        before = _record_position(
            stages.get("before_grasp")
        )

        after_lift = _record_position(
            stages.get("after_lift")
        )

        after_transport = _record_position(
            stages.get("after_transport")
        )

        after_release = stages.get("after_release")

        # Grasp: both fingers contact the cube after the lift attempt.
        if (
            after_lift is not None
            and _record_both_fingers(
                stages.get("after_lift")
            )
        ):
            grasp_successes += 1

        # Lift: upward movement of at least 6 cm with both fingers
        # maintaining contact.
        if (
            before is not None
            and after_lift is not None
        ):
            lifted_distance = float(
                after_lift[2] - before[2]
            )

            if (
                lifted_distance >= 0.06
                and _record_both_fingers(
                    stages.get("after_lift")
                )
            ):
                lift_successes += 1

        # Transport: cube remains held after transport.
        if (
            after_transport is not None
            and _record_both_fingers(
                stages.get("after_transport")
            )
        ):
            transport_retention_successes += 1

        # Release completion: finger contact has ended.
        # This does not necessarily mean placement was successful.
        if (
            after_release is not None
            and not _record_any_finger(after_release)
        ):
            release_successes += 1

    # --------------------------------------------------------
    # Final geometric placement
    # --------------------------------------------------------

    placements = evaluation.get("placements", [])

    placements_by_color = defaultdict(list)

    for placement in placements:
        color = placement.get("color")

        if color is not None:
            placements_by_color[str(color).lower()].append(
                placement
            )

    final_placement_successes = 0
    stacking_successes = 0
    measured_final_cubes = 0

    final_xy_errors = []
    final_z_errors = []

    # Current MTCTC configuration defaults.
    # These match the current project scene configuration.
    table_top = 0.30
    cube_half = 0.025

    for color in COLOR_ORDER:
        color_placements = placements_by_color.get(
            str(color).lower(),
            [],
        )

        ordered = sorted(
            color_placements,
            key=lambda item: float(
                item["position"][2]
            ),
        )

        for level, placement in enumerate(ordered):
            position = np.asarray(
                placement["position"],
                dtype=float,
            )

            expected_z = (
                table_top
                + cube_half
                + 2.0 * cube_half * level
            )

            xy_error = safe_float(
                placement.get("xy_error")
            )

            z_error = abs(
                float(position[2]) - expected_z
            )

            measured_final_cubes += 1

            if xy_error is not None:
                final_xy_errors.append(xy_error)

            final_z_errors.append(z_error)

            xy_ok = (
                xy_error is not None
                and xy_error <= PLACEMENT_XY_TOLERANCE
            )

            z_ok = (
                z_error <= PLACEMENT_Z_TOLERANCE
            )

            if xy_ok and z_ok:
                final_placement_successes += 1

            # First cube is the tower base, not a stacking operation.
            if level > 0 and xy_ok and z_ok:
                stacking_successes += 1

    expected_stack_operations = 3 * max(
        0,
        k - 1,
    )

    failures = agent_log.get("failures", []) or []

    verification_failures = (
        agent_log.get("verification_failures", []) or []
    )

    return {
        "stage_trace_available": stage_records_available,
        "stage_jobs_recorded": len(grouped),

        "grasp_success_pct": (
            percentage(
                grasp_successes,
                expected_total,
            )
            if stage_records_available
            else None
        ),

        "lift_success_pct": (
            percentage(
                lift_successes,
                expected_total,
            )
            if stage_records_available
            else None
        ),

        "transport_retention_pct": (
            percentage(
                transport_retention_successes,
                expected_total,
            )
            if stage_records_available
            else None
        ),

        "release_completion_pct": (
            percentage(
                release_successes,
                expected_total,
            )
            if stage_records_available
            else None
        ),

        "final_placement_success_pct": percentage(
            final_placement_successes,
            expected_total,
        ),

        "stacking_success_pct": percentage(
            stacking_successes,
            expected_stack_operations,
        ),

        "mean_final_xy_error_m": mean_or_none(
            final_xy_errors
        ),

        "mean_final_z_error_m": mean_or_none(
            final_z_errors
        ),

        "agent_attempted": int(
            agent_log.get("attempted", 0)
        ),

        "agent_completed": int(
            agent_log.get("completed", 0)
        ),

        "agent_failures": len(failures),

        "verification_failures": len(
            verification_failures
        ),

        "all_towers_horizontal_ok": evaluation.get(
            "horizontal_alignment_ok"
        ),

        "all_towers_vertical_ok": evaluation.get(
            "vertical_alignment_ok"
        ),

        "all_cubes_stable": evaluation.get("stable"),

        "overall_task_success": evaluation.get("success"),
    }


# ------------------------------------------------------------
# One episode
# ------------------------------------------------------------

def run_one_episode(
    seed: int,
    k: int,
    verbose: bool = False,
):
    """
    Run exactly one episode.

    The agent receives only its normal RGB/API interface.
    Ground truth is read only for evaluator and benchmark scoring.
    """

    cfg = MTCTCConfig(
        cubes_per_color=int(k)
    )

    env = MTCTCEnv(
        cfg=cfg,
        render=False,
    )

    captured_output = io.StringIO()

    try:
        env.reset(seed=int(seed))

        # Evaluator-only snapshot, before the robot starts moving.
        initial_state = env.oracle_state()

        agent = MTCTCAgent(env)

        if verbose:
            agent_log = agent.run()

            evaluation = evaluate(
                env,
                initial_state,
                agent_log,
            )

        else:
            with contextlib.redirect_stdout(
                captured_output
            ):
                agent_log = agent.run()

                evaluation = evaluate(
                    env,
                    initial_state,
                    agent_log,
                )

        # Diagnostic-only trace. It is not passed to the agent.
        trace_getter = getattr(
            env,
            "get_debug_pick_place_trace",
            None,
        )

        if callable(trace_getter):
            trace = trace_getter()
        else:
            trace = []

        # Current agent log uses "detections".
        detections = (
            agent_log.get("detections", []) or []
        )

        vision_metrics = calculate_vision_metrics(
            initial_state=initial_state,
            detections=detections,
            table_centers=cfg.table_centers,
            expected_cube_count=3 * k,
        )

        mechanical_metrics = calculate_mechanical_metrics(
            k=k,
            agent_log=agent_log,
            evaluation=evaluation,
            trace=trace,
        )

        return {
            "seed": int(seed),
            "k": int(k),
            "status": "ok",

            "vision": vision_metrics,
            "mechanics": mechanical_metrics,

            "evaluation": evaluation,
            "agent": agent_log,

            "debug_trace": trace,
            "captured_console": captured_output.getvalue(),
        }

    except Exception as exc:
        return {
            "seed": int(seed),
            "k": int(k),
            "status": "error",

            "error": repr(exc),

            "vision": {},
            "mechanics": {},
            "evaluation": {},
            "agent": {},

            "debug_trace": [],
            "captured_console": captured_output.getvalue(),
        }

    finally:
        env.close()


# ------------------------------------------------------------
# Aggregation
# ------------------------------------------------------------

VISION_PERCENT_METRICS = [
    "detection_precision_pct",
    "detection_recall_pct",
    "detection_f1_pct",
    "color_accuracy_pct",
    "table_mapping_accuracy_pct",
    "bbox_output_coverage_pct",
]

VISION_ERROR_METRICS = [
    "mean_world_position_error_m",
]

MECHANICAL_PERCENT_METRICS = [
    "grasp_success_pct",
    "lift_success_pct",
    "transport_retention_pct",
    "release_completion_pct",
    "final_placement_success_pct",
    "stacking_success_pct",
]

MECHANICAL_ERROR_METRICS = [
    "mean_final_xy_error_m",
    "mean_final_z_error_m",
]


def aggregate_metric(
    episodes: list[dict],
    section: str,
    metric: str,
):
    values = []

    for episode in episodes:
        value = (
            episode
            .get(section, {})
            .get(metric)
        )

        if value is not None:
            parsed = safe_float(value)

            if parsed is not None:
                values.append(parsed)

    return {
        "mean": mean_or_none(values),
        "std": std_or_none(values),
        "n": len(values),
    }


def aggregate_for_k(
    episodes: list[dict],
    k: int,
):
    successful_runs = [
        episode
        for episode in episodes
        if episode.get("status") == "ok"
    ]

    failed_runs = [
        episode
        for episode in episodes
        if episode.get("status") != "ok"
    ]

    expected_episodes = len(episodes)

    overall_successes = sum(
        bool(
            ep.get("evaluation", {}).get(
                "success",
                False,
            )
        )
        for ep in successful_runs
    )

    result = {
        "k": k,
        "expected_cubes_per_episode": 3 * k,

        "episodes": expected_episodes,
        "completed_episodes": len(successful_runs),
        "failed_episodes": len(failed_runs),

        "overall_task_success_pct": percentage(
            overall_successes,
            expected_episodes,
        ),

        "vision": {},
        "mechanics": {},
    }

    for metric in (
        VISION_PERCENT_METRICS
        + VISION_ERROR_METRICS
    ):
        result["vision"][metric] = aggregate_metric(
            successful_runs,
            "vision",
            metric,
        )

    for metric in (
        MECHANICAL_PERCENT_METRICS
        + MECHANICAL_ERROR_METRICS
    ):
        result["mechanics"][metric] = aggregate_metric(
            successful_runs,
            "mechanics",
            metric,
        )

    return result


# ------------------------------------------------------------
# Human-readable report
# ------------------------------------------------------------

def format_metric(
    metric_data: dict,
    suffix: str = "%",
) -> str:
    mean = metric_data.get("mean")
    std = metric_data.get("std")
    n = metric_data.get("n", 0)

    if mean is None:
        return "N/A"

    if std is None:
        return f"{mean:.2f}{suffix} (n={n})"

    return (
        f"{mean:.2f} ± {std:.2f}"
        f"{suffix} (n={n})"
    )


def write_text_report(
    path: Path,
    aggregates: list[dict],
    seeds: list[int],
):
    lines = []

    lines.append("MTCTC BENCHMARK REPORT")
    lines.append("=" * 72)

    lines.append(
        "Generated: "
        + datetime.now().isoformat(
            timespec="seconds"
        )
    )

    lines.append(f"Seeds: {len(seeds)}")

    lines.append(
        f"Seed range: {seeds[0]} ... {seeds[-1]}"
    )

    lines.append("k means cubes per color.")
    lines.append("Total cubes per episode = 3 * k.")
    lines.append("")

    for result in aggregates:
        k = result["k"]

        lines.append("=" * 72)
        lines.append(
            f"BLOCK COUNT k={k} | {3 * k} total cubes"
        )
        lines.append("=" * 72)

        lines.append(
            f"Episodes: {result['completed_episodes']}/"
            f"{result['episodes']} completed; "
            f"{result['failed_episodes']} errors"
        )

        lines.append(
            "Overall task success: "
            + format_metric({
                "mean": result["overall_task_success_pct"],
                "std": None,
                "n": result["episodes"],
            })
        )

        lines.append("")
        lines.append("COMPUTER VISION MODEL")
        lines.append("-" * 40)

        vision = result["vision"]

        lines.append(
            "Segmentation mean IoU: N/A "
            "(ground-truth image masks are not exposed)"
        )

        lines.append(
            "Detection box mAP@50: N/A "
            "(ground-truth image boxes are not exposed)"
        )

        lines.append(
            "Detection precision: "
            + format_metric(
                vision["detection_precision_pct"]
            )
        )

        lines.append(
            "Detection recall: "
            + format_metric(
                vision["detection_recall_pct"]
            )
        )

        lines.append(
            "Detection F1: "
            + format_metric(
                vision["detection_f1_pct"]
            )
        )

        lines.append(
            "Color classification accuracy: "
            + format_metric(
                vision["color_accuracy_pct"]
            )
        )

        lines.append(
            "Detection-to-table mapping accuracy: "
            + format_metric(
                vision["table_mapping_accuracy_pct"]
            )
        )

        lines.append(
            "Bounding-box output coverage: "
            + format_metric(
                vision["bbox_output_coverage_pct"]
            )
        )

        lines.append(
            "Mean world-position error: "
            + format_metric(
                vision["mean_world_position_error_m"],
                suffix=" m",
            )
        )

        lines.append("")
        lines.append("MECHANICAL MODEL")
        lines.append("-" * 40)

        mechanics = result["mechanics"]

        lines.append(
            "Grasp success: "
            + format_metric(
                mechanics["grasp_success_pct"]
            )
        )

        lines.append(
            "Lift success: "
            + format_metric(
                mechanics["lift_success_pct"]
            )
        )

        lines.append(
            "Transport retention: "
            + format_metric(
                mechanics["transport_retention_pct"]
            )
        )

        lines.append(
            "Release completion: "
            + format_metric(
                mechanics["release_completion_pct"]
            )
        )

        lines.append(
            "Final placement success: "
            + format_metric(
                mechanics["final_placement_success_pct"]
            )
        )

        lines.append(
            "Stacking success: "
            + format_metric(
                mechanics["stacking_success_pct"]
            )
        )

        lines.append(
            "Mean final XY error: "
            + format_metric(
                mechanics["mean_final_xy_error_m"],
                suffix=" m",
            )
        )

        lines.append(
            "Mean final Z error: "
            + format_metric(
                mechanics["mean_final_z_error_m"],
                suffix=" m",
            )
        )

        lines.append("")

    path.write_text(
        "\n".join(lines),
        encoding="utf-8",
    )


# ------------------------------------------------------------
# CSV export
# ------------------------------------------------------------

def write_episodes_csv(
    path: Path,
    episodes: list[dict],
):
    """
    Export one row per (k, seed).

    Important:
    fieldnames must be a list of column names, not a string.
    """

    csv_fields = [
        "k",
        "seed",
        "status",
        "duration_seconds",
        "overall_success",

        # Vision
        "detection_precision_pct",
        "detection_recall_pct",
        "detection_f1_pct",
        "color_accuracy_pct",
        "table_mapping_accuracy_pct",
        "mean_world_position_error_m",
        "bbox_output_coverage_pct",

        # Mechanics
        "grasp_success_pct",
        "lift_success_pct",
        "transport_retention_pct",
        "release_completion_pct",
        "final_placement_success_pct",
        "stacking_success_pct",

        "mean_final_xy_error_m",
        "mean_final_z_error_m",

        # Agent
        "agent_attempted",
        "agent_completed",
        "agent_failures",
    ]

    with path.open(
        "w",
        newline="",
        encoding="utf-8-sig",
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=csv_fields,
            extrasaction="raise",
        )

        writer.writeheader()

        for episode in episodes:
            vision = episode.get("vision", {})
            mechanics = episode.get("mechanics", {})
            evaluation = episode.get("evaluation", {})

            row = {
                "k": episode.get("k"),
                "seed": episode.get("seed"),
                "status": episode.get("status"),
                "duration_seconds": episode.get(
                    "duration_seconds"
                ),

                "overall_success": evaluation.get(
                    "success"
                ),

                **{
                    metric: vision.get(metric)
                    for metric in (
                        VISION_PERCENT_METRICS
                        + VISION_ERROR_METRICS
                    )
                },

                **{
                    metric: mechanics.get(metric)
                    for metric in (
                        MECHANICAL_PERCENT_METRICS
                        + MECHANICAL_ERROR_METRICS
                    )
                },

                "agent_attempted": mechanics.get(
                    "agent_attempted"
                ),

                "agent_completed": mechanics.get(
                    "agent_completed"
                ),

                "agent_failures": mechanics.get(
                    "agent_failures"
                ),
            }

            writer.writerow(row)


# ------------------------------------------------------------
# Main benchmark loop
# ------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description=(
            "Run MTCTC benchmark over seeds and cube counts."
        )
    )

    parser.add_argument(
        "--seeds",
        type=int,
        default=30,
        help="Number of seeds per k value.",
    )

    parser.add_argument(
        "--start-seed",
        type=int,
        default=0,
        help="First seed. Seeds are consecutive.",
    )

    parser.add_argument(
        "--k-values",
        type=int,
        nargs="+",
        default=DEFAULT_K_VALUES,
        help=(
            "Cubes per color, e.g. "
            "--k-values 2 3 4 5 6."
        ),
    )

    parser.add_argument(
        "--verbose",
        action="store_true",
        help=(
            "Print all YOLO and robot logs "
            "for every episode."
        ),
    )

    args = parser.parse_args()

    if args.seeds < 1:
        raise ValueError(
            "--seeds must be at least 1."
        )

    if any(k < 1 for k in args.k_values):
        raise ValueError(
            "Every k value must be at least 1."
        )

    if not args.k_values:
        raise ValueError(
            "At least one k value must be provided."
        )

    seeds = list(
        range(
            args.start_seed,
            args.start_seed + args.seeds,
        )
    )

    timestamp = datetime.now().strftime(
        "%Y%m%d_%H%M%S"
    )

    output_dir = (
        OUTPUT_ROOT
        / f"benchmark_{timestamp}"
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    all_episodes = []
    aggregates = []

    total_runs = (
        len(args.k_values) * len(seeds)
    )

    run_number = 0

    print("\nMTCTC BENCHMARK")
    print("=" * 60)

    print(f"Seeds per k: {len(seeds)}")

    print(
        f"Seed range: {seeds[0]} ... {seeds[-1]}"
    )

    print(f"k values: {args.k_values}")
    print(f"Total episodes: {total_runs}")

    print(
        f"Output directory: {output_dir.resolve()}"
    )

    print("=" * 60)

    for k in args.k_values:
        k_episodes = []

        print(
            f"\n\n########## k={k} | "
            f"{3 * k} cubes ##########"
        )

        for seed in seeds:
            run_number += 1

            started = time.perf_counter()

            print(
                f"\n[{run_number}/{total_runs}] "
                f"Running k={k}, seed={seed} ...",
                flush=True,
            )

            episode = run_one_episode(
                seed=seed,
                k=k,
                verbose=args.verbose,
            )

            duration = (
                time.perf_counter() - started
            )

            episode["duration_seconds"] = duration

            k_episodes.append(episode)
            all_episodes.append(episode)

            if episode["status"] == "ok":
                success = episode[
                    "evaluation"
                ].get("success", False)

                recall = episode[
                    "vision"
                ].get("detection_recall_pct")

                placement = episode[
                    "mechanics"
                ].get("final_placement_success_pct")

                print(
                    f"Finished: success={success}, "
                    f"detection_recall={recall}, "
                    f"placement={placement}, "
                    f"time={duration:.1f}s",
                    flush=True,
                )

            else:
                print(
                    f"ERROR: {episode.get('error')}",
                    flush=True,
                )

                error_log = (
                    output_dir
                    / f"error_k{k}_seed{seed}.txt"
                )

                error_log.write_text(
                    episode.get(
                        "captured_console",
                        "",
                    )
                    + "\n"
                    + str(episode.get("error")),
                    encoding="utf-8",
                )

            # Save after every episode so an interrupted
            # benchmark does not lose previous results.
            episode_file = (
                output_dir / "episodes.json"
            )

            episode_file.write_text(
                json.dumps(
                    json_safe(all_episodes),
                    indent=2,
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )

        aggregate = aggregate_for_k(
            k_episodes,
            k,
        )

        aggregates.append(aggregate)

        print(
            f"\n--- SUMMARY FOR k={k} ---"
        )

        print(
            "Overall success:",
            aggregate["overall_task_success_pct"],
        )

        print(
            "Detection recall:",
            aggregate["vision"][
                "detection_recall_pct"
            ],
        )

        print(
            "Color accuracy:",
            aggregate["vision"][
                "color_accuracy_pct"
            ],
        )

        print(
            "Table mapping:",
            aggregate["vision"][
                "table_mapping_accuracy_pct"
            ],
        )

        print(
            "Final placement:",
            aggregate["mechanics"][
                "final_placement_success_pct"
            ],
        )

        print(
            "Stacking:",
            aggregate["mechanics"][
                "stacking_success_pct"
            ],
        )

        # Save aggregate results after each k block as well.
        (output_dir / "summary.json").write_text(
            json.dumps(
                json_safe(aggregates),
                indent=2,
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )

    # --------------------------------------------------------
    # Save final files
    # --------------------------------------------------------

    (output_dir / "summary.json").write_text(
        json.dumps(
            json_safe(aggregates),
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    # One row per (k, seed).
    csv_path = output_dir / "episodes.csv"

    write_episodes_csv(
        csv_path,
        all_episodes,
    )

    report_path = output_dir / "report.txt"

    write_text_report(
        report_path,
        aggregates,
        seeds,
    )

    print("\n\nBENCHMARK FINISHED")
    print("=" * 60)

    print(
        f"Report:       {report_path.resolve()}"
    )

    print(
        f"Episode CSV:  {csv_path.resolve()}"
    )

    print(
        "Summary JSON: "
        f"{(output_dir / 'summary.json').resolve()}"
    )

    print("=" * 60)


if __name__ == "__main__":
    main()
