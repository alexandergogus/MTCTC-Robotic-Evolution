
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from mtctc.config import MTCTCConfig
from mtctc.env import MTCTCEnv
from mtctc.agent import MTCTCAgent


# ============================================================
# Configuration
# ============================================================

SEED = 7
CUBES_PER_COLOR = 2

TARGET_XY = np.array(
    [0.648807, 0.354736],
    dtype=float,
)

# Test the height range more precisely.
TEST_HEIGHTS = [
    0.510,
    0.515,
    0.520,
    0.525,
    0.530,
    0.535,
    0.540,
    0.545,
    0.550,
]

POSITION_ONLY_HEIGHT = 0.550

OUTPUT_FILE = Path("ik_seed7_diagnostics.json")


# ============================================================
# Utilities
# ============================================================

def to_jsonable(value: Any) -> Any:
    """Convert NumPy values and nested structures to JSON-compatible data."""

    if isinstance(value, np.ndarray):
        return value.tolist()

    if isinstance(value, np.generic):
        return value.item()

    if isinstance(value, dict):
        return {
            str(key): to_jsonable(item)
            for key, item in value.items()
        }

    if isinstance(value, (list, tuple)):
        return [to_jsonable(item) for item in value]

    if isinstance(value, (str, int, float, bool)) or value is None:
        return value

    return str(value)


def print_ik_result(label: str, result: dict[str, Any]) -> None:
    """Print the important IK diagnostics."""

    print()
    print("=" * 72)
    print(label)
    print("=" * 72)

    print("IK found:", result.get("ik_found"))

    position_error = result.get("position_error_m")
    orientation_error_rad = result.get("orientation_error_rad")
    orientation_error_deg = result.get("orientation_error_deg")

    if position_error is not None:
        print(f"Position error: {position_error * 1000:.3f} mm")

    if orientation_error_rad is not None:
        print(
            f"Orientation error: {orientation_error_rad:.6f} rad "
            f"({orientation_error_deg:.3f} deg)"
        )

    if result.get("target_position") is not None:
        print("Target position:")
        print(np.asarray(result["target_position"]))

    if result.get("achieved_position") is not None:
        print("Achieved position:")
        print(np.asarray(result["achieved_position"]))

    if result.get("solution_q") is not None:
        print("Solution q:")
        print(np.asarray(result["solution_q"]))

    if result.get("best_candidate_q") is not None:
        print("Best candidate q:")
        print(np.asarray(result["best_candidate_q"]))

    if result.get("achieved_rotation_matrix") is not None:
        print("Achieved rotation:")
        print(np.asarray(result["achieved_rotation_matrix"]))



def summarize_result(label, target_z, result):
    target = result.get("target_position")
    achieved = result.get("achieved_position")

    position_error = result.get(
        "position_error_m",
        result.get("position_error"),
    )

    # Recover the position error if the diagnostic did not return it.
    if position_error is None and target is not None and achieved is not None:
        position_error = float(
            np.linalg.norm(
                np.asarray(target, dtype=float)
                - np.asarray(achieved, dtype=float)
            )
        )

    orientation_error = result.get(
        "orientation_error_rad",
        result.get("orientation_error"),
    )

    return {
        "label": label,
        "target_z": float(target_z),
        "ik_found": bool(result.get("ik_found", False)),
        "position_error_m": position_error,
        "orientation_error_rad": orientation_error,
        "orientation_error_deg": result.get("orientation_error_deg"),
        "achieved_position": achieved,
        "achieved_rotation": result.get(
            "achieved_rotation_matrix",
            result.get("achieved_rotation"),
        ),
        "solution_q": result.get("solution_q"),
        "best_candidate_q": result.get("best_candidate_q"),
    }



def select_red_detection(
    detections: list[dict[str, Any]],
) -> dict[str, Any]:
    """Select the red cube closest to the requested XY position."""

    red_detections = [
        detection
        for detection in detections
        if detection.get("color") == "red"
    ]

    if not red_detections:
        raise RuntimeError("No red cube was detected.")

    def distance_to_target(detection: dict[str, Any]) -> float:
        position = np.asarray(
            detection["position"],
            dtype=float,
        )

        return float(
            np.linalg.norm(position[:2] - TARGET_XY)
        )

    selected = min(
        red_detections,
        key=distance_to_target,
    )

    return selected


# ============================================================
# Main diagnostic
# ============================================================

def main() -> None:
    cfg = MTCTCConfig(
        cubes_per_color=CUBES_PER_COLOR,
    )

    env = MTCTCEnv(
        cfg,
        render=False,
    )

    output: dict[str, Any] = {
        "seed": SEED,
        "cubes_per_color": CUBES_PER_COLOR,
        "target_xy": TARGET_XY.tolist(),
        "height_tests": [],
    }

    try:
        print("=" * 72)
        print("MTCTC SEED 7 — FULL-POSE IK DIAGNOSTICS")
        print("=" * 72)

        # ----------------------------------------------------
        # Reset and initialize agent
        # ----------------------------------------------------

        env.reset(seed=SEED)

        agent = MTCTCAgent(env)

        # _initial_scan requires a dictionary, not a list.
        scan_log = {
            "initial_scan_frames": [],
        }

        detections = agent._initial_scan(scan_log)

        print()
        print("Initial scan completed.")
        print("Number of fused detections:", len(detections))

        for detection in detections:
            print(
                detection.get("color"),
                detection.get("position"),
                "yaw =", detection.get("yaw"),
                "yaw_valid =", detection.get("yaw_valid"),
                "orientation_confidence =",
                detection.get("orientation_confidence"),
            )

        # ----------------------------------------------------
        # Select the red cube
        # ----------------------------------------------------

        selected = select_red_detection(detections)

        source_position = np.asarray(
            selected["position"],
            dtype=float,
        )

        target_orientation = agent._orientation_for_detection(
            selected
        )

        print()
        print("=" * 72)
        print("SELECTED RED CUBE")
        print("=" * 72)

        print("Source position:")
        print(source_position)

        print("Detected yaw:")
        print(selected.get("yaw"))

        print("Yaw valid:")
        print(selected.get("yaw_valid"))

        print("Orientation confidence:")
        print(selected.get("orientation_confidence"))

        print("Target grasp orientation:")
        print(target_orientation)

        output["selected_detection"] = {
            "color": selected.get("color"),
            "position": source_position.tolist(),
            "yaw": selected.get("yaw"),
            "yaw_valid": selected.get("yaw_valid"),
            "orientation_confidence": selected.get(
                "orientation_confidence"
            ),
            "target_orientation": np.asarray(
                target_orientation,
                dtype=float,
            ).tolist(),
        }

        # ----------------------------------------------------
        # Full-pose height sweep
        # ----------------------------------------------------

        print()
        print("=" * 72)
        print("FULL-POSE IK HEIGHT SWEEP")
        print("=" * 72)

        for height in TEST_HEIGHTS:
            target_position = np.array(
                [
                    TARGET_XY[0],
                    TARGET_XY[1],
                    height,
                ],
                dtype=float,
            )

            print()
            print(f"Testing target height: {height:.3f} m")

            result = env.diagnose_ik(
                target_position,
                orientation_wxyz=target_orientation,
            )

            print_ik_result(
                f"FULL POSE — Z = {height:.3f} m",
                result,
            )

            output["height_tests"].append(
                summarize_result(
                    label="full_pose",
                    target_z=height,
                    result=result,
                )
            )

        # ----------------------------------------------------
        # Position-only comparison at Z = 0.55
        # ----------------------------------------------------

        print()
        print("=" * 72)
        print("POSITION-ONLY IK COMPARISON")
        print("=" * 72)

        position_only_target = np.array(
            [
                TARGET_XY[0],
                TARGET_XY[1],
                POSITION_ONLY_HEIGHT,
            ],
            dtype=float,
        )

        position_only_result = env.diagnose_ik(
            position_only_target,
            orientation_wxyz=None,
        )

        print_ik_result(
            "POSITION ONLY — Z = 0.550 m",
            position_only_result,
        )

        output["position_only_test"] = summarize_result(
            label="position_only",
            target_z=POSITION_ONLY_HEIGHT,
            result=position_only_result,
        )

        # ----------------------------------------------------
        # Save JSON
        # ----------------------------------------------------

        json_output = to_jsonable(output)

        OUTPUT_FILE.write_text(
            json.dumps(
                json_output,
                indent=4,
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )

        # ----------------------------------------------------
        # Final summary
        # ----------------------------------------------------

        print()
        print("=" * 72)
        print("HEIGHT SWEEP SUMMARY")
        print("=" * 72)

        print(
            f"{'Z (m)':>8} "
            f"{'IK':>8} "
            f"{'Position (mm)':>16} "
            f"{'Orientation (deg)':>20}"
        )

        print("-" * 60)

        for item in output["height_tests"]:
            position_error = item["position_error_m"]
            orientation_error = item["orientation_error"]

            position_mm = (
                position_error * 1000
                if position_error is not None
                else float("nan")
            )

            orientation_deg = (
                np.rad2deg(orientation_error)
                if orientation_error is not None
                else float("nan")
            )

            print(
                f"{item['target_z']:8.3f} "
                f"{str(item['ik_found']):>8} "
                f"{position_mm:16.3f} "
                f"{orientation_deg:20.3f}"
            )

        print()
        print("Position-only IK found:")
        print(position_only_result.get("ik_found"))

        print()
        print("Diagnostics saved to:")
        print(OUTPUT_FILE.resolve())

    finally:
        env.close()


if __name__ == "__main__":
    main()
