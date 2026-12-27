
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from mtctc.config import MTCTCConfig
from mtctc.env import MTCTCEnv


TRACE_PATH = Path("debug_seed7_output/debug_pick_place_trace.json")
LOG_PATH = Path("debug_seed7_output/agent_log.json")

TARGET_OBJECT = "cube_red_00"
TARGET_STAGE = "after_close"


def quat_multiply_wxyz(q1, q2):
    """Quaternion multiplication: q1 * q2, using [w, x, y, z]."""
    w1, x1, y1, z1 = map(float, q1)
    w2, x2, y2, z2 = map(float, q2)

    return np.array([
        w1*w2 - x1*x2 - y1*y2 - z1*z2,
        w1*x2 + x1*w2 + y1*z2 - z1*y2,
        w1*y2 - x1*z2 + y1*w2 + z1*x2,
        w1*z2 + x1*y2 - y1*x2 + z1*w2,
    ], dtype=float)


def load_diagnostic_inputs():
    if not TRACE_PATH.exists():
        raise FileNotFoundError(TRACE_PATH)

    if not LOG_PATH.exists():
        raise FileNotFoundError(LOG_PATH)

    trace = json.loads(TRACE_PATH.read_text(encoding="utf-8"))
    agent_log = json.loads(LOG_PATH.read_text(encoding="utf-8"))

    checkpoint = next(
        (
            record for record in trace
            if record.get("object_id") == TARGET_OBJECT
            and record.get("stage") == TARGET_STAGE
        ),
        None,
    )

    if checkpoint is None:
        raise RuntimeError(
            f"Checkpoint {TARGET_STAGE} for {TARGET_OBJECT} not found."
        )

    joint_positions = np.asarray(
        checkpoint["arm_joint_positions"],
        dtype=float,
    )

    if joint_positions.shape != (7,):
        raise ValueError(
            f"Expected 7 arm joints, got {joint_positions.shape}"
        )

    failure = next(
        (
            item for item in agent_log.get("failures", [])
            if item.get("stage") == "lift"
            and item.get("color") == "red"
            and item.get("level") == 1
        ),
        None,
    )

    if failure is None:
        raise RuntimeError("Could not find the failed lift in agent_log.json")

    orientation_estimate = next(
        (
            item for item in agent_log.get("orientation_estimates", [])
            if item.get("color") == "red"
            and item.get("level") == 1
        ),
        None,
    )

    if orientation_estimate is None:
        raise RuntimeError("Could not find the second cube's yaw estimate.")

    target = np.asarray(failure["position"], dtype=float)
    source_yaw = float(orientation_estimate["source_yaw"])

    # Same nominal hand orientation used by MTCTCAgent.
    nominal_orientation = np.array([
        0.0,
        0.7071067811865476,
        0.7071067811865476,
        0.0,
    ])

    world_yaw_rotation = np.array([
        np.cos(source_yaw / 2.0),
        0.0,
        0.0,
        np.sin(source_yaw / 2.0),
    ])

    orientation = quat_multiply_wxyz(
        world_yaw_rotation,
        nominal_orientation,
    )

    return checkpoint, joint_positions, target, orientation, source_yaw


def print_result(label, result):
    print("\n" + "=" * 70)
    print(label)
    print("=" * 70)

    for key in (
        "ik_found",
        "position_only",
        "target_position",
        "achieved_position",
        "position_error",
        "orientation_error_rad",
        "orientation_error_deg",
        "solution_q",
        "best_candidate_q",
    ):
        if key in result:
            print(f"{key}: {result[key]}")

def run_yaw_sweep(env, initial_qpos, target, source_yaw):
    nominal_orientation = np.array(
        [0.0, 0.7071067811865476, 0.7071067811865476, 0.0],
        dtype=float,
    )

    offsets_deg = [
        0,
        -15, 15,
        -30, 30,
        -45, 45,
        -60, 60,
        -90, 90,
    ]

    print("\n" + "=" * 70)
    print("TEST 3: FULL-POSE IK YAW SWEEP")
    print("=" * 70)

    results = []

    for offset_deg in offsets_deg:
        yaw = source_yaw + np.deg2rad(offset_deg)

        world_yaw_rotation = np.array([
            np.cos(yaw / 2.0),
            0.0,
            0.0,
            np.sin(yaw / 2.0),
        ])

        orientation = quat_multiply_wxyz(
            world_yaw_rotation,
            nominal_orientation,
        )

        result = env.diagnose_ik(
            target,
            orientation_wxyz=orientation,
            initial_qpos=initial_qpos,
        )

        position_error = result.get("position_error")
        orientation_error = result.get("orientation_error_deg")

        results.append({
            "offset_deg": offset_deg,
            "ik_found": result["ik_found"],
            "position_error": position_error,
            "orientation_error_deg": orientation_error,
            "solution_q": result.get("solution_q"),
        })

        print(
            f"Yaw offset: {offset_deg:+4d} deg | "
            f"IK: {str(result['ik_found']):5s} | "
            f"Position error: {position_error:.5f} m | "
            f"Orientation error: "
            f"{orientation_error:.3f} deg"
            if orientation_error is not None
            else (
                f"Yaw offset: {offset_deg:+4d} deg | "
                f"IK: {str(result['ik_found']):5s} | "
                f"Position error: {position_error:.5f} m"
            )
        )

    successful = [r for r in results if r["ik_found"]]

    print("\nSuccessful orientations:", len(successful))
    for result in successful:
        print(
            f"  offset={result['offset_deg']:+d} deg, "
            f"position_error={result['position_error']:.5f} m, "
            f"orientation_error={result['orientation_error_deg']:.3f} deg"
        )

    return results


def main():
    (
        checkpoint,
        initial_qpos,
        target,
        orientation,
        source_yaw,
    ) = load_diagnostic_inputs()

    print("=" * 70)
    print("SEED 7: POST-GRASP IK DIAGNOSTIC")
    print("=" * 70)

    print("\nCheckpoint:", checkpoint["stage"])
    print("Object:", checkpoint["object_id"])
    print("Simulation time:", checkpoint["sim_time"])

    print("\nInitial arm joint positions:")
    print(initial_qpos)

    print("\nLift target:")
    print(target)

    print("\nSource yaw:", source_yaw)

    print("\nTarget hand orientation [w, x, y, z]:")
    print(orientation)

    cfg = MTCTCConfig(cubes_per_color=2)
    env = MTCTCEnv(cfg, render=False)

    try:
        env.reset(seed=7)

        # Test 1: Full position + orientation IK.
        full_pose_result = env.diagnose_ik(
            target,
            orientation_wxyz=orientation,
            initial_qpos=initial_qpos,
        )

        print_result(
            "TEST 1: FULL-POSE IK FROM ACTUAL POST-GRASP CONFIGURATION",
            full_pose_result,
        )

        # Test 2: Position-only IK from the same configuration.
        position_result = env.diagnose_ik(
            target,
            orientation_wxyz=None,
            initial_qpos=initial_qpos,
        )

        print_result(
            "TEST 2: POSITION-ONLY IK FROM THE SAME CONFIGURATION",
            position_result,
        )

        run_yaw_sweep(
            env=env,
            initial_qpos=initial_qpos,
            target=target,
            source_yaw=source_yaw,
        )

        print("\n" + "=" * 70)
        print("DIAGNOSTIC SUMMARY")
        print("=" * 70)

        print(
            "Full-pose IK found:",
            full_pose_result.get("ik_found"),
        )

        print(
            "Position-only IK found:",
            position_result.get("ik_found"),
        )

        print(
            "Full-pose position error:",
            full_pose_result.get("position_error"),
        )

        print(
            "Full-pose orientation error (degrees):",
            full_pose_result.get("orientation_error_deg"),
        )

    finally:
        env.close()


if __name__ == "__main__":
    main()
