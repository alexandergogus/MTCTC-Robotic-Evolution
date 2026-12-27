
from __future__ import annotations

import argparse
import numpy as np

from mtctc.env import MTCTCEnv
from mtctc.planning import COLOR_TOWER_Y_OFFSETS


# ------------------------------------------------------------
# Robot and task parameters
# ------------------------------------------------------------

HAND_ORIENTATION = [
    0.0,
    0.7071067811865476,
    0.7071067811865476,
    0.0,
]

GRASP_Z_OFFSET = -0.0171
APPROACH_HEIGHT = 0.12
LIFT_HEIGHT = 0.14

GRASP_WAIT_STEPS = 100
RELEASE_WAIT_STEPS = 250
STABILITY_WAIT_STEPS = 250

MOVE_STEPS = 360
GRIPPER_STEPS = 180

# A placement is considered successful if the cube ends up
# sufficiently close to its expected center.
MAX_HORIZONTAL_ERROR = 0.025
MAX_VERTICAL_ERROR = 0.015

# Minimum upward displacement after grasping.
MIN_LIFT_DISPLACEMENT = 0.05


# ------------------------------------------------------------
# Helpers
# ------------------------------------------------------------

def get_cube_position(env: MTCTCEnv, meta: dict) -> np.ndarray:
    """Read the current world position of a cube for diagnostics."""
    body_id = int(meta["body"])
    return np.array(env.data.xpos[body_id], dtype=float).copy()


def get_initial_table_counts(env: MTCTCEnv, color: str) -> np.ndarray:
    """Count the initial cubes of a color on each table."""
    counts = np.zeros(len(env.cfg.table_centers), dtype=int)

    for state in env.cube_states:
        if state["color"] == color:
            counts[int(state["table"])] += 1

    return counts


def get_target_xy(env: MTCTCEnv, color: str, table: int) -> np.ndarray:
    """Return the benchmark tower location for this color and table."""
    center = np.array(env.cfg.table_centers[table], dtype=float)
    return center + np.array(
        [0.0, COLOR_TOWER_Y_OFFSETS[color]],
        dtype=float,
    )


def move_ee(env: MTCTCEnv, position: np.ndarray, description: str) -> bool:
    """Move the end effector and print the result."""
    position = np.asarray(position, dtype=float)

    print(f"\n  {description}")
    print(f"  Target TCP: {np.round(position, 4).tolist()}")

    result = env.move_ee(
        position,
        steps=MOVE_STEPS,
        orientation_wxyz=HAND_ORIENTATION,
    )

    print(f"  Result: {result}")
    return result is not False


def print_cube_contact_diagnostics(env: MTCTCEnv, cube_name: str) -> None:
    """Print contact information for one cube, if available."""
    try:
        diagnostics = env.cube_contact_diagnostics()

        for item in diagnostics:
            if item.get("object_id") == cube_name:
                print(f"  Contact diagnostics: {item}")
                return

        print("  Contact diagnostics: cube not found in diagnostic output.")

    except Exception as exc:
        print(f"  Could not read contact diagnostics: {exc}")


def check_obstacles(
    env: MTCTCEnv,
    metas: list[dict],
    selected_indices: set[int],
    target_xy: np.ndarray,
) -> None:
    """Report other cubes close to the intended tower location."""
    obstacles = []

    for index, meta in enumerate(metas):
        if index in selected_indices:
            continue

        position = get_cube_position(env, meta)
        distance = float(np.linalg.norm(position[:2] - target_xy))

        if distance < 0.075:
            obstacles.append(
                {
                    "name": meta["name"],
                    "color": meta["color"],
                    "distance": round(distance, 4),
                    "position": np.round(position, 4).tolist(),
                }
            )

    if obstacles:
        print("\nWARNING: Other cubes are close to the tower location.")
        for obstacle in obstacles:
            print(f"  {obstacle}")
        print(
            "The test will continue, but nearby cubes may interfere "
            "with placement."
        )
    else:
        print("\nNo nearby unselected cubes detected at the tower location.")


# ------------------------------------------------------------
# One complete pick-and-stack operation
# ------------------------------------------------------------

def pick_and_stack(
    env: MTCTCEnv,
    meta: dict,
    target_xy: np.ndarray,
    target_cube_center_z: float,
    level: int,
) -> bool:
    cube_name = meta["name"]

    print("\n" + "=" * 65)
    print(f"STACKING LEVEL {level + 1}: {cube_name}")
    print("=" * 65)

    initial_position = get_cube_position(env, meta)

    print(f"Initial cube position: {np.round(initial_position, 5).tolist()}")

    # TCP target is slightly below the cube center.
    grasp_position = initial_position.copy()
    grasp_position[2] += GRASP_Z_OFFSET

    approach_position = grasp_position.copy()
    approach_position[2] += APPROACH_HEIGHT

    lift_position = grasp_position.copy()
    lift_position[2] += LIFT_HEIGHT

    # Desired cube center at the destination.
    desired_cube_center = np.array(
        [target_xy[0], target_xy[1], target_cube_center_z],
        dtype=float,
    )

    # TCP is below the cube center by GRASP_Z_OFFSET.
    placement_position = desired_cube_center.copy()
    placement_position[2] += GRASP_Z_OFFSET

    placement_approach = placement_position.copy()
    placement_approach[2] += APPROACH_HEIGHT

    # 1. Open gripper before approaching the source cube.
    print("\n[1] Open gripper")
    env.set_gripper(True, steps=GRIPPER_STEPS)
    env.wait(30)

    # 2. Approach the cube.
    if not move_ee(env, approach_position, "[2] Approach source cube"):
        print("FAILED: Could not reach the source approach position.")
        return False

    # 3. Move down to grasp.
    if not move_ee(env, grasp_position, "[3] Move down to grasp"):
        print("FAILED: Could not reach the grasp position.")
        return False

    # 4. Close gripper.
    print("\n[4] Close gripper")
    env.set_gripper(False, steps=GRIPPER_STEPS)
    env.wait(GRASP_WAIT_STEPS)

    print_cube_contact_diagnostics(env, cube_name)

    position_after_grasp = get_cube_position(env, meta)
    print(
        "Cube position after closing gripper:",
        np.round(position_after_grasp, 5).tolist(),
    )

    # 5. Lift.
    if not move_ee(env, lift_position, "[5] Lift cube"):
        print("FAILED: Lift movement returned False.")
        return False

    position_after_lift = get_cube_position(env, meta)
    lift_displacement = float(
        position_after_lift[2] - initial_position[2]
    )

    print(
        "Cube position after lift:",
        np.round(position_after_lift, 5).tolist(),
    )
    print(f"Measured vertical lift: {lift_displacement:.4f} m")

    if lift_displacement < MIN_LIFT_DISPLACEMENT:
        print("FAILED: The cube did not follow the gripper sufficiently.")
        print("This suggests that the grasp was unsuccessful.")
        return False

    # 6. Transport horizontally while holding the cube.
    transport_position = lift_position.copy()
    transport_position[0] = target_xy[0]
    transport_position[1] = target_xy[1]

    if not move_ee(
        env,
        transport_position,
        "[6] Transport cube above tower",
    ):
        print("FAILED: Horizontal transport movement returned False.")
        return False

    position_after_transport = get_cube_position(env, meta)
    transport_error = float(
        np.linalg.norm(position_after_transport[:2] - target_xy)
    )

    print(
        "Cube position after transport:",
        np.round(position_after_transport, 5).tolist(),
    )
    print(f"Horizontal transport error: {transport_error:.4f} m")

    # 7. Move above the destination.
    if not move_ee(
        env,
        placement_approach,
        "[7] Approach tower placement position",
    ):
        print("FAILED: Could not reach placement approach position.")
        return False

    # 8. Lower the cube onto the table or existing tower.
    if not move_ee(
        env,
        placement_position,
        "[8] Lower cube onto tower",
    ):
        print("FAILED: Could not reach placement position.")
        return False

    # 9. Release.
    print("\n[9] Release cube")
    env.set_gripper(True, steps=GRIPPER_STEPS)

    # Retreat vertically before allowing the stack to settle.
    retreat_position = placement_position.copy()
    retreat_position[2] += APPROACH_HEIGHT

    if not move_ee(
        env,
        retreat_position,
        "[10] Retreat vertically from tower",
    ):
        print("WARNING: Retreat movement returned False.")

    env.wait(RELEASE_WAIT_STEPS)

    # 10. Measure the final cube position.
    final_position = get_cube_position(env, meta)

    horizontal_error = float(
        np.linalg.norm(final_position[:2] - desired_cube_center[:2])
    )
    vertical_error = abs(
        float(final_position[2] - desired_cube_center[2])
    )

    print("\nPlacement measurements:")
    print(f"  Expected center: {np.round(desired_cube_center, 5).tolist()}")
    print(f"  Actual center:   {np.round(final_position, 5).tolist()}")
    print(f"  Horizontal error: {horizontal_error:.5f} m")
    print(f"  Vertical error:   {vertical_error:.5f} m")

    # 11. Check whether the cube remains stable.
    env.wait(STABILITY_WAIT_STEPS)
    stable_position = get_cube_position(env, meta)

    stability_displacement = float(
        np.linalg.norm(stable_position - final_position)
    )

    print(
        "Position after stability wait:",
        np.round(stable_position, 5).tolist(),
    )
    print(f"Stability displacement: {stability_displacement:.6f} m")

    placement_ok = (
        horizontal_error <= MAX_HORIZONTAL_ERROR
        and vertical_error <= MAX_VERTICAL_ERROR
        and stability_displacement <= 0.005
    )

    if placement_ok:
        print(f"\nSUCCESS: {cube_name} placed at level {level + 1}.")
    else:
        print(f"\nFAILED: {cube_name} placement did not meet tolerances.")

    return placement_ok


# ------------------------------------------------------------
# Main diagnostic
# ------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Diagnose two-cube or three-cube tower stacking."
    )

    parser.add_argument(
        "--cubes",
        type=int,
        choices=[2, 3],
        default=2,
        help="Number of cubes to stack: 2 or 3.",
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=7,
        help="Environment random seed.",
    )

    parser.add_argument(
        "--color",
        type=str,
        choices=["red", "green", "blue"],
        default="red",
        help="Color of the cubes used in the test.",
    )

    args = parser.parse_args()

    env = MTCTCEnv()

    try:
        env.reset(seed=args.seed)

        metas = env._cube_meta()
        color = args.color

        # Find all cubes of the requested color.
        color_indices = [
            index
            for index, meta in enumerate(metas)
            if meta["color"] == color
        ]

        if len(color_indices) < args.cubes:
            raise RuntimeError(
                f"Only {len(color_indices)} {color} cubes are available."
            )

        # Determine the correct destination table from the initial layout.
        counts = get_initial_table_counts(env, color)
        target_table = int(np.argmax(counts))
        target_xy = get_target_xy(env, color, target_table)

        print("\n" + "#" * 65)
        print("MTCTC STACKING DIAGNOSTIC")
        print("#" * 65)

        print(f"Seed: {args.seed}")
        print(f"Color: {color}")
        print(f"Number of cubes: {args.cubes}")
        print(f"Initial {color} counts by table: {counts.tolist()}")
        print(f"Target table: {target_table}")
        print(f"Tower XY: {np.round(target_xy, 5).tolist()}")

        # Prefer cubes far from the tower location. This reduces the
        # chance that the first source cube is already near the destination.
        color_indices.sort(
            key=lambda index: np.linalg.norm(
                get_cube_position(env, metas[index])[:2] - target_xy
            ),
            reverse=True,
        )

        selected_indices = set(color_indices[:args.cubes])
        selected_metas = [metas[index] for index in color_indices[:args.cubes]]

        print("\nSelected source cubes:")
        for meta in selected_metas:
            print(
                f"  {meta['name']}: "
                f"{np.round(get_cube_position(env, meta), 4).tolist()}"
            )

        check_obstacles(
            env,
            metas,
            selected_indices,
            target_xy,
        )

        # Stack bottom-up. Cube centers should be:
        # level 0: table_top + 1 * cube_half
        # level 1: table_top + 3 * cube_half
        # level 2: table_top + 5 * cube_half
        results = []

        for level, meta in enumerate(selected_metas):
            target_cube_center_z = (
                env.cfg.table_top
                + (2 * level + 1) * env.cfg.cube_half
            )

            success = pick_and_stack(
                env=env,
                meta=meta,
                target_xy=target_xy,
                target_cube_center_z=target_cube_center_z,
                level=level,
            )

            results.append(success)

            if not success:
                print(
                    "\nStopping test because a stacking operation failed. "
                    "This prevents later operations from obscuring the cause."
                )
                break

        # Final stack inspection.
        print("\n" + "#" * 65)
        print("FINAL STACK INSPECTION")
        print("#" * 65)

        for level, meta in enumerate(selected_metas):
            position = get_cube_position(env, meta)
            expected_z = (
                env.cfg.table_top
                + (2 * level + 1) * env.cfg.cube_half
            )

            print(
                f"{meta['name']}: "
                f"position={np.round(position, 5).tolist()}, "
                f"expected_z={expected_z:.5f}"
            )

        print("\n" + "#" * 65)
        print("DIAGNOSTIC SUMMARY")
        print("#" * 65)

        print(f"Requested cubes: {args.cubes}")
        print(f"Successful placements: {sum(results)}")
        print(f"Failed placements: {len(results) - sum(results)}")

        if len(results) == args.cubes and all(results):
            print("\nALL STACKING OPERATIONS SUCCESSFUL.")
        else:
            print("\nSTACKING TEST FAILED OR DID NOT COMPLETE.")

    finally:
        env.close()


if __name__ == "__main__":
    main()
