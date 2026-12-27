from __future__ import annotations

import json
import numpy as np

from mtctc.env import MTCTCEnv


HAND_ORIENTATION = [
    0.0,
    0.7071067811865476,
    0.7071067811865476,
    0.0,
]

CUBE_INDEX = 0
SEED = 7

MOVE_STEPS = 360
GRIPPER_STEPS = 180
WAIT_STEPS = 150

APPROACH_HEIGHT = 0.12
GRASP_Z_OFFSET = -0.0171
LIFT_HEIGHT = 0.14

COLOR_Y_OFFSETS = {
    "red": -0.075,
    "green": 0.0,
    "blue": 0.075,
}


def get_cube_position(env, meta):
    return env.data.xpos[int(meta["body"])].copy()


def get_target_table(env, color):
    """Calculate the table with the largest initial count of this color."""

    counts = [0] * len(env.cfg.table_centers)

    for meta, state in zip(env._cube_meta(), env.cube_states):
        if meta["color"] == color:
            counts[int(state["table"])] += 1

    target_table = int(np.argmax(counts))

    return target_table, counts


def get_target_xy(env, color, table_index):
    center = np.asarray(
        env.cfg.table_centers[table_index],
        dtype=float,
    )

    return center + np.array([
        0.0,
        COLOR_Y_OFFSETS[color],
    ])


def print_contacts(env, cube_index, stage):
    item = env.cube_contact_diagnostics()[cube_index]

    print(f"\nCONTACTS: {stage}")
    print(json.dumps(item, indent=2))


def run_transport_test():
    env = MTCTCEnv(render=False)

    try:
        env.reset(SEED)

        metas = env._cube_meta()

        if not 0 <= CUBE_INDEX < len(metas):
            raise IndexError("Invalid CUBE_INDEX")

        meta = metas[CUBE_INDEX]
        color = meta["color"]

        cube_position = get_cube_position(env, meta)

        target_table, initial_counts = get_target_table(
            env,
            color,
        )

        target_xy = get_target_xy(
            env,
            color,
            target_table,
        )

        print("=" * 65)
        print("MTCTC TRANSPORT AND PLACEMENT DIAGNOSTIC")
        print("=" * 65)

        print("Cube:", meta["name"])
        print("Color:", color)
        print("Initial position:", cube_position.tolist())
        print("Initial counts for this color:", initial_counts)
        print("Selected target table:", target_table)
        print("Target XY:", target_xy.tolist())

        env.wait(WAIT_STEPS)

        cube_position = get_cube_position(env, meta)

        # Grasp TCP position.
        grasp_position = cube_position.copy()
        grasp_position[2] += GRASP_Z_OFFSET

        # Approach waypoint.
        approach_position = grasp_position.copy()
        approach_position[2] += APPROACH_HEIGHT

        # Lift waypoint.
        lift_position = grasp_position.copy()
        lift_position[2] += LIFT_HEIGHT

        # Base of the tower: cube center on the table.
        placement_cube_position = np.array([
            target_xy[0],
            target_xy[1],
            env.cfg.table_top + env.cfg.cube_half,
        ])

        # TCP is slightly below the cube center when grasping.
        placement_tcp_position = placement_cube_position.copy()
        placement_tcp_position[2] += GRASP_Z_OFFSET

        placement_approach = placement_tcp_position.copy()
        placement_approach[2] += APPROACH_HEIGHT

        print("\nPlanned positions:")
        print("Approach:", approach_position.tolist())
        print("Grasp:", grasp_position.tolist())
        print("Lift:", lift_position.tolist())
        print("Transport XY:", target_xy.tolist())
        print("Placement:", placement_tcp_position.tolist())

        # -----------------------------------------------------
        # 1. Open gripper
        # -----------------------------------------------------
        print("\n[1] Opening gripper")

        env.set_gripper(
            opened=True,
            steps=GRIPPER_STEPS,
        )

        # -----------------------------------------------------
        # 2. Approach cube
        # -----------------------------------------------------
        print("\n[2] Approaching cube")

        approach_ok = env.move_ee(
            approach_position,
            steps=MOVE_STEPS,
            orientation_wxyz=HAND_ORIENTATION,
        )

        print("Approach:", approach_ok)

        if not approach_ok:
            return

        # -----------------------------------------------------
        # 3. Grasp cube
        # -----------------------------------------------------
        print("\n[3] Moving to grasp position")

        grasp_ok = env.move_ee(
            grasp_position,
            steps=MOVE_STEPS,
            orientation_wxyz=HAND_ORIENTATION,
        )

        print("Grasp waypoint:", grasp_ok)

        if not grasp_ok:
            return

        print("\n[4] Closing gripper")

        env.set_gripper(
            opened=False,
            steps=GRIPPER_STEPS,
        )

        env.wait(WAIT_STEPS)

        print_contacts(env, CUBE_INDEX, "AFTER GRASP")

        # -----------------------------------------------------
        # 4. Lift cube
        # -----------------------------------------------------
        print("\n[5] Lifting cube")

        lift_ok = env.move_ee(
            lift_position,
            steps=MOVE_STEPS,
            orientation_wxyz=HAND_ORIENTATION,
        )

        print("Lift:", lift_ok)

        if not lift_ok:
            return

        env.wait(50)

        after_lift = get_cube_position(env, meta)

        print("Cube after lift:", after_lift.tolist())

        print_contacts(env, CUBE_INDEX, "AFTER LIFT")

        # -----------------------------------------------------
        # 5. Horizontal transport
        # -----------------------------------------------------
        print("\n[6] Transporting cube")

        transport_position = lift_position.copy()
        transport_position[:2] = target_xy

        transport_ok = env.move_ee(
            transport_position,
            steps=MOVE_STEPS,
            orientation_wxyz=HAND_ORIENTATION,
        )

        print("Transport:", transport_ok)

        if not transport_ok:
            print("Stopping: transport waypoint failed.")
            return

        env.wait(50)

        after_transport = get_cube_position(env, meta)

        print(
            "Cube after transport:",
            after_transport.tolist(),
        )

        print(
            "Horizontal transport error:",
            float(np.linalg.norm(after_transport[:2] - target_xy)),
        )

        print_contacts(env, CUBE_INDEX, "AFTER TRANSPORT")

        # -----------------------------------------------------
        # 6. Lower cube to table
        # -----------------------------------------------------
        print("\n[7] Lowering to placement position")

        placement_approach_ok = env.move_ee(
            placement_approach,
            steps=MOVE_STEPS,
            orientation_wxyz=HAND_ORIENTATION,
        )

        print("Placement approach:", placement_approach_ok)

        if not placement_approach_ok:
            return

        placement_ok = env.move_ee(
            placement_tcp_position,
            steps=MOVE_STEPS,
            orientation_wxyz=HAND_ORIENTATION,
        )

        print("Placement movement:", placement_ok)

        if not placement_ok:
            return

        # -----------------------------------------------------
        # 7. Release cube
        # -----------------------------------------------------
        print("\n[8] Releasing cube")

        env.set_gripper(
            opened=True,
            steps=GRIPPER_STEPS,
        )

        env.wait(300)

        after_release = get_cube_position(env, meta)

        print(
            "Cube after release:",
            after_release.tolist(),
        )

        print_contacts(env, CUBE_INDEX, "AFTER RELEASE")

        # Allow the cube to settle and check stability.
        print("\n[9] Stability check")

        env.wait(300)

        final_position = get_cube_position(env, meta)

        print(
            "Final cube position:",
            final_position.tolist(),
        )

        horizontal_error = float(
            np.linalg.norm(final_position[:2] - target_xy)
        )

        expected_z = env.cfg.table_top + env.cfg.cube_half

        vertical_error = float(
            abs(final_position[2] - expected_z)
        )

        settling_displacement = float(
            np.linalg.norm(final_position - after_release)
        )

        print("\n" + "=" * 65)
        print("TRANSPORT TEST SUMMARY")
        print("=" * 65)

        print("Approach:", approach_ok)
        print("Grasp:", grasp_ok)
        print("Lift:", lift_ok)
        print("Transport:", transport_ok)
        print("Placement approach:", placement_approach_ok)
        print("Placement:", placement_ok)

        print("Target table:", target_table)
        print("Target XY:", target_xy.tolist())
        print("Final position:", final_position.tolist())

        print("Horizontal error:", horizontal_error)
        print("Vertical error:", vertical_error)
        print("Settling displacement:", settling_displacement)

        print("\nINTERPRETATION")

        if horizontal_error < 0.04 and vertical_error < 0.025:
            print("SUCCESS: cube was placed near the intended table location.")
        elif horizontal_error >= 0.04:
            print("FAILURE: cube did not finish near the intended XY location.")
        else:
            print("PARTIAL: XY placement looks reasonable, but height is incorrect.")

        if settling_displacement < 0.005:
            print("STABILITY: cube remained nearly stationary after release.")
        else:
            print("STABILITY: cube moved noticeably after release.")

        print("=" * 65)

    finally:
        env.close()


if __name__ == "__main__":
    run_transport_test()
