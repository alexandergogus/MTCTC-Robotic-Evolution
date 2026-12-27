from __future__ import annotations

import json
import numpy as np
import mujoco

from mtctc.env import MTCTCEnv


# Match the hand orientation used by MTCTCAgent.
HAND_ORIENTATION = [
    0.0,
    0.7071067811865476,
    0.7071067811865476,
    0.0,
]

# Grasp geometry.
APPROACH_HEIGHT = 0.12
GRASP_Z_OFFSET = -0.0171
LIFT_HEIGHT = 0.14

# Simulation durations.
MOVE_STEPS = 360
GRIPPER_STEPS = 180
WAIT_STEPS = 100

# Select a cube by its index in the scene.
CUBE_INDEX = 0

SEED = 7


def print_cube_contacts(env, cube_index):
    """Print accumulated finger contacts for the selected cube."""

    item = env.cube_contact_diagnostics()[cube_index]

    print("\nCONTACT DIAGNOSTICS")
    print(json.dumps(item, indent=2))


def print_raw_contacts(env, cube_geom):
    """Print current contacts involving the selected cube."""

    print("\nRAW CONTACTS FOR SELECTED CUBE")

    found = False

    for i in range(env.data.ncon):
        contact = env.data.contact[i]

        geom1 = int(contact.geom1)
        geom2 = int(contact.geom2)

        if cube_geom not in (geom1, geom2):
            continue

        other_geom = geom2 if geom1 == cube_geom else geom1
        other_body = int(env.model.geom_bodyid[other_geom])

        print({
            "cube_geom": cube_geom,
            "other_geom": other_geom,
            "other_geom_name": mujoco.mj_id2name(
                env.model,
                mujoco.mjtObj.mjOBJ_GEOM,
                other_geom,
            ),
            "other_body": other_body,
            "other_body_name": mujoco.mj_id2name(
                env.model,
                mujoco.mjtObj.mjOBJ_BODY,
                other_body,
            ),
        })

        found = True

    if not found:
        print("No current contacts involving this cube.")


def cube_position(env, meta):
    """Read the selected cube's current world position."""

    body_id = int(meta["body"])
    return env.data.xpos[body_id].copy()


def run_grasp_test():
    env = MTCTCEnv(render=False)

    try:
        env.reset(SEED)

        metas = env._cube_meta()

        if not 0 <= CUBE_INDEX < len(metas):
            raise IndexError(
                f"Invalid cube index {CUBE_INDEX}; "
                f"scene contains {len(metas)} cubes."
            )

        meta = metas[CUBE_INDEX]
        cube_geom = int(meta["geom"])

        print("=" * 60)
        print("MTCTC SINGLE-CUBE GRASP DIAGNOSTIC")
        print("=" * 60)

        print("Selected cube:", meta["name"])
        print("Color:", meta["color"])
        print("Cube geometry ID:", cube_geom)
        print("Cube body ID:", meta["body"])

        # Ground-truth position is used only by this diagnostic.
        initial_position = cube_position(env, meta)

        print("Initial position:", initial_position.tolist())

        # Allow the scene to settle.
        print("\n[1] Settling simulation...")
        env.wait(WAIT_STEPS)

        initial_position = cube_position(env, meta)

        print(
            "Position after settling:",
            initial_position.tolist(),
        )

        # Record initial contact counters.
        initial_contacts = env.cube_contact_diagnostics()[CUBE_INDEX]

        # The target TCP position is slightly below the cube center,
        # matching the grasp offset used by the current agent.
        grasp_position = initial_position.copy()
        grasp_position[2] += GRASP_Z_OFFSET

        approach_position = grasp_position.copy()
        approach_position[2] += APPROACH_HEIGHT

        lift_position = grasp_position.copy()
        lift_position[2] += LIFT_HEIGHT

        print("\nPlanned waypoints:")
        print("Approach:", approach_position.tolist())
        print("Grasp:", grasp_position.tolist())
        print("Lift:", lift_position.tolist())

        # ---------------------------------------------------------
        # 2. Open gripper
        # ---------------------------------------------------------
        print("\n[2] Opening gripper...")

        env.set_gripper(
            opened=True,
            steps=GRIPPER_STEPS,
        )

        # ---------------------------------------------------------
        # 3. Move above cube
        # ---------------------------------------------------------
        print("\n[3] Moving above cube...")

        approach_ok = env.move_ee(
            approach_position,
            steps=MOVE_STEPS,
            orientation_wxyz=HAND_ORIENTATION,
        )

        print("Approach successful:", approach_ok)

        if not approach_ok:
            print("Stopping: robot could not reach approach waypoint.")
            return

        # ---------------------------------------------------------
        # 4. Lower to grasp position
        # ---------------------------------------------------------
        print("\n[4] Lowering to grasp position...")

        grasp_ok = env.move_ee(
            grasp_position,
            steps=MOVE_STEPS,
            orientation_wxyz=HAND_ORIENTATION,
        )

        print("Grasp waypoint reached:", grasp_ok)

        if not grasp_ok:
            print("Stopping: robot could not reach grasp waypoint.")
            return

        # ---------------------------------------------------------
        # 5. Close gripper
        # ---------------------------------------------------------
        print("\n[5] Closing gripper...")

        env.set_gripper(
            opened=False,
            steps=GRIPPER_STEPS,
        )

        env.wait(WAIT_STEPS)

        after_close_position = cube_position(env, meta)

        print(
            "Cube position after closing:",
            after_close_position.tolist(),
        )

        print_cube_contacts(env, CUBE_INDEX)
        print_raw_contacts(env, cube_geom)

        # ---------------------------------------------------------
        # 6. Lift cube
        # ---------------------------------------------------------
        print("\n[6] Lifting cube...")

        lift_ok = env.move_ee(
            lift_position,
            steps=MOVE_STEPS,
            orientation_wxyz=HAND_ORIENTATION,
        )

        print("Lift movement successful:", lift_ok)

        env.wait(WAIT_STEPS)

        after_lift_position = cube_position(env, meta)

        print(
            "Cube position after lift:",
            after_lift_position.tolist(),
        )

        print(
            "Cube vertical displacement:",
            float(after_lift_position[2] - initial_position[2]),
        )

        print_cube_contacts(env, CUBE_INDEX)
        print_raw_contacts(env, cube_geom)

        # ---------------------------------------------------------
        # 7. Determine diagnostic outcome
        # ---------------------------------------------------------
        displacement = float(
            after_lift_position[2] - initial_position[2]
        )

        final_contacts = env.cube_contact_diagnostics()[CUBE_INDEX]

        both_contact_frames = (
            final_contacts["both_contact_frames"]
            - initial_contacts["both_contact_frames"]
        )

        any_contact_frames = (
            final_contacts["any_contact_frames"]
            - initial_contacts["any_contact_frames"]
        )

        print("\n" + "=" * 60)
        print("GRASP TEST SUMMARY")
        print("=" * 60)

        print("Approach successful:", approach_ok)
        print("Grasp waypoint reached:", grasp_ok)
        print("Lift movement successful:", lift_ok)
        print("Bilateral contact frames:", both_contact_frames)
        print("Any finger contact frames:", any_contact_frames)
        print("Cube vertical displacement:", displacement)

        if both_contact_frames > 0 and displacement > 0.05:
            print("\nRESULT: GRASP AND LIFT APPEAR SUCCESSFUL.")

        elif any_contact_frames > 0:
            print("\nRESULT: FINGER CONTACT DETECTED, BUT LIFT IS UNCONFIRMED.")

        else:
            print("\nRESULT: NO FINGER CONTACT WAS RECORDED.")

        print("=" * 60)

    finally:
        env.close()


if __name__ == "__main__":
    run_grasp_test()