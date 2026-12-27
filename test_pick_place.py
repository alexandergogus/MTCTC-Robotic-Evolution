from __future__ import annotations

import numpy as np
import mujoco

from mtctc.config import MTCTCConfig
from mtctc.env import MTCTCEnv


SEED = 7

MOVE_STEPS = 360
GRIPPER_STEPS = 180
WAIT_STEPS = 60

APPROACH_HEIGHT = 0.12
GRASP_HEIGHT = 0.010
LIFT_HEIGHT = 0.16

MIN_LIFT_DISTANCE = 0.10
PLACEMENT_TOLERANCE = 0.04


def get_cube_position(env, body_id):
    return env.data.xpos[body_id].copy()


def make_grasp_orientation(env, cube_body):
    """
    Diagnostic orientation calculation.
    Uses simulator cube orientation, not camera perception.
    """

    cube_rotation = (
        env.data.xmat[cube_body].reshape(3, 3).copy()
    )

    y_axis = cube_rotation[:, 0].copy()
    y_axis[2] = 0.0
    y_axis /= np.linalg.norm(y_axis)

    z_axis = np.array([0.0, 0.0, -1.0])

    x_axis = np.cross(y_axis, z_axis)
    x_axis /= np.linalg.norm(x_axis)

    y_axis = np.cross(z_axis, x_axis)
    y_axis /= np.linalg.norm(y_axis)

    rotation = np.column_stack([x_axis, y_axis, z_axis])

    quaternion = np.zeros(4, dtype=np.float64)

    mujoco.mju_mat2Quat(
        quaternion,
        rotation.reshape(-1),
    )

    return quaternion


def move(env, position, quaternion, steps=MOVE_STEPS):
    return env.move_ee(
        np.asarray(position, dtype=float),
        steps=steps,
        orientation_wxyz=quaternion,
    )


def main():
    print("\nMTCTC SINGLE-CUBE PICK AND PLACE TEST")
    print("=" * 65)

    cfg = MTCTCConfig(seed=SEED)
    env = MTCTCEnv(cfg, render=True)

    try:
        env.reset(SEED)

        # --------------------------------------------------
        # 1. Select the first cube.
        # --------------------------------------------------

        cube_meta = env._cube_meta()[0]

        cube_body = int(cube_meta["body"])
        cube_name = cube_meta["name"]

        source = get_cube_position(env, cube_body)

        source_table = int(env.cube_states[0]["table"])
        target_table = (source_table + 1) % 3

        print("\nSELECTED CUBE")
        print("Name:", cube_name)
        print("Source table:", source_table)
        print("Initial position:", np.round(source, 4))

        # --------------------------------------------------
        # 2. Select another table as destination.
        # --------------------------------------------------

        target_xy = np.asarray(
            cfg.table_centers[target_table],
            dtype=float,
        )

        target = np.array([
            target_xy[0],
            target_xy[1],
            cfg.table_top + cfg.cube_half,
        ])

        print("\nDESTINATION")
        print("Target table:", target_table)
        print("Target cube centre:", np.round(target, 4))

        # --------------------------------------------------
        # 3. Calculate orientation and waypoints.
        # --------------------------------------------------

        quaternion = make_grasp_orientation(
            env,
            cube_body,
        )

        grasp = source.copy()
        grasp[2] += GRASP_HEIGHT

        approach = grasp.copy()
        approach[2] += APPROACH_HEIGHT

        lift = grasp.copy()
        lift[2] += LIFT_HEIGHT

        target_grasp = target.copy()
        target_grasp[2] += GRASP_HEIGHT

        target_approach = target_grasp.copy()
        target_approach[2] += LIFT_HEIGHT

        print("\nGRASP ORIENTATION [w, x, y, z]")
        print(np.round(quaternion, 5))

        # --------------------------------------------------
        # 4. Open gripper and approach.
        # --------------------------------------------------

        print("\n[1/8] Opening gripper...")

        env.set_gripper(
            opened=True,
            steps=GRIPPER_STEPS,
        )

        env.wait(WAIT_STEPS)

        print("[2/8] Approaching cube...")

        if not move(env, approach, quaternion):
            raise RuntimeError("Approach movement failed.")

        env.wait(WAIT_STEPS)

        # --------------------------------------------------
        # 5. Descend and grasp.
        # --------------------------------------------------

        print("[3/8] Descending to grasp position...")

        if not move(env, grasp, quaternion):
            raise RuntimeError("Descent movement failed.")

        env.wait(WAIT_STEPS)

        print("[4/8] Closing gripper...")

        env.set_gripper(
            opened=False,
            steps=GRIPPER_STEPS,
        )

        env.wait(WAIT_STEPS)

        # --------------------------------------------------
        # 6. Lift and verify.
        # --------------------------------------------------

        print("[5/8] Lifting cube...")

        if not move(env, lift, quaternion):
            raise RuntimeError("Lift movement failed.")

        env.wait(WAIT_STEPS)

        cube_after_lift = get_cube_position(
            env,
            cube_body,
        )

        lift_distance = float(
            cube_after_lift[2] - source[2]
        )

        print("Cube after lift:", np.round(cube_after_lift, 4))
        print(f"Vertical lift: {lift_distance:.4f} m")

        if lift_distance < MIN_LIFT_DISTANCE:
            raise RuntimeError(
                "Grasp verification failed: "
                f"cube lifted only {lift_distance:.4f} m."
            )

        print("PHYSICAL GRASP VERIFIED.")

        # --------------------------------------------------
        # 7. Transport and place.
        # --------------------------------------------------

        print("[6/8] Transporting cube...")

        if not move(env, target_approach, quaternion):
            raise RuntimeError("Transport movement failed.")

        env.wait(WAIT_STEPS)

        print("[7/8] Lowering cube onto destination...")

        if not move(env, target_grasp, quaternion):
            raise RuntimeError("Placement descent failed.")

        env.wait(WAIT_STEPS)

        print("Opening gripper...")

        env.set_gripper(
            opened=True,
            steps=GRIPPER_STEPS,
        )

        env.wait(WAIT_STEPS)

        # --------------------------------------------------
        # 8. Retreat and verify placement.
        # --------------------------------------------------

        print("[8/8] Retreating...")

        if not move(env, target_approach, quaternion):
            raise RuntimeError("Retreat movement failed.")

        env.wait(120)

        final_position = get_cube_position(
            env,
            cube_body,
        )

        placement_error = float(
            np.linalg.norm(final_position - target)
        )

        print("\nFINAL VERIFICATION")
        print("=" * 65)

        print("Initial cube position:", np.round(source, 4))
        print("Expected position:    ", np.round(target, 4))
        print("Actual final position:", np.round(final_position, 4))

        print(f"Lift distance:       {lift_distance:.4f} m")
        print(f"Placement error:     {placement_error:.4f} m")

        if placement_error <= PLACEMENT_TOLERANCE:
            print("\nSUCCESS: PICK AND PLACE COMPLETED.")
        else:
            print("\nFAILED: CUBE DID NOT REACH THE TARGET.")

    except Exception as error:
        print("\nTEST FAILED")
        print(type(error).__name__ + ":", error)

    finally:
        env.close()


if __name__ == "__main__":
    main()
