from __future__ import annotations

import numpy as np
import mujoco

from mtctc.config import MTCTCConfig
from mtctc.env import MTCTCEnv


# ============================================================
# CONFIGURATION
# ============================================================

SEED = 7

MOVE_STEPS = 360
GRIPPER_STEPS = 180
SETTLE_STEPS = 60

APPROACH_HEIGHT = 0.12
GRASP_HEIGHT_ABOVE_CENTER = 0.010
LIFT_HEIGHT = 0.16

MIN_SUCCESSFUL_LIFT = 0.10


# ============================================================
# GENERAL HELPERS
# ============================================================

def body_name(model, body_id: int) -> str:
    name = mujoco.mj_id2name(
        model,
        mujoco.mjtObj.mjOBJ_BODY,
        body_id,
    )
    return name or f"body_{body_id}"


def geom_name(model, geom_id: int) -> str:
    name = mujoco.mj_id2name(
        model,
        mujoco.mjtObj.mjOBJ_GEOM,
        geom_id,
    )
    return name or f"geom_{geom_id}"


def get_tcp_pose(env):
    site_id = env.tcp_site

    position = env.data.site_xpos[site_id].copy()
    rotation = env.data.site_xmat[site_id].reshape(3, 3).copy()

    return position, rotation


def get_cube_position(env, cube_body: int) -> np.ndarray:
    return env.data.xpos[cube_body].copy()


def rotation_error_rad(
    target_rotation: np.ndarray,
    current_rotation: np.ndarray,
) -> float:
    relative = target_rotation @ current_rotation.T

    cosine = (np.trace(relative) - 1.0) / 2.0
    cosine = np.clip(cosine, -1.0, 1.0)

    return float(np.arccos(cosine))


def step_simulation(env, steps: int):
    for _ in range(steps):
        mujoco.mj_step(env.model, env.data)

    mujoco.mj_forward(env.model, env.data)


# ============================================================
# GRASP ORIENTATION
# ============================================================

def make_grasp_orientation(
    env,
    cube_body: int,
):
    """
    Diagnostic-only orientation calculation.

    Uses the cube's true MuJoCo orientation to align the
    gripper closing axis with one horizontal cube axis.

    TCP local Y: finger closing direction.
    TCP local Z: points vertically downward.
    TCP local X: completes a right-handed coordinate frame.

    This oracle information must NOT be used by the final agent.
    """

    cube_rotation = (
        env.data.xmat[cube_body]
        .reshape(3, 3)
        .copy()
    )

    # Align TCP local Y with the cube's first horizontal axis.
    y_axis = cube_rotation[:, 0].copy()
    y_axis[2] = 0.0

    norm = np.linalg.norm(y_axis)
    if norm < 1e-8:
        raise RuntimeError("Cannot construct grasp orientation.")

    y_axis /= norm

    # Point TCP local Z vertically downward.
    z_axis = np.array(
        [0.0, 0.0, -1.0],
        dtype=np.float64,
    )

    # Construct a right-handed orthonormal frame.
    x_axis = np.cross(y_axis, z_axis)
    x_axis /= np.linalg.norm(x_axis)

    y_axis = np.cross(z_axis, x_axis)
    y_axis /= np.linalg.norm(y_axis)

    target_rotation = np.column_stack(
        [x_axis, y_axis, z_axis]
    )

    quaternion = np.zeros(4, dtype=np.float64)

    mujoco.mju_mat2Quat(
        quaternion,
        target_rotation.reshape(-1),
    )

    return quaternion, target_rotation


# ============================================================
# CONTACT DIAGNOSTICS
# ============================================================

def find_finger_bodies(env):
    """
    Find robot bodies whose names contain 'finger'.
    """

    result = []

    for body_id in range(env.model.nbody):
        name = body_name(env.model, body_id).lower()

        if "finger" in name:
            result.append(body_id)

    return result


def inspect_contacts(
    env,
    cube_geom: int,
    finger_bodies: list[int],
    title: str,
):
    print(f"\n{title}")
    print("-" * 65)

    finger_set = set(finger_bodies)
    contacts_found = 0

    left_contacts = 0
    right_contacts = 0

    for contact_id in range(env.data.ncon):
        contact = env.data.contact[contact_id]

        geom1 = int(contact.geom1)
        geom2 = int(contact.geom2)

        if geom1 == cube_geom:
            other_geom = geom2
        elif geom2 == cube_geom:
            other_geom = geom1
        else:
            continue

        other_body = int(env.model.geom_bodyid[other_geom])

        if other_body not in finger_set:
            continue

        contacts_found += 1

        finger_name = body_name(
            env.model,
            other_body,
        )

        print(
            f"Contact {contacts_found}: "
            f"{finger_name}, "
            f"geom={geom_name(env.model, other_geom)}, "
            f"position={np.round(contact.pos, 5)}"
        )

        if "left" in finger_name.lower():
            left_contacts += 1
        elif "right" in finger_name.lower():
            right_contacts += 1

        # MuJoCo contact force:
        # force[0] is the normal component in the contact frame.
        force = np.zeros(6, dtype=np.float64)

        mujoco.mj_contactForce(
            env.model,
            env.data,
            contact_id,
            force,
        )

        print(
            f"    normal force: {force[0]:.5f} N"
        )

    print(f"\nTotal finger contacts: {contacts_found}")
    print(f"Left finger contacts:  {left_contacts}")
    print(f"Right finger contacts: {right_contacts}")

    if contacts_found == 0:
        print("WARNING: No finger-to-cube contacts detected.")

    return {
        "total": contacts_found,
        "left": left_contacts,
        "right": right_contacts,
    }


# ============================================================
# MAIN DIAGNOSTIC
# ============================================================

def main():
    print("\nSINGLE-CUBE GRASP ORIENTATION DIAGNOSTIC")
    print("=" * 70)

    cfg = MTCTCConfig(seed=SEED)
    env = MTCTCEnv(cfg)

    # --------------------------------------------------------
    # 1. Reset
    # --------------------------------------------------------

    env.reset(seed=SEED)

    cube_meta = env._cube_meta()[0]

    cube_body = int(cube_meta["body"])
    cube_geom = int(cube_meta["geom"])

    finger_bodies = find_finger_bodies(env)

    if len(finger_bodies) < 2:
        raise RuntimeError(
            f"Expected two finger bodies, found: {finger_bodies}"
        )

    print("\nSELECTED CUBE")
    print("-" * 65)
    print("Body:", body_name(env.model, cube_body))
    print("Geom:", geom_name(env.model, cube_geom))
    print("Finger bodies:", finger_bodies)

    cube_initial = get_cube_position(env, cube_body)

    print("Initial cube position:", np.round(cube_initial, 6))

    # --------------------------------------------------------
    # 2. Calculate diagnostic grasp orientation
    # --------------------------------------------------------

    grasp_quaternion, grasp_rotation = make_grasp_orientation(
        env,
        cube_body,
    )

    print("\nTARGET GRASP ORIENTATION")
    print("-" * 65)
    print(np.round(grasp_rotation, 6))

    print("\nQuaternion [w, x, y, z]:")
    print(np.round(grasp_quaternion, 6))

    # --------------------------------------------------------
    # 3. Calculate movement targets
    # --------------------------------------------------------

    cube_x, cube_y, cube_z = cube_initial

    approach_target = np.array(
        [
            cube_x,
            cube_y,
            cube_z + APPROACH_HEIGHT,
        ],
        dtype=np.float64,
    )

    grasp_target = np.array(
        [
            cube_x,
            cube_y,
            cube_z + GRASP_HEIGHT_ABOVE_CENTER,
        ],
        dtype=np.float64,
    )

    lift_target = np.array(
        [
            cube_x,
            cube_y,
            cube_z + LIFT_HEIGHT,
        ],
        dtype=np.float64,
    )

    print("\nMOVEMENT TARGETS")
    print("-" * 65)
    print("Approach:", np.round(approach_target, 5))
    print("Grasp:   ", np.round(grasp_target, 5))
    print("Lift:    ", np.round(lift_target, 5))

    # --------------------------------------------------------
    # 4. Open gripper
    # --------------------------------------------------------

    print("\n[1/6] Opening gripper...")

    env.set_gripper(
        opened=True,
        steps=GRIPPER_STEPS,
    )

    # --------------------------------------------------------
    # 5. Approach
    # --------------------------------------------------------

    print("\n[2/6] Moving to approach position...")

    approach_result = env.move_ee(
        approach_target,
        steps=MOVE_STEPS,
        orientation_wxyz=grasp_quaternion,
    )

    print("Approach result:", approach_result)

    tcp_position, tcp_rotation = get_tcp_pose(env)

    print("TCP position:", np.round(tcp_position, 6))
    print(
        "TCP orientation error:",
        f"{rotation_error_rad(grasp_rotation, tcp_rotation):.5f} rad",
    )

    if not approach_result:
        print("\nFAILED: Approach movement was unsuccessful.")
        return

    # --------------------------------------------------------
    # 6. Descend to grasp position
    # --------------------------------------------------------

    print("\n[3/6] Descending to grasp position...")

    descent_result = env.move_ee(
        grasp_target,
        steps=MOVE_STEPS,
        orientation_wxyz=grasp_quaternion,
    )

    print("Descent result:", descent_result)

    tcp_position, tcp_rotation = get_tcp_pose(env)

    print("TCP position:", np.round(tcp_position, 6))
    print(
        "TCP position error:",
        f"{np.linalg.norm(tcp_position - grasp_target):.5f} m",
    )
    print(
        "TCP orientation error:",
        f"{rotation_error_rad(grasp_rotation, tcp_rotation):.5f} rad",
    )

    if not descent_result:
        print("\nFAILED: Descent movement was unsuccessful.")
        return

    # --------------------------------------------------------
    # 7. Close gripper
    # --------------------------------------------------------

    print("\n[4/6] Closing gripper...")

    env.set_gripper(
        opened=False,
        steps=GRIPPER_STEPS,
    )

    step_simulation(env, SETTLE_STEPS)

    cube_after_close = get_cube_position(
        env,
        cube_body,
    )

    print("Cube position after closing:", np.round(cube_after_close, 6))
    print(
        "Cube displacement after closing:",
        f"{np.linalg.norm(cube_after_close - cube_initial):.6f} m",
    )

    print("\nFinger joint positions:")

    for joint_id in env.finger_joint_ids:
        qpos_address = env.model.jnt_qposadr[joint_id]
        print(
            f"  joint {joint_id}: "
            f"{env.data.qpos[qpos_address]:.6f}"
        )

    contact_before_lift = inspect_contacts(
        env,
        cube_geom,
        finger_bodies,
        "FINGER CONTACTS BEFORE LIFT",
    )

    # --------------------------------------------------------
    # 8. Lift
    # --------------------------------------------------------

    print("\n[5/6] Lifting while maintaining grasp orientation...")

    lift_result = env.move_ee(
        lift_target,
        steps=MOVE_STEPS,
        orientation_wxyz=grasp_quaternion,
    )

    print("Lift movement result:", lift_result)

    step_simulation(env, SETTLE_STEPS)

    cube_after_lift = get_cube_position(
        env,
        cube_body,
    )

    tcp_position, tcp_rotation = get_tcp_pose(env)

    print("\nAFTER LIFT")
    print("-" * 65)
    print("TCP position:", np.round(tcp_position, 6))
    print("Cube position:", np.round(cube_after_lift, 6))

    vertical_displacement = (
        cube_after_lift[2] - cube_initial[2]
    )

    total_displacement = np.linalg.norm(
        cube_after_lift - cube_initial
    )

    final_orientation_error = rotation_error_rad(
        grasp_rotation,
        tcp_rotation,
    )

    print(
        "Cube vertical displacement:",
        f"{vertical_displacement:.6f} m",
    )
    print(
        "Cube total displacement:",
        f"{total_displacement:.6f} m",
    )
    print(
        "Final TCP orientation error:",
        f"{final_orientation_error:.5f} rad",
    )

    contact_after_lift = inspect_contacts(
        env,
        cube_geom,
        finger_bodies,
        "FINGER CONTACTS AFTER LIFT",
    )

    # --------------------------------------------------------
    # 9. Final result
    # --------------------------------------------------------

    print("\n[6/6] FINAL RESULT")
    print("=" * 70)

    grasp_contacts_ok = (
        contact_before_lift["left"] > 0
        and contact_before_lift["right"] > 0
    )

    lift_ok = (
        vertical_displacement >= MIN_SUCCESSFUL_LIFT
    )

    orientation_ok = (
        final_orientation_error < 0.18
    )

    print("Approach successful:       ", bool(approach_result))
    print("Descent successful:        ", bool(descent_result))
    print("Lift command successful:   ", bool(lift_result))
    print("Both fingers contacted cube:", grasp_contacts_ok)
    print("TCP orientation acceptable:", orientation_ok)
    print("Cube lifted sufficiently:  ", lift_ok)

    if (
        approach_result
        and descent_result
        and lift_result
        and grasp_contacts_ok
        and orientation_ok
        and lift_ok
    ):
        print("\nRESULT: PHYSICAL GRASP SUCCESS")
    else:
        print("\nRESULT: PHYSICAL GRASP FAILED")

        if not grasp_contacts_ok:
            print("- The two fingers did not both contact the cube.")

        if not orientation_ok:
            print("- The TCP did not maintain the requested orientation.")

        if not lift_ok:
            print("- The cube did not rise by the required distance.")

    print("\nDiagnostic completed.")


if __name__ == "__main__":
    main()
