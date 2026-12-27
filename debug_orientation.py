import numpy as np
import mujoco

from mtctc.env import MTCTCEnv
from mtctc.agent import HAND_ORIENTATION
from mujoco_env import _quat_wxyz_to_matrix

env = MTCTCEnv(render=False)

try:
    env.reset(seed=7)

    target = np.array([0.50, -0.31, 0.43])

    print("Initial TCP:", env.data.site_xpos[env.tcp_site].tolist())

    # 1. Solve IK using position only.
    q_position = env._solve_ik(target, target_rotation=None)

    if q_position is None:
        print("Position-only IK failed unexpectedly.")
        raise SystemExit

    # 2. Apply the resulting joint configuration to the IK model.
    for address, value in zip(env.arm_qpos_adrs, q_position):
        env.ik_data.qpos[address] = value

    mujoco.mj_forward(env.model, env.ik_data)

    actual_position = env.ik_data.site_xpos[env.tcp_site].copy()
    actual_rotation = env.ik_data.site_xmat[env.tcp_site].reshape(3, 3).copy()

    print("\n--- Position-only solution ---")
    print("Actual position:", actual_position.tolist())
    print("Position error:", np.linalg.norm(actual_position - target))
    print("Actual TCP rotation:")
    print(actual_rotation)

    print("\nTCP local axes expressed in world coordinates:")
    print("Local X:", actual_rotation[:, 0].tolist())
    print("Local Y:", actual_rotation[:, 1].tolist())
    print("Local Z:", actual_rotation[:, 2].tolist())

    # 3. Ask full-pose IK to reproduce this reachable orientation.
    q_full = env._solve_ik(target, target_rotation=actual_rotation)

    print("\n--- Full-pose IK with reachable orientation ---")
    print("Result:", "SUCCESS" if q_full is not None else "FAILED")

    if q_full is not None:
        for address, value in zip(env.arm_qpos_adrs, q_full):
            env.ik_data.qpos[address] = value

        mujoco.mj_forward(env.model, env.ik_data)

        final_position = env.ik_data.site_xpos[env.tcp_site].copy()
        final_rotation = env.ik_data.site_xmat[env.tcp_site].reshape(3, 3).copy()

        print("Position error:", np.linalg.norm(final_position - target))
        print("Rotation difference (Frobenius norm):",
              np.linalg.norm(final_rotation - actual_rotation))

    # 4. Print the currently hardcoded orientation for comparison.
    requested_rotation = _quat_wxyz_to_matrix(
        np.asarray(HAND_ORIENTATION, dtype=float)
    )

    print("\n--- Currently requested orientation ---")
    print(requested_rotation)

finally:
    env.close()
