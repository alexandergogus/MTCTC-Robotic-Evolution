import numpy as np
import mujoco

from mtctc.env import MTCTCEnv
from mtctc.agent import HAND_ORIENTATION
from mujoco_env import _quat_wxyz_to_matrix


env = MTCTCEnv(render=False)

def test_target(name, target):
    target = np.asarray(target, dtype=float)

    print(f"\n--- {name} ---")
    print("Target:", target.tolist())

    # Test 1: position only
    q_position = env._solve_ik(
        target,
        target_rotation=None,
    )

    print("Position-only IK:", "SUCCESS" if q_position is not None else "FAILED")

    if q_position is not None:
        for address, value in zip(env.arm_qpos_adrs, q_position):
            env.ik_data.qpos[address] = value

        mujoco.mj_forward(env.model, env.ik_data)

        actual = env.ik_data.site_xpos[env.tcp_site].copy()
        print("Position-only residual:", np.linalg.norm(actual - target))

    # Test 2: position + fixed orientation
    rotation = _quat_wxyz_to_matrix(
        np.asarray(HAND_ORIENTATION, dtype=float)
    )

    q_pose = env._solve_ik(
        target,
        target_rotation=rotation,
    )

    print("Position + orientation IK:", "SUCCESS" if q_pose is not None else "FAILED")

    if q_pose is not None:
        for address, value in zip(env.arm_qpos_adrs, q_pose):
            env.ik_data.qpos[address] = value

        mujoco.mj_forward(env.model, env.ik_data)

        actual = env.ik_data.site_xpos[env.tcp_site].copy()
        print("Full-pose position residual:", np.linalg.norm(actual - target))


try:
    env.reset(seed=7)

    print("Initial TCP:", env.data.site_xpos[env.tcp_site].tolist())
    print("Hand orientation:", HAND_ORIENTATION)

    test_target(
        "Table 0 approach",
        [0.50, -0.31, 0.43],
    )

    test_target(
        "Table 1 approach",
        [0.50, 0.00, 0.43],
    )

    test_target(
        "Table 2 approach",
        [0.50, 0.31, 0.43],
    )

finally:
    env.close()