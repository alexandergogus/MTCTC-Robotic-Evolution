
from mtctc.config import MTCTCConfig
from mtctc.env import MTCTCEnv
import mujoco
import numpy as np

env = MTCTCEnv(
    MTCTCConfig(cubes_per_color=2),
    render=False,
)

try:
    env.reset(seed=7)

    model = env.model

    print("\nPANDA ARM JOINT LIMITS")
    print("=" * 90)

    for i, qpos_address in enumerate(env.arm_qpos_adrs):
        matches = np.flatnonzero(
            model.jnt_qposadr == qpos_address
        )

        if len(matches) != 1:
            print(
                f"{i + 1}. Could not uniquely identify joint "
                f"at qpos address {qpos_address}: {matches}"
            )
            continue

        joint_id = int(matches[0])

        name = mujoco.mj_id2name(
            model,
            mujoco.mjtObj.mjOBJ_JOINT,
            joint_id,
        )

        print(
            f"{i + 1}. {name}: "
            f"limited={bool(model.jnt_limited[joint_id])}, "
            f"range={model.jnt_range[joint_id].tolist()}, "
            f"qpos_address={qpos_address}, "
            f"dof_address={env.arm_dof_adrs[i]}"
        )

finally:
    env.close()
