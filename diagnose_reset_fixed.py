import numpy as np
from mtctc.env import MTCTCEnv

env = MTCTCEnv(render=False)

try:
    env.reset(seed=7)

    print("\nFIXED RESET DIAGNOSTIC")
    print("=" * 60)

    print("\nARM JOINTS")

    for i, jid in enumerate(env.arm_joint_ids):
        address = env.model.jnt_qposadr[jid]
        value = env.data.qpos[address]
        low, high = env.model.jnt_range[jid]

        print(
            f"joint{i + 1}: "
            f"qpos={value:.5f}, "
            f"range=[{low:.5f}, {high:.5f}], "
            f"valid={low <= value <= high}"
        )

    print("\nACTUATOR CONTROLS")
    print(env.data.ctrl[env.arm_actuator_ids])

    print("\nCUBE POSITIONS")

    for cube in env.scene_ids["cubes"]:
        print(
            cube["name"],
            np.round(env.data.xpos[cube["body"]], 4)
        )

    print("\nCONTACT COUNT:", env.data.ncon)

finally:
    env.close()
