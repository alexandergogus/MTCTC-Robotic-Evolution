import mujoco

from mtctc.env import MTCTCEnv

env = MTCTCEnv(render=False)

try:
    model = env.model
    data = env.data

    print("\nMODEL INITIALIZATION DIAGNOSTIC")
    print("=" * 70)

    print("Number of keyframes:", model.nkey)
    print("Number of joints:", model.njnt)
    print("Number of actuators:", model.nu)

    if model.nkey > 0:
        print("\nAVAILABLE KEYFRAMES")

        for i in range(model.nkey):
            key_name = mujoco.mj_id2name(
                model,
                mujoco.mjtObj.mjOBJ_KEY,
                i
            )

            print(f"\nKeyframe {i}: {key_name}")
            print(
                "Arm qpos:",
                model.key_qpos[i][
                    env.arm_qpos_adrs[0]:
                    env.arm_qpos_adrs[-1] + 1
                ]
            )

    print("\nMODEL DEFAULT ARM POSITION")

    for i, jid in enumerate(env.ids.arm_joint_ids):
        address = model.jnt_qposadr[jid]
        low, high = model.jnt_range[jid]

        print(
            f"joint{i + 1}: "
            f"qpos0={model.qpos0[address]:.5f}, "
            f"range=[{low:.5f}, {high:.5f}]"
        )

    print("\nPOSITION AFTER RESET")

    env.reset(seed=7)

    for i, jid in enumerate(env.ids.arm_joint_ids):
        address = model.jnt_qposadr[jid]
        low, high = model.jnt_range[jid]

        value = data.qpos[address]

        print(
            f"joint{i + 1}: "
            f"qpos={value:.5f}, "
            f"valid={low <= value <= high}"
        )

    print("\nACTUATOR CONTROLS AFTER RESET")

    print(data.ctrl[env.ids.arm_actuator_ids])

    print("\nCONTACTS AFTER RESET")

    for i in range(data.ncon):
        contact = data.contact[i]

        g1 = mujoco.mj_id2name(
            model, mujoco.mjtObj.mjOBJ_GEOM,
            contact.geom1
        )

        g2 = mujoco.mj_id2name(
            model, mujoco.mjtObj.mjOBJ_GEOM,
            contact.geom2
        )

        print(f"{g1} <-> {g2}, distance={contact.dist:.6f}")

finally:
    env.close()
