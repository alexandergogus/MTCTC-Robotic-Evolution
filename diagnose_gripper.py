import mujoco

from mtctc.env import MTCTCEnv


env = MTCTCEnv(render=False)

try:
    env.reset(seed=7)

    actuator = env.gripper_actuator_id

    print("\nGRIPPER DIAGNOSTIC")
    print("=" * 65)

    print("\nGRIPPER ACTUATOR")
    print("Actuator ID:", actuator)
    print("Actuator name:", mujoco.mj_id2name(
        env.model, mujoco.mjtObj.mjOBJ_ACTUATOR, actuator
    ))
    print("Control range:", env.model.actuator_ctrlrange[actuator])
    print("Initial control:", env.data.ctrl[actuator])

    print("\nFINGER JOINTS")

    for i, jid in enumerate(env.finger_joint_ids):
        address = env.model.jnt_qposadr[jid]
        print(
            f"Finger {i + 1}: "
            f"qpos={env.data.qpos[address]:.6f}, "
            f"range={env.model.jnt_range[jid]}"
        )

    def print_finger_state(label):
        print(f"\n{label}")
        print("Control:", env.data.ctrl[actuator])

        for i, jid in enumerate(env.finger_joint_ids):
            address = env.model.jnt_qposadr[jid]
            velocity_address = env.model.jnt_dofadr[jid]

            print(
                f"Finger {i + 1}: "
                f"qpos={env.data.qpos[address]:.6f}, "
                f"qvel={env.data.qvel[velocity_address]:.6f}"
            )

    # Test opening.
    env.set_gripper(opened=True, steps=300)
    print_finger_state("AFTER OPENING")

    # Test closing.
    env.set_gripper(opened=False, steps=300)
    print_finger_state("AFTER CLOSING")

    # Test opening again.
    env.set_gripper(opened=True, steps=300)
    print_finger_state("AFTER SECOND OPENING")

    print("\nFINAL SIMULATION CONTACTS:", env.data.ncon)

finally:
    env.close()
