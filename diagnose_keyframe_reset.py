import mujoco
from mtctc.env import MTCTCEnv


def print_arm_state(env, title):
    model = env.model
    data = env.data

    print(f"\n{title}")
    print("-" * 70)

    for i, jid in enumerate(env.ids.arm_joint_ids):
        qadr = model.jnt_qposadr[jid]
        dadr = model.jnt_dofadr[jid]
        value = data.qpos[qadr]
        low, high = model.jnt_range[jid]

        print(
            f"joint{i + 1}: "
            f"qpos={value: .5f}, "
            f"range=[{low: .5f}, {high: .5f}], "
            f"valid={low <= value <= high}"
        )

    print("Arm actuator controls:", data.ctrl[env.ids.arm_actuator_ids])


def print_contacts(env):
    model = env.model
    data = env.data

    print("\nCONTACTS")
    print("-" * 70)

    for i in range(data.ncon):
        contact = data.contact[i]

        g1 = mujoco.mj_id2name(
            model, mujoco.mjtObj.mjOBJ_GEOM, contact.geom1
        )
        g2 = mujoco.mj_id2name(
            model, mujoco.mjtObj.mjOBJ_GEOM, contact.geom2
        )

        b1_id = model.geom_bodyid[contact.geom1]
        b2_id = model.geom_bodyid[contact.geom2]

        b1 = mujoco.mj_id2name(
            model, mujoco.mjtObj.mjOBJ_BODY, b1_id
        )
        b2 = mujoco.mj_id2name(
            model, mujoco.mjtObj.mjOBJ_BODY, b2_id
        )

        print(
            f"geom {contact.geom1} ({g1}) / "
            f"geom {contact.geom2} ({g2}) | "
            f"body {b1} / {b2} | "
            f"distance={contact.dist:.6f}"
        )


env = MTCTCEnv(render=False)

try:
    model = env.model
    data = env.data

    print("\n1. RESET THROUGH ENVIRONMENT")
    env.reset(seed=7)
    print_arm_state(env, "State after env.reset()")

    print("\n2. DIRECT KEYFRAME RESET")
    mujoco.mj_resetDataKeyframe(model, data, 0)
    mujoco.mj_forward(model, data)
    print_arm_state(env, "State after mj_resetDataKeyframe()")

    print("\n3. KEYFRAME CONTROL VALUES")
    if hasattr(model, "key_ctrl"):
        print("Keyframe arm controls:", model.key_ctrl[0, env.ids.arm_actuator_ids])
    else:
        print("model.key_ctrl is not available")

    print("\n4. SET CONTROLS TO KEYFRAME JOINT POSITIONS")
    for jid, aid in zip(env.ids.arm_joint_ids, env.ids.arm_actuator_ids):
        qadr = model.jnt_qposadr[jid]
        data.ctrl[aid] = data.qpos[qadr]

    print_arm_state(env, "State after synchronizing controls")
    print_contacts(env)

finally:
    env.close()
