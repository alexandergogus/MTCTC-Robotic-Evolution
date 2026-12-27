
import numpy as np
import mujoco

from mtctc.env import MTCTCEnv


TARGETS = [
    np.array([0.649, 0.355, 0.313]),
    np.array([0.530, 0.020, 0.313]),
    np.array([0.420, -0.251, 0.313]),
]


def name(model, obj_type, obj_id):
    return mujoco.mj_id2name(model, obj_type, int(obj_id))


env = MTCTCEnv(render=False)

try:
    env.reset(seed=7)

    model = env.model
    data = env.data

    joint_ids = env.ids.arm_joint_ids
    actuator_ids = env.ids.arm_actuator_ids

    print("\nJOINT / ACTUATOR MAPPING")
    print("=" * 75)

    for i, (jid, aid) in enumerate(
        zip(joint_ids, actuator_ids), 1
    ):
        qadr = model.jnt_qposadr[jid]
        dadr = model.jnt_dofadr[jid]

        transmitted_joint = model.actuator_trnid[aid, 0]

        print(f"\nINDEX {i}")
        print("Joint:", name(model, mujoco.mjtObj.mjOBJ_JOINT, jid))
        print("Actuator:", name(
            model, mujoco.mjtObj.mjOBJ_ACTUATOR, aid
        ))
        print("Actuator controls joint:", name(
            model, mujoco.mjtObj.mjOBJ_JOINT,
            transmitted_joint
        ))
        print("Joint range:", model.jnt_range[jid])
        print("Actuator ctrl range:", model.actuator_ctrlrange[aid])
        print("Actuator limited:", model.actuator_ctrllimited[aid])
        print("Current qpos:", data.qpos[qadr])
        print("Current qvel:", data.qvel[dadr])
        print("Current ctrl:", data.ctrl[aid])
        print("Gain parameters:", model.actuator_gainprm[aid])
        print("Bias parameters:", model.actuator_biasprm[aid])

    print("\n" + "=" * 75)
    print("SEQUENTIAL MOVEMENT WITH ACTUAL IK TARGET")
    print("=" * 75)

    for i, target in enumerate(TARGETS, 1):
        solutions = []
        original_solve_ik = env._solve_ik

        def recording_solve_ik(*args, **kwargs):
            result = original_solve_ik(*args, **kwargs)
            if result is not None:
                solutions.append(np.asarray(result).copy())
            return result

        env._solve_ik = recording_solve_ik

        reached = env.move_ee(target, steps=600)

        env._solve_ik = original_solve_ik

        print(f"\nTARGET {i}: {target}")
        print("move_ee returned:", reached)

        if not solutions:
            print("No IK solution used.")
            continue

        q_target = solutions[-1]

        actual = np.array([
            data.qpos[model.jnt_qposadr[jid]]
            for jid in joint_ids
        ])

        print("IK used by move_ee:", np.round(q_target, 5))
        print("Actual joints:", np.round(actual, 5))
        print("Joint error:", np.round(actual - q_target, 5))

        print("Actual actuator controls:", np.round(
            data.ctrl[actuator_ids], 5
        ))

        tcp = data.site_xpos[env.ids.tcp_site].copy()
        print("TCP:", np.round(tcp, 5))
        print("TCP error:", np.linalg.norm(tcp - target))

finally:
    env.close()
