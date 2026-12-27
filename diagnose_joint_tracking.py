
import numpy as np
from mtctc.env import MTCTCEnv

TARGETS = [
    np.array([0.649, 0.355, 0.313]),
    np.array([0.530, 0.020, 0.313]),
    np.array([0.420, -0.251, 0.313]),
]


def get_joint_positions(env):
    joint_ids = env.ids.arm_joint_ids
    addresses = [
        env.model.jnt_qposadr[jid]
        for jid in joint_ids
    ]
    return env.data.qpos[addresses].copy()


def test_mode(name, sequential):
    env = MTCTCEnv(render=False)

    try:
        env.reset(seed=7)

        print("\n" + "=" * 70)
        print(name)
        print("=" * 70)

        for i, target in enumerate(TARGETS, 1):
            q_target = env._solve_ik(target)

            print(f"\n--- Target {i} ---")
            print("Target TCP:", target)

            if q_target is None:
                print("IK: NO SOLUTION")
                continue

            q_target = np.asarray(q_target).copy()

            print("IK joint target:", np.round(q_target, 5))

            reached = env.move_ee(target, steps=600)

            q_actual = get_joint_positions(env)
            joint_error = q_actual - q_target

            tcp_actual = env.data.site_xpos[
                env.ids.tcp_site
            ].copy()

            print("move_ee:", reached)
            print("Actual TCP:", np.round(tcp_actual, 5))
            print(
                "TCP error:",
                round(float(np.linalg.norm(tcp_actual - target)), 5),
                "m"
            )

            print("Actual joints:", np.round(q_actual, 5))
            print("Joint error:", np.round(joint_error, 5))
            print(
                "Max absolute joint error:",
                round(float(np.max(np.abs(joint_error))), 5)
            )

            print("Joint velocities:", np.round(
                env.data.qvel[
                    [
                        env.model.jnt_dofadr[jid]
                        for jid in env.ids.arm_joint_ids
                    ]
                ],
                5
            ))

            if not sequential:
                # Restore the initial robot state before the next target.
                env.reset(seed=7)

    finally:
        env.close()


test_mode("ISOLATED TARGETS", sequential=False)
test_mode("SEQUENTIAL TARGETS", sequential=True)
