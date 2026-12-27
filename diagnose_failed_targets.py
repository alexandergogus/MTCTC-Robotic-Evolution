
import numpy as np
from mtctc.env import MTCTCEnv

TARGETS = [
    np.array([0.649, 0.355, 0.313]),
    np.array([0.530, 0.020, 0.313]),
    np.array([0.420, -0.251, 0.313]),
]

for i, target in enumerate(TARGETS, 1):
    env = MTCTCEnv(render=False)

    try:
        env.reset(seed=7)

        tcp_id = env.ids.tcp_site

        print("\n" + "=" * 65)
        print(f"TARGET TEST {i}")
        print("=" * 65)
        print("Target:", target)

        q_target = env._solve_ik(target)

        if q_target is None:
            print("IK RESULT: NO SOLUTION")
            continue

        predicted = env.ik_data.site_xpos[tcp_id].copy()
        predicted_error = np.linalg.norm(predicted - target)

        print("Predicted TCP:", predicted)
        print("Predicted error:", predicted_error)

        reached = env.move_ee(target, steps=600)

        actual = env.data.site_xpos[tcp_id].copy()
        actual_error = np.linalg.norm(actual - target)

        print("\nMOVEMENT RESULT")
        print("move_ee returned:", reached)
        print("Actual TCP:", actual)
        print("Actual error:", actual_error)

        if env._action_trace:
            event = env._action_trace[-1]
            print("Failure reason:", event.get("failure_reason"))
            print("Executed steps:", event.get("executed_steps"))

    finally:
        env.close()
