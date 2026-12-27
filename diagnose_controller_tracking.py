import numpy as np

from mtctc.env import MTCTCEnv


env = MTCTCEnv(render=False)

try:
    env.reset(seed=7)

    print("\nTCP CONTROLLER DIAGNOSTIC")
    print("=" * 60)

    # 1. Проверяем геометрию TCP относительно hand.
    hand_id = env.ids.hand_body
    tcp_id = env.ids.tcp_site

    hand_pos = env.data.xpos[hand_id].copy()
    tcp_pos = env.data.site_xpos[tcp_id].copy()

    print("\nINITIAL GEOMETRY")
    print("Hand position:", hand_pos)
    print("TCP position: ", tcp_pos)
    print("World offset: ", tcp_pos - hand_pos)
    print("Local site offset:", env.model.site_pos[tcp_id])
    print("Simulation timestep:", env.model.opt.timestep)

    # 2. Проверяем IK отдельно от движения.
    target = np.array([0.50, 0.00, 0.45])

    q_target = env._solve_ik(target)

    print("\nIK TEST")
    print("Target:", target)

    if q_target is None:
        print("IK RESULT: No solution")
    else:
        predicted = env.ik_data.site_xpos[tcp_id].copy()

        print("IK solution:", q_target)
        print("Predicted TCP:", predicted)
        print("Predicted error:", np.linalg.norm(predicted - target))

        # 3. Выполняем реальное движение.
        reached = env.move_ee(target, steps=600)

        actual_after_move = env.data.site_xpos[tcp_id].copy()

        print("\nAFTER MOVEMENT")
        print("move_ee returned:", reached)
        print("Actual TCP:", actual_after_move)
        print("TCP error:", np.linalg.norm(actual_after_move - target))

        # 4. Даём сервоприводам дополнительное время.
        env._step_simulation(500)

        actual_after_wait = env.data.site_xpos[tcp_id].copy()

        print("\nAFTER EXTRA 500 SIMULATION STEPS")
        print("Actual TCP:", actual_after_wait)
        print("TCP error:", np.linalg.norm(actual_after_wait - target))

        if env._action_trace:
            print("\nLAST ACTION EVENT")
            print(env._action_trace[-1])

finally:
    env.close()
