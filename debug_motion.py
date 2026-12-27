from mtctc.env import MTCTCEnv
from mtctc.agent import MTCTCAgent


env = MTCTCEnv(render=False)

try:
    env.reset(seed=7)

    agent = MTCTCAgent(env)
    log = agent.run()

    print("\n=== AGENT SUMMARY ===")
    print("Completed:", log["completed"])
    print("Attempted:", log["attempted"])
    print("Failures:", len(log["failures"]))

    print("\n=== FIRST 10 FAILED MOVEMENTS ===")

    failed = [
        event
        for event in env._action_trace
        if event.get("action") == "move_ee"
        and not event.get("reached", False)
    ]

    for i, event in enumerate(failed[:10]):
        print(f"\nFailure {i + 1}:")

        for key, value in event.items():
            if key != "trajectory_samples":
                print(f"  {key}: {value}")

    print("\n=== FAILURE REASONS ===")

    reasons = {}

    for event in failed:
        reason = event.get("failure_reason", "unknown")
        reasons[reason] = reasons.get(reason, 0) + 1

    print(reasons)

finally:
    env.close()