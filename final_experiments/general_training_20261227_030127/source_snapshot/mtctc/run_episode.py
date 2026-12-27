from .env import MTCTCEnv
from .agent import MTCTCAgent
from .evaluator import evaluate
import json
import argparse
from .config import MTCTCConfig

def run_episode(seed=7, max_cubes_per_color=None):
    cfg = None

    if max_cubes_per_color is not None:
        cfg = MTCTCConfig(
            cubes_per_color=int(max_cubes_per_color)
        )

    env = MTCTCEnv(cfg=cfg, render=False)

    try:
        env.reset(seed)

        # Evaluator-only snapshot, before the policy acts.
        initial_state = env.oracle_state()

        agent = MTCTCAgent(env)
        agent_log = agent.run()

        print("\n=== CUBE GEOMETRY MAPPING ===")

        for meta in env._cube_meta():
            geom_id = int(meta["geom"])
            body_id = int(meta["body"])

            print(
                meta["name"],
                "geom_id=", geom_id,
                "geom_name=", env.model.geom(geom_id).name,
                "body_id=", body_id,
                "body_name=", env.model.body(body_id).name,
            )

        print("\n=== CUBE GEOMETRY LOOKUP ===")
        print(env._cube_geom_to_index)

        print("\n=== ALL CURRENT MUJOCO CONTACTS ===")

        for i in range(env.data.ncon):
            contact = env.data.contact[i]

            g1 = int(contact.geom1)
            g2 = int(contact.geom2)

            print(
                f"Contact {i}:",
                f"geom1={g1} ({env.model.geom(g1).name}),",
                f"geom2={g2} ({env.model.geom(g2).name}),",
                f"body1={env.model.geom_bodyid[g1]},",
                f"body2={env.model.geom_bodyid[g2]}"
            )

        print("\nRAW CUBE CONTACTS")
        print("Total MuJoCo contacts:", env.data.ncon)

        for contact in getattr(env, "_last_raw_cube_contacts", []):
            print(contact)

        print("\nFINGER BODY IDS")
        print("Left finger:", env.ids.left_finger_body)
        print("Right finger:", env.ids.right_finger_body)
        # Save failed robot movements for debugging.
        failed_moves = [
            event
            for event in env._action_trace
            if (
                event.get("action") == "move_ee"
                and not event.get("reached", 0)
            )
        ]

        with open("failed_moves.json", "w", encoding="utf-8") as f:
            json.dump(
                failed_moves,
                f,
                indent=2,
                ensure_ascii=False
            )

        print(f"\nFailed movements saved: {len(failed_moves)}")

        result = evaluate(
            env=env,
            initial_state=initial_state,
            agent_log=agent_log,
        )

        print("\nMULTI-CUBE CONTACT DIAGNOSTICS")

        for item in env.cube_contact_diagnostics():
            print(
                item["object_id"],
                "color=", item["color"],
                "left=", item["left_contact_frames"],
                "right=", item["right_contact_frames"],
                "both=", item["both_contact_frames"],
                "any=", item["any_contact_frames"],
            )

        return {
            "agent": agent_log,
            "evaluation": result,
        }

    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser(
        description="Run the MTCTC robot benchmark."
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=7,
        help="Random seed."
    )

    parser.add_argument(
        "--max-cubes-per-color",
        type=int,
        default=None,
        help="Override the number of cubes per color."
    )

    args = parser.parse_args()

    if args.max_cubes_per_color is not None:
        if args.max_cubes_per_color < 1:
            parser.error("--max-cubes-per-color must be at least 1")

    result = run_episode(
        seed=args.seed,
        max_cubes_per_color=args.max_cubes_per_color,
    )

    print("\nAGENT")
    print(result["agent"])

    print("\nEVALUATION")
    for key, value in result["evaluation"].items():
        print(f"{key}: {value}")


if __name__ == "__main__":
    main()

