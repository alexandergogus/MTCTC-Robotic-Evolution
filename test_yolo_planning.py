from mtctc.config import MTCTCConfig
from mtctc.env import MTCTCEnv
from mtctc.agent import MTCTCAgent
from mtctc.planning import assign_colors, order_objects


def main():
    cfg = MTCTCConfig(seed=7)
    env = MTCTCEnv(cfg)

    try:
        env.reset(seed=7)

        agent = MTCTCAgent(env)

        detections = agent.scan()

        assignment, counts = assign_colors(
            detections,
            cfg.table_centers,
        )

        jobs = order_objects(
            detections,
            assignment,
            cfg.table_centers,
        )

        print("\nYOLO + MTCTC PLANNING TEST")
        print("=" * 55)

        print("\nDetections:", len(detections))

        print("\nCount matrix:")
        print(counts)

        print("\nColor assignment:")
        for table, color in assignment.items():
            print(f"Table {table}: {color}")

        print("\nPlanned jobs:", len(jobs))

        for table, color, obj, level in jobs:
            print(
                f"Table {table} | "
                f"Color {color:5s} | "
                f"Level {level} | "
                f"Source {obj['position']}"
            )

        print("\nTotal jobs:", len(jobs))
        print("Planning test completed.")

    finally:
        env.close()


if __name__ == "__main__":
    main()
