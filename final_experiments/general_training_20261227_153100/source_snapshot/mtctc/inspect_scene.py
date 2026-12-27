
import argparse
import time

import mujoco.viewer

from .config import MTCTCConfig
from .env import MTCTCEnv


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--fps", type=int, default=30)
    args = parser.parse_args()

    env = MTCTCEnv(MTCTCConfig(seed=args.seed), render=False)

    try:
        with mujoco.viewer.launch_passive(
            env.model,
            env.data
        ) as viewer:

            frame_time = 1.0 / max(1, args.fps)

            while viewer.is_running():
                start = time.perf_counter()

                viewer.sync()

                elapsed = time.perf_counter() - start
                time.sleep(max(0.0, frame_time - elapsed))

    finally:
        env.close()


if __name__ == "__main__":
    main()
