
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from mtctc.config import MTCTCConfig
from mtctc.env import MTCTCEnv
from mtctc.agent import MTCTCAgent


SEED = 7
CUBES_PER_COLOR = 2

OUTPUT_DIR = Path("debug_seed7_output")
OUTPUT_DIR.mkdir(exist_ok=True)


def json_default(value: Any):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    return str(value)


def main():
    cfg = MTCTCConfig(
        cubes_per_color=CUBES_PER_COLOR,
    )

    env = MTCTCEnv(
        cfg,
        render=False,
    )

    try:
        print("=" * 70)
        print(f"RUNNING MTCTC SEED {SEED}")
        print("=" * 70)

        env.reset(seed=SEED)

        agent = MTCTCAgent(env)

        # Execute the complete episode.
        agent_log = agent.run()

        print("\nEpisode finished.")

        # Save the agent log.
        agent_log_path = OUTPUT_DIR / "agent_log.json"

        with agent_log_path.open("w", encoding="utf-8") as f:
            json.dump(
                agent_log,
                f,
                indent=2,
                ensure_ascii=False,
                default=json_default,
            )

        print(f"Agent log saved: {agent_log_path}")

        # Retrieve the low-level pick-and-place debug trace.
        if not hasattr(env, "get_debug_pick_place_trace"):
            raise AttributeError(
                "MTCTCEnv has no get_debug_pick_place_trace() method. "
                "Check mtctc/env.py."
            )

        trace = env.get_debug_pick_place_trace()

        trace_path = OUTPUT_DIR / "debug_pick_place_trace.json"

        with trace_path.open("w", encoding="utf-8") as f:
            json.dump(
                trace,
                f,
                indent=2,
                ensure_ascii=False,
                default=json_default,
            )

        print(f"Debug trace saved: {trace_path}")

        # Save final metrics.
        metrics = env.metrics()

        metrics_path = OUTPUT_DIR / "metrics.json"

        with metrics_path.open("w", encoding="utf-8") as f:
            json.dump(
                metrics,
                f,
                indent=2,
                ensure_ascii=False,
                default=json_default,
            )

        print(f"Metrics saved: {metrics_path}")

        print("\n" + "=" * 70)
        print("FINAL METRICS")
        print("=" * 70)

        print(json.dumps(
            metrics,
            indent=2,
            ensure_ascii=False,
            default=json_default,
        ))

        print("\n" + "=" * 70)
        print("DEBUG TRACE STRUCTURE")
        print("=" * 70)

        if isinstance(trace, dict):
            print("Top-level keys:", list(trace.keys()))

            for key, value in trace.items():
                if isinstance(value, list):
                    print(
                        f"{key}: list with {len(value)} elements"
                    )
                    if value:
                        print(
                            "First element keys:",
                            list(value[0].keys())
                            if isinstance(value[0], dict)
                            else type(value[0]).__name__,
                        )
                else:
                    print(f"{key}: {type(value).__name__}")

        elif isinstance(trace, list):
            print(f"Trace contains {len(trace)} records.")

            if trace and isinstance(trace[0], dict):
                print("First record keys:", list(trace[0].keys()))

        else:
            print("Trace type:", type(trace).__name__)

        print("\n" + "=" * 70)
        print("EPISODE COMPLETE")
        print("=" * 70)

    finally:
        env.close()


if __name__ == "__main__":
    main()
