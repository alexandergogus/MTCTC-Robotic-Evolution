from __future__ import annotations

import argparse
import json
from pathlib import Path

import imageio.v2 as imageio
import mujoco
import numpy as np

from mtctc.config import MTCTCConfig
from mtctc.env import MTCTCEnv
from mtctc.agent import MTCTCAgent


def main():
    parser = argparse.ArgumentParser(
        description="Record an MTCTC episode with k=2."
    )

    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--fps", type=int, default=30)

    args = parser.parse_args()

    # ---------------------------------------------------------
    # Configuration
    # ---------------------------------------------------------

    cubes_per_color = 2

    output_dir = Path("visualizations")
    output_dir.mkdir(parents=True, exist_ok=True)

    output_video = (
        output_dir / f"mtctc_k2_seed{args.seed}.mp4"
    )

    print("=" * 65)
    print("MTCTC VISUALIZATION")
    print("=" * 65)
    print(f"Cubes per color: {cubes_per_color}")
    print(f"Total cubes: {3 * cubes_per_color}")
    print(f"Seed: {args.seed}")
    print(f"Video: {output_video}")
    print()

    cfg = MTCTCConfig(
        seed=args.seed,
        cubes_per_color=cubes_per_color,
    )

    env = MTCTCEnv(cfg, render=False)

    writer = None
    original_mj_step = mujoco.mj_step

    simulation_steps = 0
    frames_written = 0

    # Capture approximately one frame per simulation-time interval.
    timestep = float(env.model.opt.timestep)

    capture_interval = max(
        1,
        round(1.0 / (args.fps * timestep)),
    )

    next_capture_step = 0

    def capture_frame():
        nonlocal writer, frames_written

        frame = np.asarray(env.observe_rgb())

        if frame.dtype != np.uint8:
            frame = np.clip(frame, 0, 255).astype(np.uint8)

        if writer is None:
            writer = imageio.get_writer(
                str(output_video),
                fps=args.fps,
                codec="libx264",
                quality=8,
                macro_block_size=1,
            )

        writer.append_data(frame)
        frames_written += 1

    def recording_mj_step(model, data, *step_args, **step_kwargs):
        nonlocal simulation_steps
        nonlocal next_capture_step

        # Perform the original MuJoCo physics step.
        original_mj_step(
            model,
            data,
            *step_args,
            **step_kwargs,
        )

        # Record only this environment's simulation.
        if model is not env.model:
            return

        nstep = int(
            step_kwargs.get(
                "nstep",
                step_args[0] if step_args else 1,
            )
        )

        simulation_steps += nstep

        if simulation_steps >= next_capture_step:
            capture_frame()

            while next_capture_step <= simulation_steps:
                next_capture_step += capture_interval

    try:
        # -----------------------------------------------------
        # Reset
        # -----------------------------------------------------

        print("[1/4] Initializing environment...")

        env.reset(seed=args.seed)

        initial_state = env.oracle_state()

        # Capture the initial scene.
        capture_frame()

        # -----------------------------------------------------
        # Enable recording
        # -----------------------------------------------------

        print("[2/4] Starting camera recording...")

        next_capture_step = capture_interval

        # env.py uses the mujoco module's mj_step function.
        mujoco.mj_step = recording_mj_step

        # -----------------------------------------------------
        # Run the robot
        # -----------------------------------------------------

        print("[3/4] Robot is executing MTCTC...")
        print("Recording simulation frames.")
        print()

        agent = MTCTCAgent(env)

        agent_log = agent.run()

        # Capture the final scene.
        capture_frame()

        print()
        print("Episode finished.")

        # -----------------------------------------------------
        # Optional evaluation
        # -----------------------------------------------------

        try:
            from mtctc.evaluator import evaluate

            metrics = evaluate(
                env,
                initial_state,
                agent_log,
            )

            print()
            print("EVALUATION:")
            print(json.dumps(
                metrics,
                indent=2,
                default=str,
            ))

        except Exception as exc:
            print(
                "Evaluation was not available:",
                repr(exc),
            )

    finally:
        # Restore the original MuJoCo function.
        mujoco.mj_step = original_mj_step

        if writer is not None:
            writer.close()

        env.close()

    print()
    print("=" * 65)
    print("VISUALIZATION COMPLETE")
    print("=" * 65)
    print(f"Video: {output_video.resolve()}")
    print(f"Frames recorded: {frames_written}")
    print(f"Simulation steps: {simulation_steps}")


if __name__ == "__main__":
    main()
