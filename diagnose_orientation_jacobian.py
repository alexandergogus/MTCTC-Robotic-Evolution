
from __future__ import annotations

import numpy as np
import mujoco

from mtctc.config import MTCTCConfig
from mtctc.env import MTCTCEnv
from diagnose_seed7_post_grasp import load_diagnostic_inputs
from mujoco_env import (
    _quat_wxyz_to_matrix,
    _rotation_error_world,
)


EPSILON = 1e-6


def rotation_log_jacobian_inverse(error_vector):
    """
    Inverse right Jacobian of SO(3).

    The residual is:
        e = Log(R_target @ R_current.T)

    Its finite-difference derivative should be approximately:
        de/dq = -Jr_inverse(e) @ Jomega
    """
    theta = float(np.linalg.norm(error_vector))

    x, y, z = error_vector

    skew = np.array([
        [0.0, -z, y],
        [z, 0.0, -x],
        [-y, x, 0.0],
    ])

    if theta < 1e-7:
        return (
            np.eye(3)
            + 0.5 * skew
            + (1.0 / 12.0) * (skew @ skew)
        )

    coefficient = (
        1.0 / theta**2
        - (1.0 + np.cos(theta))
        / (2.0 * theta * np.sin(theta))
    )

    return (
        np.eye(3)
        + 0.5 * skew
        + coefficient * (skew @ skew)
    )


def main():
    print("Loading saved seed 7 diagnostic inputs...")

    (
        checkpoint,
        initial_qpos,
        target_position,
        target_orientation,
        source_yaw,
    ) = load_diagnostic_inputs()

    print("Saved checkpoint:", checkpoint.get("stage"))
    print("Saved object:", checkpoint.get("object_id"))
    print("Initial joint positions:", initial_qpos)
    print("Target position:", target_position)
    print("Source yaw:", source_yaw)

    env = MTCTCEnv(MTCTCConfig(cubes_per_color=2))

    try:
        # Only initialize the model. We do NOT need to reproduce the episode.
        env.reset(seed=7)

        model = env.model
        ik_data = env.ik_data
        ids = env.ids

        qpos_addresses = env.arm_qpos_adrs
        dof_addresses = env.arm_dof_adrs

        target_rotation = _quat_wxyz_to_matrix(
            target_orientation
        )

        def evaluate(q):
            q = np.asarray(q, dtype=float)

            for i, address in enumerate(qpos_addresses):
                ik_data.qpos[address] = q[i]

            for address in dof_addresses:
                ik_data.qvel[address] = 0.0

            mujoco.mj_forward(model, ik_data)

            current_rotation = (
                ik_data.site_xmat[ids.tcp_site]
                .reshape(3, 3)
                .copy()
            )

            current_position = (
                ik_data.site_xpos[ids.tcp_site].copy()
            )

            rotation_error = _rotation_error_world(
                target_rotation,
                current_rotation,
            )

            jacp = np.zeros((3, model.nv))
            jacr = np.zeros((3, model.nv))

            mujoco.mj_jacSite(
                model,
                ik_data,
                jacp,
                jacr,
                ids.tcp_site,
            )

            angular_jacobian = jacr[:, dof_addresses].copy()

            return (
                rotation_error,
                current_position,
                angular_jacobian,
            )

        error, position, jacobian = evaluate(initial_qpos)

        finite_difference = np.zeros((3, 7))

        for joint in range(7):
            q_plus = initial_qpos.copy()
            q_minus = initial_qpos.copy()

            q_plus[joint] += EPSILON
            q_minus[joint] -= EPSILON

            error_plus, _, _ = evaluate(q_plus)
            error_minus, _, _ = evaluate(q_minus)

            finite_difference[:, joint] = (
                error_plus - error_minus
            ) / (2.0 * EPSILON)

        # Restore the original configuration.
        error, position, jacobian = evaluate(initial_qpos)

        corrected_jacobian = (
            rotation_log_jacobian_inverse(error) @ jacobian
        )

        raw_error = np.linalg.norm(
            finite_difference + jacobian
        )

        corrected_error = np.linalg.norm(
            finite_difference + corrected_jacobian
        )

        denominator = max(
            np.linalg.norm(finite_difference),
            1e-12,
        )

        print("\n" + "=" * 65)
        print("ORIENTATION JACOBIAN DIAGNOSTIC")
        print("=" * 65)

        print("\nTCP position:", position)
        print(
            "TCP position error:",
            np.linalg.norm(target_position - position),
            "m",
        )

        print("\nOrientation residual:", error)
        print(
            "Orientation error:",
            np.rad2deg(np.linalg.norm(error)),
            "degrees",
        )

        print("\nFinite-difference residual Jacobian:")
        print(finite_difference)

        print("\nNegative geometric angular Jacobian:")
        print(-jacobian)

        print("\nNegative corrected angular Jacobian:")
        print(-corrected_jacobian)

        print("\nRaw Jacobian absolute discrepancy:", raw_error)
        print(
            "Corrected Jacobian absolute discrepancy:",
            corrected_error,
        )

        print(
            "Raw Jacobian relative discrepancy:",
            raw_error / denominator,
        )

        print(
            "Corrected Jacobian relative discrepancy:",
            corrected_error / denominator,
        )

        print("\n" + "=" * 65)

    finally:
        env.close()


if __name__ == "__main__":
    main()
