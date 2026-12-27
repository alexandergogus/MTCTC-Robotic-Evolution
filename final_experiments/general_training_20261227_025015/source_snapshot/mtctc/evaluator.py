from __future__ import annotations

import math

import numpy as np

from .scene import COLOR_ORDER
from .planning import (
    nearest_table,
    tower_position_xy,
)


def _nearest_table(position, table_centers, table_half_size):
    """Return nearest table, distance to its centre, and table containment."""
    xy = np.asarray(position, dtype=float)[:2]

    centers = [
        np.asarray(center, dtype=float)[:2]
        for center in table_centers
    ]

    distances = [
        float(np.linalg.norm(xy - center))
        for center in centers
    ]

    table = int(np.argmin(distances))
    center = centers[table]

    half_x, half_y = table_half_size

    inside = (
        abs(float(xy[0] - center[0])) <= half_x
        and abs(float(xy[1] - center[1])) <= half_y
    )

    return table, distances[table], inside


def _upright_tilt(quaternion_wxyz):
    """Return the angle between a cube's local vertical and world vertical."""
    q = np.asarray(quaternion_wxyz, dtype=float)

    if q.shape != (4,) or not np.all(np.isfinite(q)):
        return 180.0

    norm = float(np.linalg.norm(q))

    if norm < 1e-10:
        return 180.0

    w, x, y, z = q / norm

    # Third column of the quaternion rotation matrix.
    local_z_world_z = 1.0 - 2.0 * (x * x + y * y)

    cosine = float(np.clip(local_z_world_z, -1.0, 1.0))

    return float(np.degrees(np.arccos(cosine)))


def _expected_assignment(initial_state, table_centers):
    """
    Independently calculate the correct destination for each color.

    This function is evaluator-only. Its result is never passed to the agent.
    """
    counts = np.zeros(
        (len(table_centers), len(COLOR_ORDER)),
        dtype=int,
    )

    for cube in initial_state:
        color = cube["color"]

        if color not in COLOR_ORDER:
            continue

        table = nearest_table(
            cube["position"],
            table_centers,
        )

        color_index = COLOR_ORDER.index(color)
        counts[table, color_index] += 1

    assignment = {
        color: int(np.argmax(counts[:, color_index]))
        for color_index, color in enumerate(COLOR_ORDER)
    }

    return assignment, counts


def _final_cube_quaternion(env, meta):
    """
    Read a cube quaternion from MuJoCo's evaluator-side state.

    A free joint stores:
        qpos[0:3] = position
        qpos[3:7] = quaternion (w, x, y, z)
    """
    qpos_address = int(meta["qpos"])

    return np.asarray(
        env.data.qpos[qpos_address + 3:qpos_address + 7],
        dtype=float,
    ).copy()


def _cube_linear_speed(env, meta):
    """Return the final translational speed of a free cube."""
    dof_address = int(meta["dof"])

    velocity = np.asarray(
        env.data.qvel[dof_address:dof_address + 3],
        dtype=float,
    )

    return float(np.linalg.norm(velocity))


def evaluate(
    env,
    initial_state,
    agent_log,
    settle_steps=None,
    xy_tolerance=0.045,
    z_tolerance=0.018,
    tilt_tolerance_deg=12.0,
    stability_tolerance=0.008,
    tower_spread_tolerance=0.045,
):
    """
    Independently evaluate one MTCTC episode.

    The correct color-to-table assignment is derived from initial_state,
    not from agent_log.

    Agent observations and actions remain RGB/API-only.
    Exact simulator state is used here exclusively for scoring.
    """
    cfg = env.cfg

    expected_assignment, initial_counts = _expected_assignment(
        initial_state,
        cfg.table_centers,
    )

    # The policy uses the format: {"red": 0, "green": 1, "blue": 2}.
    predicted_assignment = agent_log.get("assignment", {})

    normalized_prediction = {}

    for color in COLOR_ORDER:
        try:
            normalized_prediction[color] = int(
                predicted_assignment[color]
            )
        except (KeyError, TypeError, ValueError):
            normalized_prediction[color] = -1

    assignment_ok = (
        normalized_prediction == expected_assignment
    )

    # Read final state only inside the evaluator.
    final_state = env.oracle_state()
    cube_meta = env._cube_meta()

    expected_per_color = int(cfg.cubes_per_color)
    expected_total = expected_per_color * len(COLOR_ORDER)

    inventory_ok = len(final_state) == expected_total

    final_color_counts = {
        color: 0
        for color in COLOR_ORDER
    }

    for cube in final_state:
        color = cube["color"]

        if color in final_color_counts:
            final_color_counts[color] += 1

    color_complete = all(
        final_color_counts[color] == expected_per_color
        for color in COLOR_ORDER
    )

    placements = []

    max_xy_errors = {}
    stack_height_errors = {}
    tower_spreads = {}
    tower_center_errors = {}
    max_tilt_degrees = {}
    max_cube_speeds = {}
    tower_counts = {}

    all_cubes_on_correct_tables = True
    all_cubes_inside_tables = True

    horizontal_alignment_ok = True
    vertical_alignment_ok = True
    upright_ok = True
    stable = True

    # Preserve the order correspondence between oracle_state() and _cube_meta().
    meta_by_index = cube_meta

    for color in COLOR_ORDER:
        target_table = expected_assignment[color]

        target_xy = tower_position_xy(
            target_table,
            color,
            cfg.table_centers,
        )

        color_cubes = [
            (index, cube)
            for index, cube in enumerate(final_state)
            if cube["color"] == color
        ]

        tower_counts[color] = len(color_cubes)

        color_xy_errors = []
        color_z_errors = []
        color_tilts = []
        color_speeds = []
        final_positions = []

        for index, cube in color_cubes:
            position = np.asarray(
                cube["position"],
                dtype=float,
            )

            final_positions.append(position)

            actual_table, _, inside = _nearest_table(
                position,
                cfg.table_centers,
                cfg.table_half_size,
            )

            if actual_table != target_table:
                all_cubes_on_correct_tables = False

            if not inside:
                all_cubes_inside_tables = False

            xy_error = float(
                np.linalg.norm(position[:2] - target_xy)
            )

            color_xy_errors.append(xy_error)

            if xy_error > xy_tolerance:
                horizontal_alignment_ok = False

            meta = (
                meta_by_index[index]
                if index < len(meta_by_index)
                else None
            )

            if meta is not None:
                quaternion = _final_cube_quaternion(env, meta)
                tilt = _upright_tilt(quaternion)
                speed = _cube_linear_speed(env, meta)
            else:
                tilt = 180.0
                speed = float("inf")

            color_tilts.append(tilt)
            color_speeds.append(speed)

            if tilt > tilt_tolerance_deg:
                upright_ok = False

            if speed > stability_tolerance:
                stable = False

            placements.append({
                "color": color,
                "position": position.tolist(),
                "target_table": target_table,
                "actual_table": actual_table,
                "inside_table": inside,
                "xy_error": xy_error,
                "tilt_degrees": tilt,
                "linear_speed": speed,
            })

        # Evaluate tower spread and vertical order.
        if final_positions:
            positions_array = np.asarray(
                final_positions,
                dtype=float,
            )

            xy_distances = np.linalg.norm(
                positions_array[:, :2] - target_xy,
                axis=1,
            )

            spread = float(np.max(xy_distances))

            tower_spreads[color] = spread
            tower_center_errors[color] = float(
                np.linalg.norm(
                    np.mean(positions_array[:, :2], axis=0)
                    - target_xy
                )
            )

            if spread > tower_spread_tolerance:
                horizontal_alignment_ok = False

            # A tower is a vertical sequence of cube centres.
            # Sorting by Z avoids depending on object IDs.
            actual_z = np.sort(positions_array[:, 2])

            expected_z = np.asarray([
                cfg.table_top
                + cfg.cube_half
                + 2.0 * cfg.cube_half * level
                for level in range(len(actual_z))
            ])

            if len(actual_z) == expected_per_color:
                z_errors = np.abs(actual_z - expected_z)
                height_error = float(np.max(z_errors))

                if height_error > z_tolerance:
                    vertical_alignment_ok = False
            else:
                height_error = float("inf")
                vertical_alignment_ok = False

            stack_height_errors[color] = height_error

        else:
            tower_spreads[color] = float("inf")
            tower_center_errors[color] = float("inf")
            stack_height_errors[color] = float("inf")
            horizontal_alignment_ok = False
            vertical_alignment_ok = False

        max_xy_errors[color] = (
            max(color_xy_errors)
            if color_xy_errors
            else float("inf")
        )

        max_tilt_degrees[color] = (
            max(color_tilts)
            if color_tilts
            else float("inf")
        )

        max_cube_speeds[color] = (
            max(color_speeds)
            if color_speeds
            else float("inf")
        )

    correct_tables = (
        all_cubes_on_correct_tables
        and all_cubes_inside_tables
    )

    # The policy's own assignment is checked separately. It cannot
    # redefine the evaluator's expected destination.
    # Cubes are geometrically symmetric, so their orientation
    # does not affect task completion.
    success = all([
        inventory_ok,
        color_complete,
        assignment_ok,
        correct_tables,
        horizontal_alignment_ok,
        vertical_alignment_ok,
        stable,
    ])

    metrics = env.metrics()

    return {
        "success": bool(success),
        "inventory_ok": bool(inventory_ok),
        "color_complete": bool(color_complete),
        "assignment_ok": bool(assignment_ok),
        "correct_tables": bool(correct_tables),
        "horizontal_alignment_ok": bool(horizontal_alignment_ok),
        "vertical_alignment_ok": bool(vertical_alignment_ok),
        "upright_ok": bool(upright_ok),
        "stable": bool(stable),

        "expected_assignment": expected_assignment,
        "assignment": normalized_prediction,

        "initial_count_matrix": initial_counts.tolist(),
        "final_color_counts": final_color_counts,
        "tower_counts": tower_counts,

        "cube_count": len(final_state),
        "expected_cube_count": expected_total,

        "stack_height_errors": stack_height_errors,
        "max_xy_errors": max_xy_errors,
        "max_tilt_degrees": max_tilt_degrees,
        "tower_spreads": tower_spreads,
        "tower_center_errors": tower_center_errors,
        "max_cube_speeds": max_cube_speeds,

        "placements": placements,

        "agent_completed": int(agent_log.get("completed", 0)),
        "agent_attempted": int(agent_log.get("attempted", 0)),
        "agent_failures": agent_log.get("failures", []),

        "sim_steps": metrics.get("sim_steps"),
        "moves": metrics.get("moves"),
    }