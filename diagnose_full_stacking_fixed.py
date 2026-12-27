from __future__ import annotations

import argparse
import importlib.util
import os
from typing import Any

import numpy as np

from mtctc.env import MTCTCEnv
from mtctc.planning import COLOR_TOWER_Y_OFFSETS
from mtctc.grasp_geometry import yaw_to_grasp_quaternion

from manipulation_safety import (
    cube_positions,
    snapshot_cubes,
    displacement_report,
    bilateral_contact_ok,
    lift_ok,
    placement_ok,
    stability_ok,
    print_displacement_report,
)


# ============================================================
# ROBOT PARAMETERS
# ============================================================

HAND_ORIENTATION = [
    0.0,
    0.7071067811865476,
    0.7071067811865476,
    0.0,
]

GRASP_Z_OFFSET = -0.0171
APPROACH_HEIGHT = 0.15
LIFT_HEIGHT = 0.18

MIN_TRANSIT_HEIGHT = 0.48
TRANSIT_CLEARANCE = 0.02
TRANSIT_RETRY_STEP = 0.015

MOVE_STEPS = 300
GRIPPER_STEPS = 150

GRASP_WAIT_STEPS = 150
RELEASE_WAIT_STEPS = 200
STABILITY_WAIT_STEPS = 200

MIN_LIFT_DISPLACEMENT = 0.05
MAX_HORIZONTAL_ERROR = 0.025
MAX_VERTICAL_ERROR = 0.015
MAX_STABILITY_DISPLACEMENT = 0.005
MAX_PREVIOUS_CUBE_DISPLACEMENT = 0.003

OBSTACLE_RADIUS = 0.055
COLOR_ORDER = ["red", "green", "blue"]

MIN_BILATERAL_CONTACT_FRAMES = 5
GRASP_RETRY_Z_OFFSETS = (0.0, 0.003, -0.003)

# Recovery tolerances.
RECOVERY_POSITION_TOLERANCE = 0.035
RECOVERY_VERTICAL_TOLERANCE = 0.025
RECOVERY_SETTLE_STEPS = 250


# ============================================================
# OPENEvolve HOOK
# ============================================================

_EVOLVED_POLICY = None

_EVOLVABLE_PARAMETER_BOUNDS = {
    "GRASP_Z_OFFSET": (-0.022, -0.012, "float"),
    "APPROACH_HEIGHT": (0.08, 0.16, "float"),
    "LIFT_HEIGHT": (0.12, 0.18, "float"),
    "MIN_TRANSIT_HEIGHT": (0.46, 0.55, "float"),
    "TRANSIT_CLEARANCE": (0.005, 0.04, "float"),
    "TRANSIT_RETRY_STEP": (0.01, 0.04, "float"),
    "MOVE_STEPS": (300, 600, "int"),
    "GRIPPER_STEPS": (150, 240, "int"),
    "GRASP_WAIT_STEPS": (50, 200, "int"),
    "RELEASE_WAIT_STEPS": (150, 350, "int"),
    "STABILITY_WAIT_STEPS": (150, 350, "int"),
}


def _load_evolved_policy():
    policy_path = os.environ.get("MTCTC_EVOLVED_POLICY")
    if not policy_path:
        return None

    policy_path = os.path.abspath(policy_path)
    spec = importlib.util.spec_from_file_location(
        "mtctc_evolved_manipulation_policy", policy_path
    )
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load evolved policy: {policy_path}")

    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    if not callable(getattr(module, "get_motion_parameters", None)):
        raise RuntimeError("Candidate must define get_motion_parameters().")
    if not callable(getattr(module, "choose_grasp_orientation", None)):
        raise RuntimeError("Candidate must define choose_grasp_orientation().")

    parameters = module.get_motion_parameters()
    if not isinstance(parameters, dict):
        raise TypeError("get_motion_parameters() must return a dictionary.")

    for name, value in parameters.items():
        if name not in _EVOLVABLE_PARAMETER_BOUNDS:
            raise ValueError(f"Parameter is not evolvable: {name}")

        low, high, kind = _EVOLVABLE_PARAMETER_BOUNDS[name]

        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise TypeError(f"{name} must be numeric.")

        value = float(value)

        if not low <= value <= high:
            raise ValueError(
                f"{name}={value} is outside allowed range [{low}, {high}]."
            )

        globals()[name] = int(round(value)) if kind == "int" else value

    print("[OpenEvolve] Loaded candidate:", policy_path)
    print("[OpenEvolve] Applied parameters:", parameters)

    return module


_EVOLVED_POLICY = _load_evolved_policy()


# ============================================================
# BASIC GEOMETRY
# ============================================================

def cube_position(env, meta):
    """Ground-truth cube position. Diagnostic/evaluator use only."""
    return np.asarray(
        env.data.xpos[int(meta["body"])],
        dtype=float,
    ).copy()


def get_initial_counts(env):
    counts = np.zeros(
        (len(env.cfg.table_centers), len(COLOR_ORDER)),
        dtype=int,
    )

    for state in env.cube_states:
        counts[
            int(state["table"]),
            COLOR_ORDER.index(state["color"]),
        ] += 1

    return counts


def get_assignments(counts):
    return {
        color: int(np.argmax(counts[:, color_index]))
        for color_index, color in enumerate(COLOR_ORDER)
    }


def get_target_xy(env, color, table):
    center = np.asarray(
        env.cfg.table_centers[table],
        dtype=float,
    )

    offset = np.asarray(
        [0.0, COLOR_TOWER_Y_OFFSETS[color]],
        dtype=float,
    )

    return center + offset


def get_target_center(env, color, table, level):
    xy = get_target_xy(env, color, table)

    z = (
        env.cfg.table_top
        + (2 * level + 1) * env.cfg.cube_half
    )

    return np.asarray(
        [xy[0], xy[1], z],
        dtype=float,
    )


def get_grasp_orientations(env, cube_index):
    yaw = float(env.cube_states[cube_index]["yaw"])
    orientations = []

    for k in range(4):
        q = yaw_to_grasp_quaternion(
            yaw + k * (np.pi / 2.0),
            HAND_ORIENTATION,
        )

        q = np.asarray(q, dtype=float)
        norm = float(np.linalg.norm(q))

        if norm > 1e-10:
            orientations.append((q / norm).tolist())

    return orientations, yaw


# ============================================================
# SAFETY SNAPSHOTS
# ============================================================

def snapshot_placed_cubes(env, metas, placed_levels):
    names = [
        metas[i]["name"]
        for i in placed_levels
    ]

    if not names:
        return {}

    return snapshot_cubes(env, names=names)


def _snapshot_position(snapshot, name):
    value = snapshot[name]

    if isinstance(value, dict):
        value = value.get("position", value.get("xyz"))

    return np.asarray(value, dtype=float).copy()


def check_protected_cubes(env, metas, previous_snapshot, stage):
    if not previous_snapshot:
        return True

    try:
        report = displacement_report(
            env,
            previous_snapshot,
            tolerance=MAX_PREVIOUS_CUBE_DISPLACEMENT,
        )

        print_displacement_report(report, stage)

    except Exception as exc:
        print(
            f"[SAFETY] Helper displacement report failed "
            f"at {stage}: {exc}"
        )

    safe = True

    for meta in metas:
        name = meta["name"]

        if name not in previous_snapshot:
            continue

        before = _snapshot_position(previous_snapshot, name)
        after = cube_position(env, meta)

        delta = float(np.linalg.norm(after - before))

        print(
            f"[PROTECTED CUBE] {name}: "
            f"displacement={delta:.5f} m"
        )

        if delta > MAX_PREVIOUS_CUBE_DISPLACEMENT:
            safe = False

            print(
                "  SAFETY FAILURE: an already placed cube "
                "was displaced."
            )

            print("  Before:", np.round(before, 5).tolist())
            print("  After: ", np.round(after, 5).tolist())

    return safe


def get_contact_report(env, cube_name):
    try:
        for item in env.cube_contact_diagnostics():
            if item.get("object_id") == cube_name:
                return dict(item)

    except Exception as exc:
        print(f"[CONTACT] Diagnostics unavailable: {exc}")

    return None


def contact_frame_count(report):
    if not report:
        return 0

    return int(report.get("both_contact_frames", 0))


def bilateral_contact_delta_ok(before_report, after_report):
    before_count = contact_frame_count(before_report)
    after_count = contact_frame_count(after_report)

    delta = max(0, after_count - before_count)

    delta_report = {
        "both_contact_frames": delta,

        "left_contact_frames": max(
            0,
            int((after_report or {}).get("left_contact_frames", 0))
            - int((before_report or {}).get("left_contact_frames", 0)),
        ),

        "right_contact_frames": max(
            0,
            int((after_report or {}).get("right_contact_frames", 0))
            - int((before_report or {}).get("right_contact_frames", 0)),
        ),

        "both_contacts_now": bool(
            (after_report or {}).get("both_contacts_now", False)
        ),
    }

    try:
        accepted = bilateral_contact_ok(
            delta_report,
            min_bilateral_frames=MIN_BILATERAL_CONTACT_FRAMES,
        )

    except Exception as exc:
        print(f"[CONTACT] bilateral_contact_ok failed: {exc}")

        accepted = (
            delta >= MIN_BILATERAL_CONTACT_FRAMES
        )

    print(
        f"[CONTACT] Bilateral frames during this attempt: "
        f"{delta}; required: {MIN_BILATERAL_CONTACT_FRAMES}; "
        f"accepted={accepted}"
    )

    return bool(accepted)


# ============================================================
# MOTION HELPERS
# ============================================================


def _get_latest_move_event(env):
    """Get the most recent move_ee event, if the environment exposes its trace."""
    trace = getattr(env, "_action_trace", None)

    if trace is None:
        diagnostics_method = getattr(env, "diagnostics", None)

        if callable(diagnostics_method):
            try:
                diagnostics = diagnostics_method()
                trace = diagnostics.get("action_trace", [])
            except Exception:
                trace = []

    if not trace:
        return None

    for event in reversed(trace):
        if event.get("action") == "move_ee":
            return event

    return None


def move_robot(env, position, description, orientation_wxyz):
    position = np.asarray(position, dtype=float)

    print(f"\n{description}")
    print("  TCP target:", np.round(position, 4).tolist())

    is_grasp_descent = "Descend to grasp position" in description

    # Diagnose the exact target from the robot's current joint configuration.
    # This does not step or move the real simulation.
    preflight = None

    if is_grasp_descent:
        print("\n  [DESCENT DIAGNOSTIC: BEFORE MOVEMENT]")

        preflight = diagnose_ik(
            env,
            position,
            orientation_wxyz,
        )

        print("  IK found:", preflight.get("ik_found"))
        print(
            "  IK position residual:",
            round(float(preflight.get("position_error", float("inf"))), 6),
            "m",
        )

        orientation_error = preflight.get("orientation_error_deg")

        if orientation_error is not None:
            print(
                "  IK orientation residual:",
                round(float(orientation_error), 4),
                "deg",
            )

        solution = preflight.get("solution_q")

        if solution is not None:
            print(
                "  IK solution joint values:",
                np.round(np.asarray(solution, dtype=float), 4).tolist(),
            )

    tcp_before = get_tcp_position(env)

    print(
        "  TCP before movement:",
        np.round(tcp_before, 5).tolist(),
    )

    result = env.move_ee(
        position,
        steps=MOVE_STEPS,
        orientation_wxyz=orientation_wxyz,
    )

    tcp_after = get_tcp_position(env)

    actual_position_error = float(
        np.linalg.norm(tcp_after - position)
    )

    print("  Movement result:", result)
    print(
        "  TCP after movement:",
        np.round(tcp_after, 5).tolist(),
    )
    print(
        f"  Actual TCP position error: "
        f"{actual_position_error:.6f} m"
    )

    if is_grasp_descent:
        print("\n  [DESCENT DIAGNOSTIC: AFTER MOVEMENT]")

        event = _get_latest_move_event(env)

        if event is None:
            print("  No move_ee action-trace event was available.")
        else:
            print(
                "  Recorded failure reason:",
                event.get("failure_reason", "not recorded"),
            )
            print(
                "  Recorded TCP error:",
                event.get("tcp_error"),
            )
            print(
                "  Recorded orientation error:",
                event.get("orientation_error_rad"),
                "rad",
            )
            print(
                "  Requested steps:",
                event.get("requested_steps"),
            )
            print(
                "  Executed steps:",
                event.get("executed_steps"),
            )

            samples = event.get("trajectory_samples", [])

            if samples:
                print("  Trajectory samples:")

                for sample in samples:
                    print(
                        "   ",
                        f"fraction={sample.get('fraction', 0.0):.3f}",
                        "TCP=",
                        np.round(
                            sample.get("tcp_position", []), 5
                        ).tolist(),
                        "cube=",
                        np.round(
                            sample.get("cube_position", []), 5
                        ).tolist(),
                    )

        print("\n  [DESCENT DIAGNOSTIC: INTERPRETATION]")

        if preflight is not None and not preflight.get("ik_found", False):
            print(
                "  RESULT: IK could not find a valid grasp endpoint "
                "from the current robot configuration."
            )

        elif result is False:
            if actual_position_error >= 0.04:
                print(
                    "  RESULT: Endpoint IK was available, but the "
                    "executed movement did not reach the target "
                    "within the 0.04 m tolerance."
                )
            else:
                print(
                    "  RESULT: Position reached the acceptance range, "
                    "but move_ee returned False. Check the recorded "
                    "orientation error and failure reason."
                )

        else:
            print(
                "  RESULT: The grasp descent reached its target."
            )

    return result is not False


def get_tcp_position(env):
    """Return the actual Cartesian position of the robot TCP."""
    tcp_site_id = env.tcp_site

    return np.asarray(
        env.data.site_xpos[tcp_site_id],
        dtype=float
    ).copy()


def move_cartesian_segmented(
    env,
    target,
    description,
    orientation_wxyz,
    max_segment_length=0.04,
):
    """
    Move to a Cartesian target through short intermediate waypoints.

    Each waypoint gets a fresh IK solution from the current robot
    configuration because move_ee() starts IK from live joint positions.
    """
    target = np.asarray(target, dtype=float)

    start = get_tcp_position(env)
    distance = float(np.linalg.norm(target - start))

    segment_count = max(
        1,
        int(np.ceil(distance / max_segment_length)),
    )

    print(f"\n{description}")
    print(f"  Start TCP:  {np.round(start, 4).tolist()}")
    print(f"  Target TCP: {np.round(target, 4).tolist()}")
    print(f"  Distance: {distance:.4f} m")
    print(f"  Segments: {segment_count}")

    for segment_index in range(1, segment_count + 1):
        fraction = segment_index / segment_count

        waypoint = (
            start + fraction * (target - start)
        )

        success = move_robot(
            env,
            waypoint,
            (
                f"{description}: "
                f"segment {segment_index}/{segment_count}"
            ),
            orientation_wxyz,
        )

        if not success:
            actual = get_tcp_position(env)

            print(
                f"[ROUTE] Segment {segment_index} failed. "
                f"Actual TCP: {np.round(actual, 4).tolist()}"
            )

            return False

    final_position = get_tcp_position(env)
    final_error = float(
        np.linalg.norm(final_position - target)
    )

    print(f"[ROUTE] Final TCP error: {final_error:.5f} m")

    return final_error < 0.04


def move_horizontal_transit(
    env,
    destination,
    orientation_wxyz,
):
    """
    Try several Cartesian routes at the selected transit height.

    Routes:
      1. Direct segmented transfer.
      2. X first, then Y.
      3. Y first, then X.

    Every route starts from the robot's actual current TCP position.
    """
    destination = np.asarray(destination, dtype=float)

    print("\n" + "=" * 65)
    print("ADAPTIVE CARTESIAN HORIZONTAL TRANSIT")
    print("=" * 65)

    route_names = [
        "Direct segmented route",
        "X-first route",
        "Y-first route",
    ]

    for route_index, route_name in enumerate(route_names):
        current = get_tcp_position(env)

        # Keep all intermediate waypoints at the current transit height.
        height = float(destination[2])

        if route_index == 0:
            waypoints = [destination.copy()]

        elif route_index == 1:
            x_first = np.asarray(
                [destination[0], current[1], height],
                dtype=float,
            )
            waypoints = [x_first, destination.copy()]

        else:
            y_first = np.asarray(
                [current[0], destination[1], height],
                dtype=float,
            )
            waypoints = [y_first, destination.copy()]

        print(f"\n[ROUTE {route_index + 1}/3] {route_name}")

        route_success = True

        for waypoint_index, waypoint in enumerate(waypoints):
            current = get_tcp_position(env)

            if np.linalg.norm(current - waypoint) < 0.005:
                continue

            success = move_cartesian_segmented(
                env,
                waypoint,
                (
                    f"{route_name}: "
                    f"waypoint {waypoint_index + 1}/{len(waypoints)}"
                ),
                orientation_wxyz,
            )

            if not success:
                route_success = False
                break

        if route_success:
            actual = get_tcp_position(env)
            error = float(
                np.linalg.norm(actual - destination)
            )

            print(
                f"[ROUTE] Final destination error: {error:.5f} m"
            )

            if error < 0.04:
                print(f"[ROUTE] SUCCESS: {route_name}")
                return True

        print(f"[ROUTE] Failed: {route_name}")

    print("\n[ROUTE] All Cartesian transit routes failed.")
    return False


def get_transit_height(lift_position, target_center):
    target_approach_z = (
        target_center[2]
        + GRASP_Z_OFFSET
        + APPROACH_HEIGHT
    )

    return max(
        MIN_TRANSIT_HEIGHT,
        lift_position[2] + TRANSIT_CLEARANCE,
        target_approach_z + TRANSIT_CLEARANCE,
    )


def get_transit_height_candidates(
    preferred_height,
    lift_position,
    target_center,
):
    target_approach_z = (
        target_center[2]
        + GRASP_Z_OFFSET
        + APPROACH_HEIGHT
    )

    lower_bound = max(
        lift_position[2] + 0.005,
        target_approach_z + 0.005,
    )

    heights = []
    height = preferred_height

    while height > lower_bound + 1e-8:
        heights.append(float(height))
        height -= TRANSIT_RETRY_STEP

    heights.append(float(lower_bound))

    unique = []

    for value in heights:
        if not any(
            abs(value - old) < 1e-5
            for old in unique
        ):
            unique.append(value)

    return unique


def diagnose_ik(env, position, orientation):
    try:
        return env._base.diagnose_ik(
            env,
            np.asarray(position, dtype=float),
            orientation_wxyz=orientation,
        )

    except Exception as exc:
        print(f"[IK] Diagnostic failed: {exc}")

        return {
            "ik_found": False,
            "position_error": float("inf"),
            "orientation_error_deg": float("inf"),
        }



# ============================================================
# COLLISION-AWARE PICKUP SCHEDULER
# ============================================================

# Initial heuristic parameters.
# These are intentionally exposed so OpenEvolve can optimize them later.
SCHEDULER_NEARBY_RADIUS = 0.13
SCHEDULER_TARGET_RADIUS = 0.12

SCHEDULER_TRANSPORT_WEIGHT = 0.35
SCHEDULER_SOURCE_CLEARANCE_WEIGHT = 0.60
SCHEDULER_TARGET_CLEARANCE_WEIGHT = 0.45

SCHEDULER_NEARBY_OBJECT_PENALTY = 0.025
SCHEDULER_TARGET_BLOCKER_PENALTY = 0.020


def get_scheduler_tcp_position(env):
    """Read the actual TCP position for this oracle-assisted diagnostic."""
    return np.asarray(
        env.data.site_xpos[env.tcp_site],
        dtype=float,
    ).copy()


def calculate_pick_candidate_score(
    env,
    metas,
    candidate_index,
    remaining_indices,
    target_xy,
):
    """
    Estimate the cost and collision risk of picking one cube.

    Lower score is better.

    This is an oracle-assisted geometric heuristic, not a
    collision-free motion planner.
    """

    candidate_meta = metas[candidate_index]

    source_position = cube_position(
        env,
        candidate_meta,
    )

    target_xy = np.asarray(target_xy, dtype=float)

    tcp_position = get_scheduler_tcp_position(env)

    # Robot-to-cube travel distance.
    robot_distance = float(
        np.linalg.norm(
            tcp_position[:2] - source_position[:2]
        )
    )

    # Cube-to-destination travel distance.
    transport_distance = float(
        np.linalg.norm(
            source_position[:2] - target_xy
        )
    )

    # Measure how much free space surrounds the source cube.
    source_clearances = []

    for other_index, other_meta in enumerate(metas):

        if other_index == candidate_index:
            continue

        other_position = cube_position(
            env,
            other_meta,
        )

        distance = float(
            np.linalg.norm(
                source_position[:2] - other_position[:2]
            )
        )

        source_clearances.append(distance)

    if source_clearances:
        minimum_source_clearance = min(source_clearances)

        nearby_objects = sum(
            distance < SCHEDULER_NEARBY_RADIUS
            for distance in source_clearances
        )
    else:
        minimum_source_clearance = float("inf")
        nearby_objects = 0

    # Measure whether the destination area is crowded.
    target_clearances = []

    for other_index, other_meta in enumerate(metas):

        if other_index == candidate_index:
            continue

        other_position = cube_position(
            env,
            other_meta,
        )

        distance = float(
            np.linalg.norm(
                target_xy - other_position[:2]
            )
        )

        target_clearances.append(distance)

    if target_clearances:
        minimum_target_clearance = min(target_clearances)

        target_blockers = sum(
            distance < SCHEDULER_TARGET_RADIUS
            for distance in target_clearances
        )
    else:
        minimum_target_clearance = float("inf")
        target_blockers = 0

    # Penalize insufficient clearance around the source.
    source_clearance_penalty = max(
        0.0,
        SCHEDULER_NEARBY_RADIUS - minimum_source_clearance,
    )

    # Penalize insufficient clearance around the destination.
    target_clearance_penalty = max(
        0.0,
        SCHEDULER_TARGET_RADIUS - minimum_target_clearance,
    )

    score = (
        robot_distance
        + SCHEDULER_TRANSPORT_WEIGHT * transport_distance
        + SCHEDULER_SOURCE_CLEARANCE_WEIGHT
        * source_clearance_penalty
        + SCHEDULER_TARGET_CLEARANCE_WEIGHT
        * target_clearance_penalty
        + SCHEDULER_NEARBY_OBJECT_PENALTY * nearby_objects
        + SCHEDULER_TARGET_BLOCKER_PENALTY * target_blockers
    )

    return {
        "index": candidate_index,
        "name": candidate_meta.get(
            "name",
            f"cube_{candidate_index}",
        ),
        "color": candidate_meta["color"],
        "score": float(score),
        "robot_distance": robot_distance,
        "transport_distance": transport_distance,
        "minimum_source_clearance": minimum_source_clearance,
        "nearby_objects": int(nearby_objects),
        "minimum_target_clearance": minimum_target_clearance,
        "target_blockers": int(target_blockers),
    }


def rank_color_candidates(
    env,
    metas,
    remaining_indices,
    color,
    target_xy,
):
    """Rank the remaining cubes of one color."""

    candidates = [
        index
        for index in sorted(remaining_indices)
        if metas[index]["color"] == color
    ]

    scored_candidates = [
        calculate_pick_candidate_score(
            env=env,
            metas=metas,
            candidate_index=index,
            remaining_indices=remaining_indices,
            target_xy=target_xy,
        )
        for index in candidates
    ]

    scored_candidates.sort(
        key=lambda item: (
            item["score"],
            item["robot_distance"],
            item["index"],
        )
    )

    return scored_candidates


def choose_next_color(
    env,
    metas,
    remaining_indices,
    assignments,
):
    """
    Select the color whose best available cube has the lowest
    estimated manipulation cost and collision risk.
    """

    color_candidates = []

    for color in COLOR_ORDER:

        target_indices = [
            index
            for index in remaining_indices
            if metas[index]["color"] == color
        ]

        if not target_indices:
            continue

        target_table = assignments[color]

        target_xy = get_target_xy(
            env,
            color,
            target_table,
        )

        ranked = rank_color_candidates(
            env,
            metas,
            remaining_indices,
            color,
            target_xy,
        )

        if not ranked:
            continue

        best = ranked[0]

        color_candidates.append({
            "color": color,
            "target_table": target_table,
            "target_xy": target_xy,
            "best_candidate": best,
            "score": best["score"],
        })

    if not color_candidates:
        return None

    color_candidates.sort(
        key=lambda item: (
            item["score"],
            COLOR_ORDER.index(item["color"]),
        )
    )

    print("\n" + "=" * 70)
    print("COLLISION-AWARE PICKUP SCHEDULER")
    print("=" * 70)

    for item in color_candidates:

        best = item["best_candidate"]

        print(
            f"\n{item['color'].upper()} tower "
            f"(table {item['target_table']}):"
        )

        print(
            f"  Best cube: {best['name']}"
        )

        print(
            f"  Total estimated cost: {best['score']:.4f}"
        )

        print(
            f"  Robot-to-cube distance: "
            f"{best['robot_distance']:.4f} m"
        )

        print(
            f"  Cube-to-tower distance: "
            f"{best['transport_distance']:.4f} m"
        )

        print(
            f"  Nearest source obstacle: "
            f"{best['minimum_source_clearance']:.4f} m"
        )

        print(
            f"  Nearby source objects: "
            f"{best['nearby_objects']}"
        )

        print(
            f"  Objects near destination: "
            f"{best['target_blockers']}"
        )

    selected = color_candidates[0]

    print(
        f"\nSELECTED COLOR: "
        f"{selected['color'].upper()}"
    )

    print(
        f"SELECTED CUBE: "
        f"{selected['best_candidate']['name']}"
    )

    return selected["color"]


def choose_source_cube(
    env,
    metas,
    remaining_indices,
    color,
    target_xy,
):
    """
    Select the best currently available cube of the chosen color.

    The decision is recalculated after every successful placement.
    """

    ranked = rank_color_candidates(
        env,
        metas,
        remaining_indices,
        color,
        target_xy,
    )

    if not ranked:
        return None

    print("\nCandidate ranking:")

    for rank, item in enumerate(ranked, start=1):

        print(
            f"  {rank}. {item['name']}: "
            f"score={item['score']:.4f}, "
            f"robot_distance={item['robot_distance']:.3f} m, "
            f"source_clearance="
            f"{item['minimum_source_clearance']:.3f} m, "
            f"nearby={item['nearby_objects']}"
        )

    selected = ranked[0]

    print(
        f"\nSelected source cube: {selected['name']}"
    )

    return selected["index"]


# ============================================================
# TRANSIT PREFLIGHT AND ORIENTATION SELECTION
# ============================================================

def preflight_transit_candidates(
    env,
    lift_position,
    target_center,
    grasp_orientations,
):
    """
    Test all orientation/height combinations before grasping.

    The diagnostic IK checks are performed without changing the robot pose.
    They are a reachability preflight, not a guarantee of collision-free
    execution.
    """
    preferred = get_transit_height(
        lift_position,
        target_center,
    )

    heights = get_transit_height_candidates(
        preferred,
        lift_position,
        target_center,
    )

    print("\n[TRANSIT PREFLIGHT]")
    print("Candidate heights:", [round(h, 4) for h in heights])

    feasible = []

    for orientation_index, orientation in enumerate(
        grasp_orientations
    ):
        for height in heights:
            destination = np.asarray(
                [
                    target_center[0],
                    target_center[1],
                    height,
                ],
                dtype=float,
            )

            result = diagnose_ik(
                env,
                destination,
                orientation,
            )

            found = bool(result.get("ik_found", False))
            error = float(
                result.get("position_error", float("inf"))
            )

            print(
                f"  Orientation {orientation_index + 1}, "
                f"height={height:.4f}: "
                f"IK={found}, error={error:.5f} m"
            )

            if found:
                feasible.append({
                    "orientation_index": orientation_index,
                    "orientation": orientation,
                    "height": float(height),
                    "position_error": error,
                })

    return feasible


def select_grasp_orientation(
    env,
    source_approach,
    lift_position,
    target_center,
    grasp_orientations,
):
    print("\n[ORIENTATION SELECTION: FULL ENDPOINT PREFLIGHT]")

    source_results = []

    for index, orientation in enumerate(grasp_orientations):
        result = diagnose_ik(
            env,
            source_approach,
            orientation,
        )

        source_results.append(result)

        print(
            f"  Candidate {index + 1}: "
            f"source IK={bool(result.get('ik_found', False))}, "
            f"error={float(result.get('position_error', float('inf'))):.5f} m"
        )

    transit_results = preflight_transit_candidates(
        env,
        lift_position,
        target_center,
        grasp_orientations,
    )

    feasible_indices = {
        item["orientation_index"]
        for item in transit_results
    }

    feasible_indices = [
        i for i, result in enumerate(source_results)
        if bool(result.get("ik_found", False))
        and i in feasible_indices
    ]

    if not feasible_indices:
        print("ERROR: No orientation has feasible source and transit IK.")
        return None, None

    # Select an orientation that has at least one transit height.
    if _EVOLVED_POLICY is None:
        selected = min(
            feasible_indices,
            key=lambda i: (
                float(source_results[i]["position_error"])
                + min(
                    item["position_error"]
                    for item in transit_results
                    if item["orientation_index"] == i
                )
            ),
        )

    else:
        destination_errors = []

        for i in range(len(grasp_orientations)):
            matching = [
                item["position_error"]
                for item in transit_results
                if item["orientation_index"] == i
            ]

            destination_errors.append(
                min(matching) if matching else float("inf")
            )

        def orientation_error(result):
            value = result.get("orientation_error_deg")

            return (
                180.0
                if value is None
                else float(value)
            )

        selected = _EVOLVED_POLICY.choose_grasp_orientation(
            source_found=[
                bool(x.get("ik_found", False))
                for x in source_results
            ],

            destination_found=[
                np.isfinite(x)
                for x in destination_errors
            ],

            source_position_errors=[
                float(x.get("position_error", float("inf")))
                for x in source_results
            ],

            destination_position_errors=destination_errors,

            source_orientation_errors=[
                orientation_error(x)
                for x in source_results
            ],

            destination_orientation_errors=[
                0.0 if np.isfinite(x) else 180.0
                for x in destination_errors
            ],
        )

        if (
            isinstance(selected, bool)
            or not isinstance(selected, int)
            or selected not in feasible_indices
        ):
            print("[OpenEvolve] Invalid or infeasible orientation:", repr(selected))
            return None, None

    matching_heights = [
        item for item in transit_results
        if item["orientation_index"] == selected
    ]

    selected_transit = min(
        matching_heights,
        key=lambda item: (
            item["position_error"],
            abs(item["height"] - MIN_TRANSIT_HEIGHT),
        ),
    )

    print(
        f"\nSelected orientation: {selected + 1}/"
        f"{len(grasp_orientations)}"
    )

    print(
        f"Preflight transit height: "
        f"{selected_transit['height']:.4f} m"
    )

    if _EVOLVED_POLICY is not None:
        print("[OpenEvolve] Evolved orientation policy used.")

    return (
        grasp_orientations[selected],
        selected_transit["height"],
    )


# ============================================================
# ADAPTIVE TRANSIT ROUTING
# ============================================================

def raise_to_reachable_transit_height(
    env,
    lift_position,
    target_center,
    grasp_orientation,
    preferred_height=None,
):
    if preferred_height is None:
        preferred_height = get_transit_height(
            lift_position,
            target_center,
        )

    heights = get_transit_height_candidates(
        preferred_height,
        lift_position,
        target_center,
    )

    print(f"\nPreferred transit height: {preferred_height:.4f} m")
    print("Candidates:", [round(x, 4) for x in heights])

    # Route A: vertical raise.
    for height in heights:
        position = np.asarray(
            lift_position,
            dtype=float,
        ).copy()

        position[2] = height

        if move_robot(
            env,
            position,
            f"Vertical raise to {height:.4f} m",
            grasp_orientation,
        ):
            return float(height)

    # Route B: move inward before raising.
    for offset in (0.03, 0.06, 0.09):
        inward = np.asarray(
            lift_position,
            dtype=float,
        ).copy()

        inward[0] -= offset

        if not move_robot(
            env,
            inward,
            f"Move inward by {offset:.2f} m",
            grasp_orientation,
        ):
            continue

        for height in heights:
            raised = inward.copy()
            raised[2] = height

            if move_robot(
                env,
                raised,
                f"Raise after inward move to {height:.4f} m",
                grasp_orientation,
            ):
                return float(height)

    return None


# ============================================================
# SAFE RECOVERY
# ============================================================

def recover_cube_to_source(
    env,
    meta,
    initial_position,
    grasp_orientation,
):
    """
    Best-effort recovery after a verified grasp.

    The cube is returned to its original XY and approximate original Z.
    This routine does not declare recovery successful merely because
    movement commands returned True: it checks the physical cube pose.
    """
    print("\n" + "!" * 70)
    print("ATTEMPTING SAFE SOURCE RECOVERY")
    print("!" * 70)

    current = cube_position(env, meta)

    print("Current cube:", np.round(current, 5).tolist())
    print("Original cube:", np.round(initial_position, 5).tolist())

    # First raise slightly if the cube is very close to the table.
    safe_height = max(
        current[2] + 0.04,
        initial_position[2] + 0.12,
    )

    safe_pose = current.copy()
    safe_pose[2] = safe_height

    move_robot(
        env,
        safe_pose,
        "Recovery: establish safe height",
        grasp_orientation,
    )

    # Move above the original source.
    source_approach = np.asarray(
        [
            initial_position[0],
            initial_position[1],
            max(
                initial_position[2] + APPROACH_HEIGHT,
                safe_height,
            ),
        ],
        dtype=float,
    )

    if not move_robot(
        env,
        source_approach,
        "Recovery: move above original source",
        grasp_orientation,
    ):
        print("[RECOVERY] Could not reach source approach.")
        return False

    source_lower = np.asarray(
        [
            initial_position[0],
            initial_position[1],
            initial_position[2] + GRASP_Z_OFFSET,
        ],
        dtype=float,
    )

    if not move_robot(
        env,
        source_lower,
        "Recovery: lower cube to original source",
        grasp_orientation,
    ):
        print("[RECOVERY] Could not lower cube to source.")
        return False

    env.set_gripper(True, steps=GRIPPER_STEPS)
    env.wait(RECOVERY_SETTLE_STEPS)

    recovered = cube_position(env, meta)

    xy_error = float(
        np.linalg.norm(
            recovered[:2] - initial_position[:2]
        )
    )

    z_error = abs(
        float(recovered[2] - initial_position[2])
    )

    print("[RECOVERY] Final cube:", np.round(recovered, 5).tolist())
    print(f"[RECOVERY] XY error: {xy_error:.5f} m")
    print(f"[RECOVERY] Z error: {z_error:.5f} m")

    success = (
        xy_error <= RECOVERY_POSITION_TOLERANCE
        and z_error <= RECOVERY_VERTICAL_TOLERANCE
    )

    if success:
        print("[RECOVERY] Cube returned to source successfully.")
    else:
        print("[RECOVERY] Recovery could not be verified.")

    return bool(success)


# ============================================================
# ROBUST GRASP AND LIFT VERIFICATION
# ============================================================

def attempt_grasp_and_lift(
    env,
    meta,
    initial_position,
    source_approach,
    grasp_position,
    lift_position,
    grasp_orientation,
    previous_snapshot,
    metas,
):
    name = meta["name"]

    for attempt, z_adjustment in enumerate(
        GRASP_RETRY_Z_OFFSETS,
        start=1,
    ):
        print("\n" + "-" * 60)
        print(
            f"GRASP ATTEMPT {attempt}/"
            f"{len(GRASP_RETRY_Z_OFFSETS)}"
        )
        print(
            f"Additional grasp Z adjustment: "
            f"{z_adjustment:+.4f} m"
        )
        print("-" * 60)

        env.set_gripper(True, steps=GRIPPER_STEPS)
        env.wait(30)

        approach = source_approach.copy()
        grasp = grasp_position.copy()
        lift = lift_position.copy()

        approach[2] += z_adjustment
        grasp[2] += z_adjustment
        lift[2] += z_adjustment

        if not move_robot(
            env,
            approach,
            "Move to source approach",
            grasp_orientation,
        ):
            continue

        if not move_robot(
            env,
            grasp,
            "Descend to grasp position",
            grasp_orientation,
        ):
            continue

        before_contact = get_contact_report(
            env,
            name,
        )

        env.set_gripper(False, steps=GRIPPER_STEPS)
        env.wait(GRASP_WAIT_STEPS)

        after_contact = get_contact_report(
            env,
            name,
        )

        contact_ok = bilateral_contact_delta_ok(
            before_contact,
            after_contact,
        )

        if not contact_ok:
            print(
                "Grasp attempt rejected: "
                "insufficient bilateral contact."
            )

            env.set_gripper(True, steps=GRIPPER_STEPS)
            env.wait(50)
            continue

        if not move_robot(
            env,
            lift,
            "Lift cube for grasp verification",
            grasp_orientation,
        ):
            print("Grasp attempt rejected: lift movement failed.")

            env.set_gripper(True, steps=GRIPPER_STEPS)
            env.wait(50)
            continue

        after_lift = cube_position(env, meta)

        try:
            measured_lift_ok = lift_ok(
                initial_position,
                after_lift,
                min_vertical_lift=MIN_LIFT_DISPLACEMENT,
                max_horizontal_drift=0.05,
            )

        except Exception as exc:
            print(f"[SAFETY] lift_ok helper failed: {exc}")

            measured_lift_ok = (
                after_lift[2] - initial_position[2]
                >= MIN_LIFT_DISPLACEMENT
            )

        measured_lift = float(
            after_lift[2] - initial_position[2]
        )

        print(
            "Cube after lift:",
            np.round(after_lift, 5).tolist(),
        )

        print(
            f"Measured vertical lift: {measured_lift:.5f} m"
        )

        if not measured_lift_ok:
            print(
                "Grasp attempt rejected: "
                "cube did not follow the gripper."
            )

            env.set_gripper(True, steps=GRIPPER_STEPS)
            env.wait(50)
            continue

        if not check_protected_cubes(
            env,
            metas,
            previous_snapshot,
            "AFTER VERIFIED LIFT",
        ):
            print(
                "Stopping: a previously placed cube was disturbed."
            )

            return None, None

        return lift, after_lift

    print(f"All grasp attempts failed for {name}.")

    return None, None


# ============================================================
# PICK, TRANSPORT, PLACE
# ============================================================

def manipulate_cube(
    env,
    meta,
    target_center,
    level,
    grasp_orientations,
    cube_yaw,
    metas,
    placed_levels,
    previous_snapshot,
):
    name = meta["name"]

    print("\n" + "=" * 70)
    print(f"OBJECT: {name}")
    print(f"TOWER LEVEL: {level + 1}")
    print("=" * 70)

    initial_position = cube_position(env, meta)

    print(
        "Initial cube position:",
        np.round(initial_position, 5).tolist(),
    )

    print(
        f"Diagnostic yaw: {cube_yaw:.5f} rad "
        f"({np.degrees(cube_yaw):.2f} deg)"
    )

    grasp_position = initial_position.copy()
    grasp_position[2] += GRASP_Z_OFFSET

    source_approach = grasp_position.copy()
    source_approach[2] += APPROACH_HEIGHT

    lift_position = grasp_position.copy()
    lift_position[2] += LIFT_HEIGHT

    placement_position = target_center.copy()
    placement_position[2] += GRASP_Z_OFFSET

    placement_approach = placement_position.copy()
    placement_approach[2] += APPROACH_HEIGHT

    # Crucially, transit height is now selected from the full set of
    # preflighted candidate heights before the robot grasps the cube.
    grasp_orientation, planned_transit_height = (
        select_grasp_orientation(
            env,
            source_approach,
            lift_position,
            target_center,
            grasp_orientations,
        )
    )

    if grasp_orientation is None:
        return False

    verified_lift_position, actual_cube_after_lift = (
        attempt_grasp_and_lift(
            env=env,
            meta=meta,
            initial_position=initial_position,
            source_approach=source_approach,
            grasp_position=grasp_position,
            lift_position=lift_position,
            grasp_orientation=grasp_orientation,
            previous_snapshot=previous_snapshot,
            metas=metas,
        )
    )

    if verified_lift_position is None:
        return False

    # The actual cube position is used for the physical lift height.
    # The commanded TCP lift position is used for the robot path.
    # Read the actual TCP position after the verified lift.
    # Do not assume that the commanded endpoint equals the achieved pose.
    actual_lift_tcp = get_tcp_position(env)

    print(
        "[LIFT] Actual TCP position:",
        np.round(actual_lift_tcp, 5).tolist(),
    )

    print(
        "[LIFT] Actual cube position:",
        np.round(actual_cube_after_lift, 5).tolist(),
    )

    # The planned height must also provide clearance above the measured cube.
    minimum_safe_tcp_height = (
            actual_cube_after_lift[2]
            + GRASP_Z_OFFSET
            + TRANSIT_CLEARANCE
    )

    preferred = max(
        planned_transit_height,
        actual_lift_tcp[2] + TRANSIT_CLEARANCE,
        minimum_safe_tcp_height,
    )

    # Keep the preflight-selected height if it is still safely above
    # the measured cube and destination approach.
    preferred = max(
        planned_transit_height,
        actual_lift_tcp[2] + TRANSIT_CLEARANCE,
    )

    transit_height = raise_to_reachable_transit_height(
        env,
        actual_lift_tcp,
        target_center,
        grasp_orientation,
        preferred_height=preferred,
    )

    if transit_height is None:
        print("FAILED: no reachable transit height.")

        recover_cube_to_source(
            env,
            meta,
            initial_position,
            grasp_orientation,
        )

        return False

    if not check_protected_cubes(
        env,
        metas,
        previous_snapshot,
        "AFTER TRANSIT RAISE",
    ):
        recover_cube_to_source(
            env,
            meta,
            initial_position,
            grasp_orientation,
        )

        return False

    destination_transit = np.asarray(
        [
            target_center[0],
            target_center[1],
            transit_height,
        ],
        dtype=float,
    )

    # Recheck IK at the actual endpoint. If it fails, try other
    # preflighted heights before giving up.
    endpoint_ok = False

    for height in get_transit_height_candidates(
        transit_height,
        verified_lift_position,
        target_center,
    ):
        candidate_endpoint = np.asarray(
            [
                target_center[0],
                target_center[1],
                height,
            ],
            dtype=float,
        )

        result = diagnose_ik(
            env,
            candidate_endpoint,
            grasp_orientation,
        )

        if bool(result.get("ik_found", False)):
            destination_transit = candidate_endpoint
            transit_height = float(height)
            endpoint_ok = True
            break

    if not endpoint_ok:
        print(
            "FAILED: no preflighted transit endpoint "
            "is reachable from the current robot state."
        )

        recover_cube_to_source(
            env,
            meta,
            initial_position,
            grasp_orientation,
        )

        return False

    if not move_horizontal_transit(
            env,
            destination_transit,
            grasp_orientation,
    ):
        print("Transport movement failed after all route attempts.")

        recover_cube_to_source(
            env,
            meta,
            initial_position,
            grasp_orientation,
        )

        return False

    if not check_protected_cubes(
        env,
        metas,
        previous_snapshot,
        "AFTER HORIZONTAL TRANSPORT",
    ):
        recover_cube_to_source(
            env,
            meta,
            initial_position,
            grasp_orientation,
        )

        return False

    transported_position = cube_position(env, meta)

    transport_error = float(
        np.linalg.norm(
            transported_position[:2] - target_center[:2]
        )
    )

    print(
        "Cube after transport:",
        np.round(transported_position, 5).tolist(),
    )

    print(
        f"Horizontal transport error: {transport_error:.5f} m"
    )

    if not move_robot(
        env,
        placement_approach,
        "Descend to tower approach position",
        grasp_orientation,
    ):
        print("Could not reach placement approach.")

        recover_cube_to_source(
            env,
            meta,
            initial_position,
            grasp_orientation,
        )

        return False

    if not check_protected_cubes(
        env,
        metas,
        previous_snapshot,
        "AFTER DESCENT TO TOWER",
    ):
        recover_cube_to_source(
            env,
            meta,
            initial_position,
            grasp_orientation,
        )

        return False

    if not move_robot(
        env,
        placement_position,
        "Lower cube onto tower",
        grasp_orientation,
    ):
        print("Could not reach placement position.")

        recover_cube_to_source(
            env,
            meta,
            initial_position,
            grasp_orientation,
        )

        return False

    if not check_protected_cubes(
        env,
        metas,
        previous_snapshot,
        "AFTER LOWERING",
    ):
        recover_cube_to_source(
            env,
            meta,
            initial_position,
            grasp_orientation,
        )

        return False

    env.set_gripper(True, steps=GRIPPER_STEPS)
    env.wait(RELEASE_WAIT_STEPS)

    released_position = cube_position(env, meta).copy()

    print(
        "Position immediately after release:",
        np.round(released_position, 5).tolist(),
    )

    retreat_position = placement_position.copy()
    retreat_position[2] += APPROACH_HEIGHT

    retreat_ok = move_robot(
        env,
        retreat_position,
        "Retreat vertically from tower",
        grasp_orientation,
    )

    if not retreat_ok:
        print("WARNING: retreat movement returned False.")

    env.wait(STABILITY_WAIT_STEPS)

    stable_position = cube_position(env, meta).copy()

    try:
        placed_ok = placement_ok(
            stable_position,
            target_center,
            xy_tolerance=MAX_HORIZONTAL_ERROR,
            z_tolerance=MAX_VERTICAL_ERROR,
        )

    except Exception as exc:
        print(f"[SAFETY] placement_ok helper failed: {exc}")

        xy = float(
            np.linalg.norm(
                stable_position[:2] - target_center[:2]
            )
        )

        z = abs(
            float(stable_position[2] - target_center[2])
        )

        placed_ok = (
            xy <= MAX_HORIZONTAL_ERROR
            and z <= MAX_VERTICAL_ERROR
        )

    try:
        settled_ok = stability_ok(
            released_position,
            stable_position,
            max_displacement=MAX_STABILITY_DISPLACEMENT,
        )

    except Exception as exc:
        print(f"[SAFETY] stability_ok helper failed: {exc}")

        settled_ok = (
            np.linalg.norm(
                stable_position - released_position
            )
            <= MAX_STABILITY_DISPLACEMENT
        )

    horizontal_error = float(
        np.linalg.norm(
            stable_position[:2] - target_center[:2]
        )
    )

    vertical_error = abs(
        float(stable_position[2] - target_center[2])
    )

    settle_displacement = float(
        np.linalg.norm(
            stable_position - released_position
        )
    )

    print("\nPLACEMENT VERIFICATION")
    print(
        "  Expected:",
        np.round(target_center, 5).tolist(),
    )
    print(
        "  Actual:  ",
        np.round(stable_position, 5).tolist(),
    )
    print(f"  Horizontal error: {horizontal_error:.5f} m")
    print(f"  Vertical error: {vertical_error:.5f} m")
    print(f"  Settle displacement: {settle_displacement:.6f} m")
    print(f"  placement_ok: {placed_ok}")
    print(f"  stability_ok: {settled_ok}")

    protected_ok = check_protected_cubes(
        env,
        metas,
        previous_snapshot,
        "AFTER SETTLING",
    )

    success = bool(
        placed_ok
        and settled_ok
        and protected_ok
    )

    if success:
        print(f"\nSUCCESS: {name} placed at level {level + 1}.")

    else:
        print(f"\nFAILED: {name} did not pass all safety checks.")

    return success


# ============================================================
# FINAL TOWER INSPECTION
# ============================================================

def inspect_towers(
    env,
    metas,
    assignments,
    tower_counts,
    placed_levels,
    requested_indices,
    max_cubes_per_color,
):
    print("\n" + "#" * 70)
    print("FINAL TOWER INSPECTION")
    print("#" * 70)

    all_ok = True

    for color in COLOR_ORDER:
        table = assignments[color]
        target_xy = get_target_xy(env, color, table)

        expected_indices = [
            i for i in requested_indices
            if metas[i]["color"] == color
        ]

        color_indices = [
            i for i, level in placed_levels.items()
            if metas[i]["color"] == color
        ]

        color_indices.sort(
            key=lambda i: placed_levels[i]
        )

        print(f"\n{color.upper()} TOWER")
        print(f"  Target table: {table}")
        print(
            "  Target XY:",
            np.round(target_xy, 5).tolist(),
        )

        print(
            f"  Accepted placements: {tower_counts[color]}"
        )

        print(
            f"  Required placements: {len(expected_indices)}"
        )

        if len(color_indices) != len(expected_indices):
            print(
                "  FAILURE: actual accepted tower count "
                "does not equal the requested count."
            )
            all_ok = False

        if tower_counts[color] != len(expected_indices):
            print(
                "  FAILURE: tower counter does not match "
                "the required count."
            )
            all_ok = False

        for index in expected_indices:
            meta = metas[index]

            position = cube_position(env, meta)

            if index not in placed_levels:
                print(
                    f"  MISSING: {meta['name']} "
                    f"was not accepted into the tower."
                )
                all_ok = False
                continue

            level = placed_levels[index]

            expected_z = (
                env.cfg.table_top
                + (2 * level + 1) * env.cfg.cube_half
            )

            xy_error = float(
                np.linalg.norm(
                    position[:2] - target_xy
                )
            )

            z_error = abs(
                float(position[2] - expected_z)
            )

            print(
                f"  {meta['name']} level {level + 1}: "
                f"position={np.round(position, 5).tolist()}, "
                f"xy_error={xy_error:.5f} m, "
                f"z_error={z_error:.5f} m"
            )

            if (
                xy_error > MAX_HORIZONTAL_ERROR
                or z_error > MAX_VERTICAL_ERROR
            ):
                all_ok = False

    return bool(all_ok)


# ============================================================
# MAIN
# ============================================================

def main():
    parser = argparse.ArgumentParser(
        description=(
            "Safety-verified full MTCTC stacking diagnostic."
        )
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=7,
    )

    parser.add_argument(
        "--max-cubes-per-color",
        type=int,
        default=6,
        choices=[1, 2, 3, 4, 5, 6],
        help="Limit cubes per color for staged testing.",
    )

    args = parser.parse_args()

    env = MTCTCEnv()

    try:
        env.reset(seed=args.seed)

        metas = env._cube_meta()

        counts = get_initial_counts(env)
        assignments = get_assignments(counts)

        print("\n" + "#" * 70)
        print("MTCTC FULL STACKING DIAGNOSTIC")
        print("#" * 70)

        print(f"Seed: {args.seed}")

        print(
            f"Maximum cubes per color: "
            f"{args.max_cubes_per_color}"
        )

        print(
            "\nInitial table-by-color count matrix "
            "(red, green, blue):"
        )

        print(counts)

        print("\nTarget assignments:")

        for color in COLOR_ORDER:
            table = assignments[color]

            print(
                f"  {color}: table {table}, "
                f"tower XY={np.round(get_target_xy(env, color, table), 4).tolist()}"
            )

        requested_indices = set()

        for color in COLOR_ORDER:
            indices = [
                i for i, meta in enumerate(metas)
                if meta["color"] == color
            ]

            if len(indices) < args.max_cubes_per_color:
                raise RuntimeError(
                    f"Not enough {color} cubes: found {len(indices)}"
                )

            requested_indices.update(
                indices[:args.max_cubes_per_color]
            )

        remaining_indices = set(requested_indices)

        tower_counts = {
            color: 0
            for color in COLOR_ORDER
        }

        placed_levels = {}

        successful_placements = 0
        failed_placements = 0
        operation_number = 0

        total_requested = len(requested_indices)

        while remaining_indices:
            color = choose_next_color(
                env,
                metas,
                remaining_indices,
                assignments,
            )

            if color is None:
                break

            target_table = assignments[color]

            target_xy = get_target_xy(
                env,
                color,
                target_table,
            )

            source_index = choose_source_cube(
                env,
                metas,
                remaining_indices,
                color,
                target_xy,
            )

            if source_index is None:
                break

            meta = metas[source_index]
            level = tower_counts[color]

            target_center = get_target_center(
                env,
                color,
                target_table,
                level,
            )

            orientations, cube_yaw = get_grasp_orientations(
                env,
                source_index,
            )

            if not orientations:
                print(
                    f"No valid grasp orientations for "
                    f"{meta['name']}."
                )

                failed_placements += 1
                break

            operation_number += 1

            print("\n\n" + "#" * 70)
            print(
                f"GLOBAL OPERATION "
                f"{operation_number}/{total_requested}"
            )

            print(
                f"Building {color} tower, "
                f"level {level + 1}"
            )

            print("#" * 70)

            previous_snapshot = snapshot_placed_cubes(
                env,
                metas,
                placed_levels,
            )

            success = manipulate_cube(
                env=env,
                meta=meta,
                target_center=target_center,
                level=level,
                grasp_orientations=orientations,
                cube_yaw=cube_yaw,
                metas=metas,
                placed_levels=placed_levels,
                previous_snapshot=previous_snapshot,
            )

            protected_ok = check_protected_cubes(
                env,
                metas,
                previous_snapshot,
                f"END OF OPERATION {operation_number}",
            )

            if not success or not protected_ok:
                failed_placements += 1

                print(
                    "\nSTOPPING: manipulation or safety "
                    "verification failed. No further cubes "
                    "will be attempted."
                )

                break

            successful_placements += 1

            tower_counts[color] += 1

            remaining_indices.remove(source_index)

            placed_levels[source_index] = level

            print("\nProgress:")
            print(
                f"  Completed: "
                f"{successful_placements}/{total_requested}"
            )

            print(
                f"  Remaining: {len(remaining_indices)}"
            )

            print(
                f"  Tower counts: {tower_counts}"
            )

        final_geometry_ok = inspect_towers(
            env,
            metas,
            assignments,
            tower_counts,
            placed_levels,
            requested_indices,
            args.max_cubes_per_color,
        )

        print("\n" + "#" * 70)
        print("DIAGNOSTIC SUMMARY")
        print("#" * 70)

        print(
            f"Requested placements: {total_requested}"
        )

        print(
            f"Successful placements: {successful_placements}"
        )

        print(
            f"Failed placements: {failed_placements}"
        )

        print(
            f"Not successfully placed: "
            f"{len(remaining_indices)}"
        )

        print("\nTower counts:")

        for color in COLOR_ORDER:
            print(
                f"  {color}: {tower_counts[color]}/"
                f"{args.max_cubes_per_color}"
            )

        print(
            f"\nFinal geometry check: {final_geometry_ok}"
        )

        complete = (
            not remaining_indices
            and failed_placements == 0
            and successful_placements == total_requested
            and final_geometry_ok
        )

        if complete:
            print(
                "\nALL REQUESTED STACKING OPERATIONS SUCCESSFUL."
            )

        else:
            print(
                "\nFULL STACKING DIAGNOSTIC "
                "NOT COMPLETED SUCCESSFULLY."
            )

    finally:
        env.close()


if __name__ == "__main__":
    main()
