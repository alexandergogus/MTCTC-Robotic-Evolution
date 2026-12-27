from __future__ import annotations

import argparse
import importlib.util
import os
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
APPROACH_HEIGHT = 0.12
LIFT_HEIGHT = 0.14

MIN_TRANSIT_HEIGHT = 0.48
TRANSIT_CLEARANCE = 0.015
TRANSIT_RETRY_STEP = 0.02

MOVE_STEPS = 360
GRIPPER_STEPS = 180

GRASP_WAIT_STEPS = 100
RELEASE_WAIT_STEPS = 250
STABILITY_WAIT_STEPS = 250

MIN_LIFT_DISPLACEMENT = 0.05

MAX_HORIZONTAL_ERROR = 0.025
MAX_VERTICAL_ERROR = 0.015
MAX_STABILITY_DISPLACEMENT = 0.005

OBSTACLE_RADIUS = 0.055

COLOR_ORDER = ["red", "green", "blue"]


# MTCTC_EVOLUTION_HOOK_V1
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
        if not (low <= value <= high):
            raise ValueError(
                f"{name}={value} is outside allowed range [{low}, {high}]."
            )
        globals()[name] = int(round(value)) if kind == "int" else value

    print("[OpenEvolve] Loaded candidate:", policy_path)
    print("[OpenEvolve] Applied parameters:", parameters)
    return module


_EVOLVED_POLICY = _load_evolved_policy()



# ============================================================
# GEOMETRY AND ENVIRONMENT HELPERS
# ============================================================

def cube_position(env, meta):
    """Read the actual cube position for diagnostic evaluation."""
    return np.array(
        env.data.xpos[int(meta["body"])],
        dtype=float,
    ).copy()


def snapshot_placed_cubes(env, metas, placed_levels):
    """Snapshot all cubes that have already been placed in towers."""
    names = [
        metas[index]["name"]
        for index in placed_levels
    ]

    return snapshot_cubes(env, names)


def report_placed_cube_displacements(
    env,
    metas,
    previous_snapshot,
    operation_description,
):
    """
    Check whether a manipulation disturbed any previously placed cube.

    Returns False if any protected cube moved beyond the tolerance.
    """
    if not previous_snapshot:
        return True

    report = displacement_report(
        env,
        previous_snapshot,
        tolerance=0.005,
    )

    print_displacement_report(
        report,
        operation_description,
    )

    return bool(report["ok"])

def get_initial_counts(env):
    """Return initial table-by-color cube counts."""
    counts = np.zeros(
        (len(env.cfg.table_centers), len(COLOR_ORDER)),
        dtype=int,
    )

    for state in env.cube_states:
        table = int(state["table"])
        color_index = COLOR_ORDER.index(state["color"])
        counts[table, color_index] += 1

    return counts


def get_assignments(counts):
    """Independently choose the most populated table for each color."""
    assignments = {}

    for color_index, color in enumerate(COLOR_ORDER):
        assignments[color] = int(
            np.argmax(counts[:, color_index])
        )

    return assignments


def get_target_xy(env, color, table):
    """Calculate the fixed benchmark tower position."""
    center = np.array(
        env.cfg.table_centers[table],
        dtype=float,
    )

    offset = np.array(
        [0.0, COLOR_TOWER_Y_OFFSETS[color]],
        dtype=float,
    )

    return center + offset


def get_target_center(env, color, table, level):
    """Calculate the desired center of a cube at a tower level."""
    xy = get_target_xy(env, color, table)

    z = (
        env.cfg.table_top
        + (2 * level + 1) * env.cfg.cube_half
    )

    return np.array([xy[0], xy[1], z], dtype=float)


def get_grasp_orientations(env, cube_index):
    """
    Generate four equivalent grasp orientations for a square cube.

    This diagnostic uses ground-truth yaw. The actual agent must
    estimate yaw from camera perception.
    """
    yaw = float(env.cube_states[cube_index]["yaw"])
    orientations = []

    for k in range(4):
        candidate_yaw = yaw + k * (np.pi / 2.0)

        orientation = yaw_to_grasp_quaternion(
            candidate_yaw,
            HAND_ORIENTATION,
        )

        orientation = np.asarray(orientation, dtype=float)
        norm = np.linalg.norm(orientation)

        if norm < 1e-10:
            continue

        orientation /= norm
        orientations.append(orientation.tolist())

    return orientations, yaw


def get_transit_height(lift_position, target_center):
    """Calculate the preferred transit height."""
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
    """Generate descending transit-height alternatives."""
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

    unique_heights = []

    for value in heights:
        if not any(
            abs(value - old) < 1e-5
            for old in unique_heights
        ):
            unique_heights.append(value)

    return unique_heights


def move_robot(
    env,
    position,
    description,
    orientation_wxyz,
):
    """Execute a Cartesian movement and report its result."""
    position = np.asarray(position, dtype=float)

    print(f"\n{description}")
    print(f"  TCP target: {np.round(position, 4).tolist()}")

    result = env.move_ee(
        position,
        steps=MOVE_STEPS,
        orientation_wxyz=orientation_wxyz,
    )

    print(f"  Movement result: {result}")

    return result is not False


# ============================================================
# CONTACT DIAGNOSTICS
# ============================================================

def get_contact_report(env, cube_name):
    """Retrieve the contact diagnostics for one specific cube."""
    try:
        for item in env.cube_contact_diagnostics():
            if item.get("object_id") == cube_name:
                return item

    except Exception as exc:
        print(f"  Contact diagnostics unavailable: {exc}")

    return None


def print_contacts(env, cube_name):
    report = get_contact_report(env, cube_name)

    if report is None:
        print(f"  No contact report found for {cube_name}.")
    else:
        print(f"  Contacts: {report}")


def has_bilateral_contact(env, cube_name):
    """Require sustained contact with both gripper fingers."""
    report = get_contact_report(env, cube_name)

    if report is None:
        print("  Cannot verify bilateral contact.")
        return False

    valid, explanation = bilateral_contact_ok(
        report,
        min_bilateral_frames=5,
    )

    print("  Contact verification:", explanation)

    return valid


# ============================================================
# OBSTACLE-AWARE COLOR SCHEDULING
# ============================================================

def choose_next_color(
    env,
    metas,
    remaining_indices,
    assignments,
):
    """
    Choose the tower whose destination has the greatest clearance
    from remaining source cubes of other colors.
    """
    candidates = []

    for color in COLOR_ORDER:
        color_indices = [
            index
            for index in remaining_indices
            if metas[index]["color"] == color
        ]

        if not color_indices:
            continue

        target_table = assignments[color]
        target_xy = get_target_xy(env, color, target_table)

        other_color_distances = []

        for index in remaining_indices:
            meta = metas[index]

            if meta["color"] == color:
                continue

            position = cube_position(env, meta)

            distance = float(
                np.linalg.norm(position[:2] - target_xy)
            )

            other_color_distances.append(
                {
                    "name": meta["name"],
                    "color": meta["color"],
                    "distance": distance,
                }
            )

        if other_color_distances:
            nearest = min(
                other_color_distances,
                key=lambda item: item["distance"],
            )
            minimum_clearance = nearest["distance"]
        else:
            nearest = None
            minimum_clearance = float("inf")

        blockers = [
            item
            for item in other_color_distances
            if item["distance"] < OBSTACLE_RADIUS
        ]

        candidates.append(
            {
                "color": color,
                "indices": color_indices,
                "target_xy": target_xy,
                "minimum_clearance": minimum_clearance,
                "nearest_object": nearest,
                "blocker_count": len(blockers),
            }
        )

    if not candidates:
        return None

    candidates.sort(
        key=lambda item: (
            -item["minimum_clearance"],
            item["blocker_count"],
            COLOR_ORDER.index(item["color"]),
        )
    )

    print("\n" + "-" * 70)
    print("COLLISION-AWARE TOWER SCHEDULING")
    print("-" * 70)

    for candidate in candidates:
        clearance = candidate["minimum_clearance"]

        if np.isinf(clearance):
            clearance_text = "No other-color cubes remain"
        else:
            clearance_text = f"{clearance:.4f} m"

        nearest = candidate["nearest_object"]

        if nearest is None:
            nearest_text = "None"
        else:
            nearest_text = (
                f"{nearest['name']} "
                f"({nearest['color']}, "
                f"{nearest['distance']:.4f} m)"
            )

        print(
            f"{candidate['color']:>5}: "
            f"minimum clearance={clearance_text}, "
            f"nearest object={nearest_text}, "
            f"nearby blockers={candidate['blocker_count']}"
        )

    selected = candidates[0]

    print(f"\nSelected next tower: {selected['color'].upper()}")

    return selected["color"]


def choose_source_cube(
    env,
    metas,
    remaining_indices,
    color,
    target_xy,
):
    """Prefer cubes farther from the destination."""
    candidates = [
        index
        for index in remaining_indices
        if metas[index]["color"] == color
    ]

    if not candidates:
        return None

    candidates.sort(
        key=lambda index: np.linalg.norm(
            cube_position(env, metas[index])[:2] - target_xy
        ),
        reverse=True,
    )

    return candidates[0]


# ============================================================
# ORIENTATION SELECTION
# ============================================================

def print_ik_diagnostics(
    env,
    approach_position,
    grasp_orientations,
    cube_yaw,
):
    """Run non-moving IK diagnostics at the source approach position."""
    print("\n[IK DIAGNOSTIC: NON-MOVING TESTS]")

    try:
        base = env._base

        position_result = base.diagnose_ik(
            env,
            approach_position,
            orientation_wxyz=None,
        )

        print("\n  Position-only IK:")
        print(f"    Solution found: {position_result['ik_found']}")
        print(
            f"    Position residual: "
            f"{position_result['position_error']:.5f} m"
        )

        print("\n  Orientation-constrained IK:")

        for index, orientation in enumerate(grasp_orientations):
            result = base.diagnose_ik(
                env,
                approach_position,
                orientation_wxyz=orientation,
            )

            orientation_error = result.get("orientation_error_deg")

            if orientation_error is None:
                orientation_text = "N/A"
            else:
                orientation_text = f"{orientation_error:.2f} deg"

            print(
                f"    Candidate {index + 1}/4 "
                f"(yaw={np.degrees(cube_yaw + index * np.pi / 2):.2f} deg): "
                f"found={result['ik_found']}, "
                f"position_error={result['position_error']:.5f} m, "
                f"orientation_error={orientation_text}"
            )

        fixed = np.asarray(HAND_ORIENTATION, dtype=float)
        fixed /= np.linalg.norm(fixed)

        fixed_result = base.diagnose_ik(
            env,
            approach_position,
            orientation_wxyz=fixed,
        )

        print("\n  Fixed-orientation fallback:")
        print(f"    Solution found: {fixed_result['ik_found']}")
        print(
            f"    Position residual: "
            f"{fixed_result['position_error']:.5f} m"
        )
        print(
            f"    Orientation residual: "
            f"{fixed_result['orientation_error_deg']}"
        )

    except Exception as exc:
        print(
            "\n  WARNING: Non-moving IK diagnostics unavailable:",
            repr(exc),
        )


def select_grasp_orientation(
    env,
    source_approach,
    destination_transit,
    grasp_orientations,
):
    """
    Select an orientation feasible at both endpoints.
    The evolved policy receives only IK flags and numeric residuals.
    """
    print("\n[ORIENTATION SELECTION: SOURCE + DESTINATION]")

    base = env._base
    source_results = []
    destination_results = []

    for index, orientation in enumerate(grasp_orientations):
        source_result = base.diagnose_ik(
            env, source_approach, orientation_wxyz=orientation
        )
        destination_result = base.diagnose_ik(
            env, destination_transit, orientation_wxyz=orientation
        )
        source_results.append(source_result)
        destination_results.append(destination_result)

        print(
            f"\nCandidate {index + 1}/{len(grasp_orientations)}:"
            f"\n  Source IK:         {bool(source_result['ik_found'])}"
            f"\n  Destination IK:    {bool(destination_result['ik_found'])}"
            f"\n  Source error:      {float(source_result['position_error']):.5f} m"
            f"\n  Destination error: {float(destination_result['position_error']):.5f} m"
        )

    feasible_indices = [
        i for i, (src, dst) in enumerate(zip(source_results, destination_results))
        if bool(src["ik_found"]) and bool(dst["ik_found"])
    ]
    if not feasible_indices:
        print("\nERROR: No orientation is reachable at both endpoints.")
        return None

    if _EVOLVED_POLICY is None:
        selected_index = min(
            feasible_indices,
            key=lambda i: (
                float(source_results[i]["position_error"])
                + float(destination_results[i]["position_error"])
            ),
        )
    else:
        def orientation_error(result):
            value = result.get("orientation_error_deg")
            return 180.0 if value is None else float(value)

        selected_index = _EVOLVED_POLICY.choose_grasp_orientation(
            source_found=[bool(x["ik_found"]) for x in source_results],
            destination_found=[bool(x["ik_found"]) for x in destination_results],
            source_position_errors=[float(x["position_error"]) for x in source_results],
            destination_position_errors=[float(x["position_error"]) for x in destination_results],
            source_orientation_errors=[orientation_error(x) for x in source_results],
            destination_orientation_errors=[orientation_error(x) for x in destination_results],
        )
        if (
            isinstance(selected_index, bool)
            or not isinstance(selected_index, int)
            or selected_index not in feasible_indices
        ):
            print("[OpenEvolve] Candidate selected an invalid/infeasible index:", repr(selected_index))
            return None

    combined_error = (
        float(source_results[selected_index]["position_error"])
        + float(destination_results[selected_index]["position_error"])
    )
    print(f"\nSelected candidate: {selected_index + 1}/{len(grasp_orientations)}")
    print(f"Combined position residual: {combined_error:.5f} m")
    if _EVOLVED_POLICY is not None:
        print("[OpenEvolve] Evolved orientation policy was used.")
    return grasp_orientations[selected_index]


# ============================================================
# ADAPTIVE TRANSIT
# ============================================================

def raise_to_reachable_transit_height(
    env,
    lift_position,
    target_center,
    grasp_orientation,
):
    """
    Try raising vertically first.

    If the Panda cannot raise at the source X/Y position, move
    inward along X at the current lift height, then try raising.
    """
    preferred_height = get_transit_height(
        lift_position,
        target_center,
    )

    height_candidates = get_transit_height_candidates(
        preferred_height,
        lift_position,
        target_center,
    )

    print(f"\nPreferred transit height: {preferred_height:.4f} m")
    print(
        "Transit-height candidates:",
        [round(value, 4) for value in height_candidates],
    )

    # Route A: raise vertically at the original X/Y.
    print("\n[TRANSIT ROUTE A] Vertical raise at original X/Y")

    for index, height in enumerate(height_candidates):
        position = lift_position.copy()
        position[2] = height

        success = move_robot(
            env,
            position,
            (
                f"Vertical raise to {height:.4f} m "
                f"(attempt {index + 1}/{len(height_candidates)})"
            ),
            grasp_orientation,
        )

        if success:
            print(f"\nSelected transit height: {height:.4f} m")
            return height

    # Route B: move inward, then raise.
    print("\n[TRANSIT ROUTE B] Try moving inward before raising")

    inward_offsets = [0.03, 0.06, 0.09]

    for offset in inward_offsets:
        inward_position = lift_position.copy()
        inward_position[0] -= offset

        print(
            f"\nTrying inward X movement: "
            f"{np.round(inward_position, 4).tolist()}"
        )

        inward_success = move_robot(
            env,
            inward_position,
            f"Move inward by {offset:.2f} m at lift height",
            grasp_orientation,
        )

        if not inward_success:
            print("Inward movement failed. Trying the next offset.")
            continue

        for height in height_candidates:
            raised_position = inward_position.copy()
            raised_position[2] = height

            raise_success = move_robot(
                env,
                raised_position,
                f"Raise after inward movement to {height:.4f} m",
                grasp_orientation,
            )

            if raise_success:
                print(
                    "\nSelected route: inward movement "
                    f"{offset:.2f} m, then raise to {height:.4f} m."
                )
                return height

    print(
        "\nFAILED: Neither vertical raising nor "
        "inward-then-vertical raising was successful."
    )

    return None


# ============================================================
# PICK, TRANSPORT, AND PLACE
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
    def check_existing_towers(stage):
        return report_placed_cube_displacements(
            env,
            metas,
            previous_snapshot,
            stage,
        )

    name = meta["name"]

    print("\n" + "=" * 70)
    print(f"OBJECT: {name}")
    print(f"TOWER LEVEL: {level + 1}")
    print("=" * 70)

    # --------------------------------------------------------
    # Initial cube geometry
    # --------------------------------------------------------

    initial_position = cube_position(env, meta).copy()

    print(
        "Initial cube position:",
        np.round(initial_position, 5).tolist(),
    )
    print(f"Initial cube yaw: {cube_yaw:.5f} rad")
    print(f"Initial cube yaw: {np.degrees(cube_yaw):.2f} degrees")

    print(
        "Grasp quaternions:",
        np.round(grasp_orientations, 5).tolist(),
    )

    # --------------------------------------------------------
    # Source geometry
    # --------------------------------------------------------

    grasp_position = initial_position.copy()
    grasp_position[2] += GRASP_Z_OFFSET

    source_approach = grasp_position.copy()
    source_approach[2] += APPROACH_HEIGHT

    lift_position = grasp_position.copy()
    lift_position[2] += LIFT_HEIGHT

    # --------------------------------------------------------
    # Destination geometry
    # --------------------------------------------------------

    placement_position = target_center.copy()
    placement_position[2] += GRASP_Z_OFFSET

    placement_approach = placement_position.copy()
    placement_approach[2] += APPROACH_HEIGHT

    # --------------------------------------------------------
    # 1. Open gripper
    # --------------------------------------------------------

    print("\n[1] Open gripper")

    env.set_gripper(True, steps=GRIPPER_STEPS)
    env.wait(30)

    # --------------------------------------------------------
    # 2. Select an orientation reachable at both endpoints
    # --------------------------------------------------------

    print("\n[2] Find a reachable grasp orientation")

    planned_transit_height = get_transit_height(
        lift_position,
        target_center,
    )

    planned_destination_transit = np.array(
        [
            target_center[0],
            target_center[1],
            planned_transit_height,
        ],
        dtype=float,
    )

    print(
        "Planned destination transit:",
        np.round(planned_destination_transit, 4).tolist(),
    )

    # IMPORTANT:
    # The selector signature is:
    # (env, source_approach, destination_transit, grasp_orientations)
    #
    # Do not pass cube_yaw here. It is a float, not an iterable
    # containing quaternion candidates.
    grasp_orientation = select_grasp_orientation(
        env,
        source_approach,
        planned_destination_transit,
        grasp_orientations,
    )

    if grasp_orientation is None:
        print("FAILED: No orientation is reachable at both endpoints.")
        return False

    if not move_robot(
        env,
        source_approach,
        "[2] Move to source approach",
        grasp_orientation,
    ):
        return False

    check_existing_towers("AFTER APPROACH")

    # --------------------------------------------------------
    # 3. Move down to grasp
    # --------------------------------------------------------

    if not move_robot(
        env,
        grasp_position,
        "[3] Move down to grasp",
        grasp_orientation,
    ):
        return False

    # --------------------------------------------------------
    # 4. Close gripper
    # --------------------------------------------------------

    print("\n[4] Close gripper")

    env.set_gripper(False, steps=GRIPPER_STEPS)
    env.wait(GRASP_WAIT_STEPS)

    print_contacts(env, name)

    if not has_bilateral_contact(env, name):
        print(
            "\nWARNING: Bilateral finger contact was not detected. "
            "The lift test will determine whether the cube was grasped."
        )

    # --------------------------------------------------------
    # 5. Lift cube
    # --------------------------------------------------------

    if not move_robot(
        env,
        lift_position,
        "[5] Lift cube",
        grasp_orientation,
    ):
        return False

    check_existing_towers("AFTER LIFT")

    position_after_lift = cube_position(env, meta)

    lift_displacement = float(
        position_after_lift[2] - initial_position[2]
    )

    print(
        "Cube after lift:",
        np.round(position_after_lift, 5).tolist(),
    )
    print(f"Measured lift: {lift_displacement:.4f} m")

    if lift_displacement < MIN_LIFT_DISPLACEMENT:
        print("FAILED: Cube did not follow the gripper.")
        return False

    # --------------------------------------------------------
    # 6. Raise to an IK-reachable transit height
    # --------------------------------------------------------

    print("\n[6] Raise to transit height")

    transit_height = raise_to_reachable_transit_height(
        env,
        lift_position,
        target_center,
        grasp_orientation,
    )

    if transit_height is None:
        print("FAILED: Could not find a reachable transit height.")
        return False

    transit_height = float(transit_height)

    check_existing_towers("AFTER RAISING TO TRANSIT HEIGHT")

    # --------------------------------------------------------
    # 7. Calculate actual destination transit position
    # --------------------------------------------------------

    destination_transit = np.array(
        [
            target_center[0],
            target_center[1],
            transit_height,
        ],
        dtype=float,
    )

    # --------------------------------------------------------
    # 8. Verify the selected orientation at actual transit height
    # --------------------------------------------------------

    print("\n[DESTINATION ORIENTATION IK DIAGNOSTIC]")

    destination_results = []

    for index, orientation in enumerate(grasp_orientations):
        result = env._base.diagnose_ik(
            env,
            destination_transit,
            orientation_wxyz=orientation,
        )

        destination_results.append(result)

        orientation_error = result.get("orientation_error_deg")

        if orientation_error is None:
            orientation_text = "N/A"
        else:
            orientation_text = f"{orientation_error:.3f} deg"

        print(
            f"Candidate {index + 1}/{len(grasp_orientations)}: "
            f"found={result['ik_found']}, "
            f"position_error={result['position_error']:.5f} m, "
            f"orientation_error={orientation_text}"
        )

    selected_index = None

    for index, orientation in enumerate(grasp_orientations):
        if np.allclose(
            orientation,
            grasp_orientation,
            atol=1e-6,
        ):
            selected_index = index
            break

    if selected_index is None:
        print("FAILED: Selected orientation was not found.")
        return False

    selected_destination_result = destination_results[selected_index]

    if not selected_destination_result["ik_found"]:
        print(
            "\nFAILED: The selected grasp orientation is not reachable "
            "at the actual destination transit position."
        )
        print("The robot will not attempt an infeasible transport.")
        return False

    print(
        f"\nSelected orientation {selected_index + 1}/"
        f"{len(grasp_orientations)} is reachable at the actual "
        "destination transit position."
    )

    # --------------------------------------------------------
    # 9. Horizontal transport
    # --------------------------------------------------------

    if not move_robot(
        env,
        destination_transit,
        "[9] Transport horizontally above the tower",
        grasp_orientation,
    ):
        return False

    check_existing_towers("AFTER HORIZONTAL TRANSPORT")

    position_after_transport = cube_position(env, meta)

    transport_error = float(
        np.linalg.norm(
            position_after_transport[:2] - target_center[:2]
        )
    )

    print(
        "Cube after transport:",
        np.round(position_after_transport, 5).tolist(),
    )
    print(f"Horizontal transport error: {transport_error:.5f} m")

    # --------------------------------------------------------
    # 10. Descend to tower approach position
    # --------------------------------------------------------

    if not move_robot(
        env,
        placement_approach,
        "[10] Descend to tower approach position",
        grasp_orientation,
    ):
        return False

    check_existing_towers("AFTER DESCENT TO TOWER")

    # --------------------------------------------------------
    # 11. Lower cube onto tower
    # --------------------------------------------------------

    if not move_robot(
        env,
        placement_position,
        "[11] Lower cube onto tower",
        grasp_orientation,
    ):
        return False

    check_existing_towers("AFTER PLACEMENT")

    # --------------------------------------------------------
    # 12. Release cube
    # --------------------------------------------------------

    print("\n[12] Release cube")

    env.set_gripper(True, steps=GRIPPER_STEPS)

    # --------------------------------------------------------
    # 13. Retreat vertically
    # --------------------------------------------------------

    retreat_position = placement_position.copy()
    retreat_position[2] += APPROACH_HEIGHT

    retreat_ok = move_robot(
        env,
        retreat_position,
        "[13] Retreat vertically from tower",
        grasp_orientation,
    )

    if not retreat_ok:
        print("WARNING: Retreat movement returned False.")

    env.wait(RELEASE_WAIT_STEPS)

    check_existing_towers("AFTER RETREAT")

    # --------------------------------------------------------
    # 14. Verify placement after settling
    # --------------------------------------------------------

    released_position = cube_position(env, meta).copy()

    print("\nPosition after release:")
    print(" ", np.round(released_position, 5).tolist())

    env.wait(STABILITY_WAIT_STEPS)

    stable_position = cube_position(env, meta).copy()

    horizontal_error = float(
        np.linalg.norm(
            stable_position[:2] - target_center[:2]
        )
    )

    vertical_error = abs(
        float(stable_position[2] - target_center[2])
    )

    stability_displacement = float(
        np.linalg.norm(stable_position - released_position)
    )

    print("\nPlacement after settling:")
    print("  Expected:", np.round(target_center, 5).tolist())
    print("  Actual:  ", np.round(stable_position, 5).tolist())
    print(f"  Horizontal error: {horizontal_error:.5f} m")
    print(f"  Vertical error:   {vertical_error:.5f} m")
    print(
        "  Stability displacement: "
        f"{stability_displacement:.6f} m"
    )

    success = (
        horizontal_error <= MAX_HORIZONTAL_ERROR
        and vertical_error <= MAX_VERTICAL_ERROR
        and stability_displacement <= MAX_STABILITY_DISPLACEMENT
    )

    if success:
        print(f"\nSUCCESS: {name} placed at level {level + 1}.")
    else:
        print(f"\nFAILED: {name} placement did not meet tolerances.")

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
):
    """Inspect successfully placed cubes."""
    print("\n" + "#" * 70)
    print("FINAL TOWER INSPECTION")
    print("#" * 70)

    all_successful = True

    for color in COLOR_ORDER:
        table = assignments[color]
        target_xy = get_target_xy(env, color, table)

        print(f"\n{color.upper()} TOWER")
        print(f"  Target table: {table}")
        print(f"  Target XY: {np.round(target_xy, 5).tolist()}")
        print(f"  Successfully placed: {tower_counts[color]}")

        color_indices = [
            index
            for index, placed_level in placed_levels.items()
            if metas[index]["color"] == color
        ]

        color_indices.sort(
            key=lambda index: placed_levels[index]
        )

        for index in color_indices:
            meta = metas[index]
            level = placed_levels[index]
            position = cube_position(env, meta)

            expected_z = (
                env.cfg.table_top
                + (2 * level + 1) * env.cfg.cube_half
            )

            xy_error = float(
                np.linalg.norm(position[:2] - target_xy)
            )

            z_error = abs(float(position[2] - expected_z))

            print(
                f"  {meta['name']} (level {level + 1}): "
                f"position={np.round(position, 5).tolist()}, "
                f"expected_z={expected_z:.5f}, "
                f"xy_error={xy_error:.4f}, "
                f"z_error={z_error:.4f}"
            )

            if (
                xy_error > MAX_HORIZONTAL_ERROR
                or z_error > MAX_VERTICAL_ERROR
            ):
                all_successful = False

        if tower_counts[color] != len(color_indices):
            all_successful = False

    return all_successful


# ============================================================
# MAIN
# ============================================================

def main():
    parser = argparse.ArgumentParser(
        description="Full MTCTC stacking diagnostic."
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
        help="Limit the number of cubes per color for staged testing.",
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
        print(f"Maximum cubes per color: {args.max_cubes_per_color}")

        print("\nInitial table-by-color count matrix:")
        print("Columns: red, green, blue")
        print(counts)

        print("\nTarget assignments:")

        for color in COLOR_ORDER:
            table = assignments[color]
            xy = get_target_xy(env, color, table)

            print(
                f"  {color}: table {table}, "
                f"tower XY={np.round(xy, 4).tolist()}"
            )

        # Select the requested number of cubes per color.
        remaining_indices = set()

        for color in COLOR_ORDER:
            indices = [
                index
                for index, meta in enumerate(metas)
                if meta["color"] == color
            ]

            if len(indices) < args.max_cubes_per_color:
                raise RuntimeError(
                    f"Not enough {color} cubes: {len(indices)}"
                )

            remaining_indices.update(
                indices[:args.max_cubes_per_color]
            )

        tower_counts = {
            color: 0
            for color in COLOR_ORDER
        }

        successful_placements = 0
        failed_placements = 0
        operation_number = 0

        # Maps cube index -> successfully assigned tower level.
        placed_levels = {}

        total_requested = len(remaining_indices)

        # ----------------------------------------------------
        # Main scheduling loop
        # ----------------------------------------------------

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

            # Diagnostic-only ground-truth yaw.
            grasp_orientations, cube_yaw = get_grasp_orientations(
                env,
                source_index,
            )

            operation_number += 1

            print("\n\n" + "#" * 70)
            print(
                f"GLOBAL OPERATION {operation_number}/{total_requested}"
            )
            print(f"Building {color} tower, level {level + 1}")
            print("#" * 70)

            # Save positions of completed tower cubes.
            previous_snapshot = snapshot_placed_cubes(
                env,
                metas,
                placed_levels,
            )

            success = manipulate_cube(
                env,
                meta,
                target_center,
                level,
                grasp_orientations,
                cube_yaw,
                metas,
                placed_levels,
                previous_snapshot,
            )

            # Check for disturbances even if manipulation failed.
            report_placed_cube_displacements(
                env,
                metas,
                previous_snapshot,
                (
                    f"{color} tower, level {level + 1}, "
                    f"object {meta['name']}"
                ),
            )

            if not success:
                failed_placements += 1

                print(
                    "\nSTOPPING: A manipulation operation failed. "
                    "The remaining cubes will not be attempted."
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
            print(f"  Remaining: {len(remaining_indices)}")
            print(f"  Tower counts: {tower_counts}")

        # ----------------------------------------------------
        # Final evaluation
        # ----------------------------------------------------

        final_geometry_ok = inspect_towers(
            env,
            metas,
            assignments,
            tower_counts,
            placed_levels,
        )

        print("\n" + "#" * 70)
        print("DIAGNOSTIC SUMMARY")
        print("#" * 70)

        print(f"Requested placements: {total_requested}")
        print(f"Successful placements: {successful_placements}")
        print(f"Failed placements: {failed_placements}")
        print(f"Not successfully placed: {len(remaining_indices)}")

        print("\nTower counts:")

        for color in COLOR_ORDER:
            print(
                f"  {color}: "
                f"{tower_counts[color]}/"
                f"{args.max_cubes_per_color}"
            )

        print(f"\nFinal geometry check: {final_geometry_ok}")

        complete = (
            not remaining_indices
            and failed_placements == 0
            and successful_placements == total_requested
            and final_geometry_ok
        )

        if complete:
            print("\nALL REQUESTED STACKING OPERATIONS SUCCESSFUL.")
        else:
            print("\nFULL STACKING DIAGNOSTIC NOT COMPLETED SUCCESSFULLY.")

    finally:
        env.close()


if __name__ == "__main__":
    main()
