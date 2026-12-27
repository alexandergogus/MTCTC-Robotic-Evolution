
"""
Evolved manipulation strategy recovered from OpenEvolve.

Candidate:
    36ead24b-f58b-4d50-bc4d-8f109ff71d15

The parameters are transferred from the oracle-assisted manipulation
diagnostic. They must still be validated in the RGB-only MTCTC agent.
"""

from __future__ import annotations

import math
from typing import Optional


# ============================================================
# EVOLVED PARAMETERS
# ============================================================

_EVOLVED_PARAMETERS = {
    "GRASP_Z_OFFSET": -0.0171,

    "APPROACH_HEIGHT": 0.15,
    "LIFT_HEIGHT": 0.18,

    "MIN_TRANSIT_HEIGHT": 0.25,
    "TRANSIT_CLEARANCE": 0.02,
    "TRANSIT_RETRY_STEP": 0.015,

    "MOVE_STEPS": 300,
    "GRIPPER_STEPS": 150,

    "GRASP_WAIT_STEPS": 150,
    "RELEASE_WAIT_STEPS": 200,
    "STABILITY_WAIT_STEPS": 200,
}


def get_motion_parameters() -> dict:
    """Return a fresh copy of the evolved parameter dictionary."""
    return dict(_EVOLVED_PARAMETERS)


# ============================================================
# ORIENTATION SELECTION
# ============================================================

def choose_grasp_orientation(
    source_found,
    destination_found,
    source_position_errors,
    destination_position_errors,
    source_orientation_errors,
    destination_orientation_errors,
) -> Optional[int]:
    """
    Select a grasp orientation feasible at both endpoints.

    Inputs are numerical IK diagnostics, not simulator state.

    Returns:
        Index of the best feasible orientation, or None.
    """

    arrays = (
        source_found,
        destination_found,
        source_position_errors,
        destination_position_errors,
        source_orientation_errors,
        destination_orientation_errors,
    )

    lengths = [len(array) for array in arrays]

    if len(set(lengths)) != 1:
        raise ValueError(
            "All orientation diagnostic arrays must have equal lengths."
        )

    feasible = []

    for i in range(lengths[0]):
        if not bool(source_found[i]):
            continue

        if not bool(destination_found[i]):
            continue

        values = (
            source_position_errors[i],
            destination_position_errors[i],
            source_orientation_errors[i],
            destination_orientation_errors[i],
        )

        errors = [float(value) for value in values]

        if not all(math.isfinite(value) for value in errors):
            continue

        if any(value < 0.0 for value in errors):
            continue

        feasible.append((i, errors))

    if not feasible:
        return None

    def combined_error(candidate):
        _, errors = candidate

        source_pos, destination_pos, source_ori, destination_ori = errors

        return (
            source_pos
            + destination_pos
            + 0.5 * (source_ori + destination_ori)
        )

    return min(feasible, key=combined_error)[0]


# ============================================================
# WAYPOINT GENERATION
# ============================================================

def make_pick_place_waypoints(
    source_position,
    target_center,
    table_top: float,
    parameters: Optional[dict] = None,
):
    """
    Construct the evolved pick-and-place waypoints.

    source_position:
        Perception-estimated cube center [x, y, z].

    target_center:
        Planned target cube center [x, y, z].

    Returns:
        Dictionary containing approach, grasp, lift, transit and place.
    """

    import numpy as np

    p = parameters or get_motion_parameters()

    source = np.asarray(source_position, dtype=float)
    target = np.asarray(target_center, dtype=float)

    if source.shape != (3,) or target.shape != (3,):
        raise ValueError("Source and target must be 3D vectors.")

    if not np.all(np.isfinite(source)):
        raise ValueError("Source position contains invalid values.")

    if not np.all(np.isfinite(target)):
        raise ValueError("Target position contains invalid values.")

    approach = source.copy()
    approach[2] += p["APPROACH_HEIGHT"]

    grasp = source.copy()
    grasp[2] += p["GRASP_Z_OFFSET"]

    lift = source.copy()
    lift[2] += p["LIFT_HEIGHT"]

    transit_height = max(
        float(table_top) + p["MIN_TRANSIT_HEIGHT"],
        float(source[2]) + p["TRANSIT_CLEARANCE"],
        float(target[2]) + p["TRANSIT_CLEARANCE"],
    )

    transit = np.array([
        target[0],
        target[1],
        transit_height,
    ])

    place = target.copy()
    place[2] += p["GRASP_Z_OFFSET"]

    return {
        "approach": approach,
        "grasp": grasp,
        "lift": lift,
        "transit": transit,
        "place": place,
    }
