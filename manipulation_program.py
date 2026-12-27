"""
Isolated OpenEvolve candidate. No simulator/environment objects are exposed.
"""

# EVOLVE-BLOCK-START

def get_motion_parameters():
    return {
        "GRASP_Z_OFFSET": -0.0171,
        "APPROACH_HEIGHT": 0.12,
        "LIFT_HEIGHT": 0.14,
        "MIN_TRANSIT_HEIGHT": 0.48,
        "TRANSIT_CLEARANCE": 0.015,
        "TRANSIT_RETRY_STEP": 0.02,
        "MOVE_STEPS": 360,
        "GRIPPER_STEPS": 180,
        "GRASP_WAIT_STEPS": 100,
        "RELEASE_WAIT_STEPS": 250,
        "STABILITY_WAIT_STEPS": 250,
    }


def choose_grasp_orientation(
    source_found,
    destination_found,
    source_position_errors,
    destination_position_errors,
    source_orientation_errors,
    destination_orientation_errors,
):
    """Return an original candidate index feasible at both endpoints."""
    feasible = [
        i for i in range(len(source_found))
        if bool(source_found[i]) and bool(destination_found[i])
    ]
    if not feasible:
        return None

    # Baseline: minimize combined source/destination position residual.
    return min(
        feasible,
        key=lambda i: (
            float(source_position_errors[i])
            + float(destination_position_errors[i])
        ),
    )

# EVOLVE-BLOCK-END
