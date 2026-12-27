"""
Isolated OpenEvolve candidate. No simulator/environment objects are exposed.
"""

# EVOLVE-BLOCK-START

def get_motion_parameters():
    return {
        "GRASP_Z_OFFSET": -0.0171,
        # Slightly higher approach to give the arm more room before grasping
        "APPROACH_HEIGHT": 0.15,
        # Higher lift to clear taller obstacles after picking
        "LIFT_HEIGHT": 0.18,
        # Raise the minimum transit height for safer travel over other objects
        "MIN_TRANSIT_HEIGHT": 0.55,
        # More clearance when moving between way‑points
        "TRANSIT_CLEARANCE": 0.02,
        # Finer retry step gives the planner a better chance to find a collision‑free path
        # without adding many extra steps.
        "TRANSIT_RETRY_STEP": 0.015,
        # Fewer interpolation steps → faster motions, still smooth enough for the arm.
        "MOVE_STEPS": 300,
        # Slightly quicker gripper actuation; the extra 30 steps were not needed for success.
        "GRIPPER_STEPS": 150,
        # Longer wait for the gripper to settle on the object
        "GRASP_WAIT_STEPS": 150,
        # A little less waiting after release; the object usually settles faster.
        "RELEASE_WAIT_STEPS": 200,
        # Reduced stability wait – still enough for the cube to be steady but saves time.
        "STABILITY_WAIT_STEPS": 200,
    }


def choose_grasp_orientation(
    source_found,
    destination_found,
    source_position_errors,
    destination_position_errors,
    source_orientation_errors,
    destination_orientation_errors,
):
    """Return an orientation index feasible at both endpoints.

    The selection now balances position and orientation residuals:
        combined_error = pos_src + pos_dst + 0.5 * (ori_src + ori_dst)

    This favors grasps that are both reachable and well‑aligned, improving
    placement stability without relaxing feasibility constraints.
    """
    # Gather indices that are IK‑feasible at BOTH source and destination.
    feasible = [
        i for i in range(len(source_found))
        if bool(source_found[i]) and bool(destination_found[i])
    ]
    if not feasible:
        return None

    # Compute a weighted sum of position and orientation residuals.
    def combined_error(idx: int) -> float:
        pos_err = float(source_position_errors[idx]) + float(destination_position_errors[idx])
        ori_err = float(source_orientation_errors[idx]) + float(destination_orientation_errors[idx])
        # Orientation errors are usually larger in magnitude; weight them down.
        return pos_err + 0.5 * ori_err

    # Choose the feasible index with the smallest combined error.
    return min(feasible, key=combined_error)

# EVOLVE-BLOCK-END
