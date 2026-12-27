from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional

import numpy as np


# Verified in diagnose_single_grasp.py.
GRASP_HEIGHT_ABOVE_CENTER = 0.010
APPROACH_HEIGHT = 0.120
LIFT_HEIGHT = 0.160

# Quaternion convention: w, x, y, z.
# This is the orientation used in the successful physical-grasp test.
GRASP_ORIENTATION_WXYZ = np.array(
    [-0.0, 0.99697, -0.07781, 0.0],
    dtype=float,
)


@dataclass
class PickPlaceResult:
    success: bool
    stage: str
    message: str
    initial_cube_position: Optional[np.ndarray] = None
    final_cube_position: Optional[np.ndarray] = None
    lift_distance: Optional[float] = None
    placement_error: Optional[float] = None


def _position(value, name: str) -> np.ndarray:
    result = np.asarray(value, dtype=float)

    if result.shape != (3,):
        raise ValueError(f"{name} must be a 3D position, got {result.shape}")

    if not np.all(np.isfinite(result)):
        raise ValueError(f"{name} contains invalid coordinates")

    return result.copy()


def _move(robot, position: np.ndarray, steps: int) -> bool:
    """
    Uses the move_ee(position, steps, orientation_wxyz) interface
    verified in the supplied PandaPickPlaceEnv code.
    """
    result = robot.move_ee(
        position.tolist(),
        steps,
        GRASP_ORIENTATION_WXYZ.tolist(),
    )

    return result is not False


def execute_pick_place(
    robot,
    cube_position,
    target_cube_position,
    *,
    open_gripper: Callable[[], None],
    close_gripper: Callable[[], None],
    get_cube_position: Callable[[], np.ndarray],
    wait: Optional[Callable[[], None]] = None,
    approach_steps: int = 180,
    grasp_steps: int = 180,
    lift_steps: int = 240,
    transport_steps: int = 300,
    place_steps: int = 180,
    minimum_lift: float = 0.050,
    placement_tolerance: float = 0.040,
) -> PickPlaceResult:
    """
    Execute one physical pick-and-place operation.

    Parameters
    ----------
    robot:
        Object exposing move_ee(position, steps, orientation_wxyz).

    cube_position:
        Current cube centre [x, y, z], obtained from perception
        or the simulator during diagnostics.

    target_cube_position:
        Desired final cube centre [x, y, z].
        This is the position of the cube centre, not the table surface.

    open_gripper / close_gripper:
        Callbacks connected to the actual gripper controller.

    get_cube_position:
        Callback returning the cube's current world position.
        It should read the same cube throughout this operation.

    wait:
        Optional callback for the environment's settling/wait operation.
    """

    cube_start = _position(cube_position, "cube_position")
    target = _position(target_cube_position, "target_cube_position")

    def settle():
        if wait is not None:
            wait()

    def failure(stage: str, message: str, final=None, lift=None, error=None):
        return PickPlaceResult(
            success=False,
            stage=stage,
            message=message,
            initial_cube_position=cube_start,
            final_cube_position=final,
            lift_distance=lift,
            placement_error=error,
        )

    # ---------------------------------------------------------
    # 1. Calculate grasp geometry.
    # ---------------------------------------------------------

    grasp = cube_start.copy()
    grasp[2] += GRASP_HEIGHT_ABOVE_CENTER

    approach = grasp.copy()
    approach[2] += APPROACH_HEIGHT

    lift = grasp.copy()
    lift[2] += LIFT_HEIGHT

    # ---------------------------------------------------------
    # 2. Open gripper and approach the cube.
    # ---------------------------------------------------------

    open_gripper()
    settle()

    if not _move(robot, approach, approach_steps):
        return failure("approach", "Robot failed to reach approach pose.")

    settle()

    # ---------------------------------------------------------
    # 3. Descend to the verified grasp height.
    # ---------------------------------------------------------

    if not _move(robot, grasp, grasp_steps):
        return failure("descent", "Robot failed to reach grasp pose.")

    settle()

    # ---------------------------------------------------------
    # 4. Close gripper.
    # ---------------------------------------------------------

    close_gripper()
    settle()

    # ---------------------------------------------------------
    # 5. Lift and verify the physical grasp.
    # ---------------------------------------------------------

    if not _move(robot, lift, lift_steps):
        return failure("lift", "Robot failed to execute lift movement.")

    settle()

    cube_after_lift = _position(
        get_cube_position(),
        "cube_position_after_lift",
    )

    lift_distance = float(cube_after_lift[2] - cube_start[2])

    if lift_distance < minimum_lift:
        return failure(
            "verify_grasp",
            (
                "Physical grasp verification failed. "
                f"Cube vertical displacement: {lift_distance:.4f} m."
            ),
            final=cube_after_lift,
            lift=lift_distance,
        )

    # ---------------------------------------------------------
    # 6. Transport above the destination.
    # ---------------------------------------------------------

    target_grasp = target.copy()
    target_grasp[2] += GRASP_HEIGHT_ABOVE_CENTER

    target_approach = target_grasp.copy()
    target_approach[2] += APPROACH_HEIGHT

    if not _move(robot, target_approach, transport_steps):
        return failure(
            "transport",
            "Robot failed to reach destination approach pose.",
            final=cube_after_lift,
            lift=lift_distance,
        )

    settle()

    # ---------------------------------------------------------
    # 7. Lower the cube to the destination.
    # ---------------------------------------------------------

    if not _move(robot, target_grasp, place_steps):
        return failure(
            "place",
            "Robot failed to reach destination placement pose.",
            final=cube_after_lift,
            lift=lift_distance,
        )

    settle()

    # ---------------------------------------------------------
    # 8. Release the cube.
    # ---------------------------------------------------------

    open_gripper()
    settle()

    # Move the TCP away after release.
    retreat = target_approach.copy()

    if not _move(robot, retreat, approach_steps):
        return failure(
            "retreat",
            "Cube was released, but robot failed to retreat.",
            final=_position(get_cube_position(), "final_cube_position"),
            lift=lift_distance,
        )

    settle()

    # ---------------------------------------------------------
    # 9. Verify final cube position.
    # ---------------------------------------------------------

    final_cube = _position(
        get_cube_position(),
        "final_cube_position",
    )

    placement_error = float(np.linalg.norm(final_cube - target))

    if placement_error > placement_tolerance:
        return failure(
            "verify_placement",
            (
                "Cube was lifted and transported, but final placement "
                f"error is {placement_error:.4f} m."
            ),
            final=final_cube,
            lift=lift_distance,
            error=placement_error,
        )

    return PickPlaceResult(
        success=True,
        stage="completed",
        message="Pick-and-place completed and placement verified.",
        initial_cube_position=cube_start,
        final_cube_position=final_cube,
        lift_distance=lift_distance,
        placement_error=placement_error,
    )
