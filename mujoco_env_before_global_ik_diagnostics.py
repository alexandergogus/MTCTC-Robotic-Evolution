from __future__ import annotations

from dataclasses import dataclass
from typing import Any
import time

import mujoco
import mujoco_menagerie as menagerie
import numpy as np


TABLE_TOP = 0.30
CUBE_HALF_SIZE = 0.025
GOAL_XY = np.array([0.50, 0.16], dtype=np.float64)

VIEWER_BATCH_SIZE = 4
REALTIME_RENDERING = True


@dataclass
class SceneIds:
    cube_body: int
    cube_geom: int
    cube_joint: int
    target_body: int
    tcp_site: int
    hand_body: int
    arm_joint_ids: list[int]
    arm_actuator_ids: list[int]
    gripper_actuator_id: int
    left_finger_body: int
    right_finger_body: int
    finger_joint_ids: list[int]


def _name_id(
    model: mujoco.MjModel,
    object_type: mujoco.mjtObj,
    name: str,
) -> int:
    return int(mujoco.mj_name2id(model, object_type, name))


def build_model() -> tuple[mujoco.MjModel, SceneIds]:
    """Load Panda and add the table, cube and target marker."""

    panda = menagerie.get("franka_emika_panda")
    spec = panda.spec("scene")

    hand = spec.body("hand")
    if hand is None:
        raise RuntimeError("Panda model has no body named 'hand'.")

    hand.add_site(
        name="tcp",
        pos=[0.0, 0.0, 0.12],
        size=[0.008],
        rgba=[1, 0, 0, 1],
    )

    table = spec.worldbody.add_body(
        name="table",
        pos=[0.50, 0.0, TABLE_TOP - 0.05],
    )

    table.add_geom(
        name="table_surface",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=[0.32, 0.34, 0.05],
        rgba=[0.48, 0.48, 0.50, 1],
        friction=[1.0, 0.005, 0.0001],
    )

    cube = spec.worldbody.add_body(
        name="source_cube",
        pos=[0.49, -0.16, TABLE_TOP + CUBE_HALF_SIZE],
    )

    cube.add_freejoint(name="cube_free")

    cube.add_geom(
        name="cube_geom",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=[CUBE_HALF_SIZE, CUBE_HALF_SIZE, CUBE_HALF_SIZE],
        mass=0.08,
        rgba=[0.85, 0.12, 0.12, 1],
        friction=[1.2, 0.01, 0.001],
        condim=4,
    )

    target = spec.worldbody.add_body(
        name="target_pad",
        pos=[GOAL_XY[0], GOAL_XY[1], TABLE_TOP + 0.002],
    )

    target.add_geom(
        name="target_marker",
        type=mujoco.mjtGeom.mjGEOM_CYLINDER,
        size=[0.055, 0.002, 0.0],
        rgba=[0.12, 0.75, 0.20, 0.45],
        contype=0,
        conaffinity=0,
    )

    model = spec.compile()

    ids = SceneIds(
        cube_body=_name_id(
            model, mujoco.mjtObj.mjOBJ_BODY, "source_cube"
        ),
        cube_geom=_name_id(
            model, mujoco.mjtObj.mjOBJ_GEOM, "cube_geom"
        ),
        cube_joint=_name_id(
            model, mujoco.mjtObj.mjOBJ_JOINT, "cube_free"
        ),
        target_body=_name_id(
            model, mujoco.mjtObj.mjOBJ_BODY, "target_pad"
        ),
        tcp_site=_name_id(
            model, mujoco.mjtObj.mjOBJ_SITE, "tcp"
        ),
        hand_body=_name_id(
            model, mujoco.mjtObj.mjOBJ_BODY, "hand"
        ),
        arm_joint_ids=[
            _name_id(
                model, mujoco.mjtObj.mjOBJ_JOINT, f"joint{i}"
            )
            for i in range(1, 8)
        ],
        arm_actuator_ids=[
            _name_id(
                model, mujoco.mjtObj.mjOBJ_ACTUATOR, f"actuator{i}"
            )
            for i in range(1, 8)
        ],
        gripper_actuator_id=_name_id(
            model, mujoco.mjtObj.mjOBJ_ACTUATOR, "actuator8"
        ),
        left_finger_body=_name_id(
            model, mujoco.mjtObj.mjOBJ_BODY, "left_finger"
        ),
        right_finger_body=_name_id(
            model, mujoco.mjtObj.mjOBJ_BODY, "right_finger"
        ),
        finger_joint_ids=[
            _name_id(
                model, mujoco.mjtObj.mjOBJ_JOINT, "finger_joint1"
            ),
            _name_id(
                model, mujoco.mjtObj.mjOBJ_JOINT, "finger_joint2"
            ),
        ],
    )

    required = [
        ids.cube_body,
        ids.cube_geom,
        ids.cube_joint,
        ids.target_body,
        ids.tcp_site,
        ids.hand_body,
        *ids.arm_joint_ids,
        *ids.arm_actuator_ids,
        ids.gripper_actuator_id,
        ids.left_finger_body,
        ids.right_finger_body,
        *ids.finger_joint_ids,
    ]

    if any(item < 0 for item in required):
        raise RuntimeError(
            "A required Panda, finger, cube, target, site or actuator "
            "was not found. Check the Menagerie model."
        )

    return model, ids


def _quat_wxyz_to_matrix(
    quaternion: list[float] | np.ndarray,
) -> np.ndarray:
    """Convert [w, x, y, z] quaternion to a rotation matrix."""

    q = np.asarray(quaternion, dtype=np.float64)

    if q.shape != (4,) or not np.all(np.isfinite(q)):
        raise ValueError(
            "orientation_wxyz must contain four finite values."
        )

    norm = float(np.linalg.norm(q))
    if norm < 1e-12:
        raise ValueError("orientation_wxyz cannot be zero.")

    w, x, y, z = q / norm

    return np.array(
        [
            [
                1.0 - 2.0 * (y * y + z * z),
                2.0 * (x * y - z * w),
                2.0 * (x * z + y * w),
            ],
            [
                2.0 * (x * y + z * w),
                1.0 - 2.0 * (x * x + z * z),
                2.0 * (y * z - x * w),
            ],
            [
                2.0 * (x * z - y * w),
                2.0 * (y * z + x * w),
                1.0 - 2.0 * (x * x + y * y),
            ],
        ],
        dtype=np.float64,
    )


def _rotation_error_world(
    target_rotation: np.ndarray,
    current_rotation: np.ndarray,
) -> np.ndarray:
    """World-frame rotation vector from current to target."""

    relative = target_rotation @ current_rotation.T

    cosine = float(
        np.clip((np.trace(relative) - 1.0) * 0.5, -1.0, 1.0)
    )

    angle = float(np.arccos(cosine))

    skew_vector = np.array(
        [
            relative[2, 1] - relative[1, 2],
            relative[0, 2] - relative[2, 0],
            relative[1, 0] - relative[0, 1],
        ],
        dtype=np.float64,
    )

    if angle < 1e-8:
        return 0.5 * skew_vector

    if np.pi - angle < 1e-5:
        symmetric = 0.5 * (relative + relative.T)
        values, vectors = np.linalg.eigh(symmetric)
        axis = vectors[:, int(np.argmax(values))]

        if float(np.dot(axis, skew_vector)) < 0.0:
            axis = -axis

        return angle * axis

    return (angle / (2.0 * np.sin(angle))) * skew_vector

def _so3_right_jacobian_inverse(rotation_error: np.ndarray) -> np.ndarray:
    """
    Inverse right Jacobian of SO(3).

    For:
        e = Log(R_target @ R_current.T)

    and a world-frame angular Jacobian Jw, the positive
    kinematic correction Jacobian is:

        J_corrected = Jr_inverse(e) @ Jw
    """
    error = np.asarray(rotation_error, dtype=np.float64)
    theta = float(np.linalg.norm(error))

    x, y, z = error

    skew = np.array([
        [0.0, -z, y],
        [z, 0.0, -x],
        [-y, x, 0.0],
    ], dtype=np.float64)

    if theta < 1e-7:
        return (
            np.eye(3)
            + 0.5 * skew
            + (1.0 / 12.0) * (skew @ skew)
        )

    half_theta = 0.5 * theta

    coefficient = (
        1.0 - half_theta / np.tan(half_theta)
    ) / (theta * theta)

    return (
        np.eye(3)
        + 0.5 * skew
        + coefficient * (skew @ skew)
    )


class PandaPickPlaceEnv:
    """MuJoCo Panda pick-and-place environment."""

    def __init__(self, render: bool = False) -> None:
        self.model, self.ids = build_model()
        self.data = mujoco.MjData(self.model)

        self.render = render
        self.viewer: Any = None

        self.cube_qpos_adr = int(
            self.model.jnt_qposadr[self.ids.cube_joint]
        )
        self.cube_dof_adr = int(
            self.model.jnt_dofadr[self.ids.cube_joint]
        )

        self.arm_qpos_adrs = [
            int(self.model.jnt_qposadr[j])
            for j in self.ids.arm_joint_ids
        ]
        self.arm_dof_adrs = [
            int(self.model.jnt_dofadr[j])
            for j in self.ids.arm_joint_ids
        ]

        self.finger_qpos_adrs = [
            int(self.model.jnt_qposadr[j])
            for j in self.ids.finger_joint_ids
        ]

        self.joint_ranges = [
            self.model.jnt_range[j].copy()
            for j in self.ids.arm_joint_ids
        ]

        # Separate data object: IK calculations never step the real world.
        self.ik_data = mujoco.MjData(self.model)

        self.source_position = np.array(
            [0.49, -0.16, TABLE_TOP + CUBE_HALF_SIZE],
            dtype=np.float64,
        )
        self.target_position = np.array(
            [GOAL_XY[0], GOAL_XY[1], TABLE_TOP + CUBE_HALF_SIZE],
            dtype=np.float64,
        )

        self._reset_diagnostics()

    def _reset_diagnostics(self) -> None:
        self._step_count = 0
        self._move_count = 0
        self._action_trace: list[dict[str, Any]] = []

        self._left_contact_frames = 0
        self._right_contact_frames = 0
        self._both_contact_frames = 0
        self._any_finger_contact_frames = 0

        self._initial_cube_height = float(self.source_position[2])
        self._max_cube_height = self._initial_cube_height

        self._initial_goal_distance = float(
            np.linalg.norm(
                self.source_position[:2] - self.target_position[:2]
            )
        )
        self._best_goal_distance = self._initial_goal_distance
        self._best_elevated_goal_distance = self._initial_goal_distance
        self._elevated_sample_count = 0

    def reset(self, seed: int = 0) -> None:
        if self.model.nkey:
            mujoco.mj_resetDataKeyframe(self.model, self.data, 0)
        else:
            mujoco.mj_resetData(self.model, self.data)

        rng = np.random.default_rng(seed)

        self.source_position = np.array(
            [
                rng.uniform(0.45, 0.53),
                rng.uniform(-0.22, -0.12),
                TABLE_TOP + CUBE_HALF_SIZE,
            ],
            dtype=np.float64,
        )

        self.target_position = np.array(
            [
                GOAL_XY[0] + rng.uniform(-0.025, 0.025),
                GOAL_XY[1] + rng.uniform(-0.02, 0.02),
                TABLE_TOP + CUBE_HALF_SIZE,
            ],
            dtype=np.float64,
        )

        self.data.qpos[
            self.cube_qpos_adr:self.cube_qpos_adr + 3
        ] = self.source_position

        yaw = rng.uniform(-np.pi / 2, np.pi / 2)
        self.data.qpos[
            self.cube_qpos_adr + 3:self.cube_qpos_adr + 7
        ] = [
            np.cos(yaw / 2),
            0.0,
            0.0,
            np.sin(yaw / 2),
        ]

        self.data.qvel[
            self.cube_dof_adr:self.cube_dof_adr + 6
        ] = 0.0

        self.model.body_pos[self.ids.target_body] = [
            float(self.target_position[0]),
            float(self.target_position[1]),
            TABLE_TOP + 0.002,
        ]

        mujoco.mj_forward(self.model, self.data)
        self._reset_diagnostics()

    def _cube_finger_contacts(self) -> tuple[bool, bool]:
        left = False
        right = False

        for contact_index in range(self.data.ncon):
            contact = self.data.contact[contact_index]
            geom1 = int(contact.geom1)
            geom2 = int(contact.geom2)

            if geom1 == self.ids.cube_geom:
                other_body = int(self.model.geom_bodyid[geom2])
            elif geom2 == self.ids.cube_geom:
                other_body = int(self.model.geom_bodyid[geom1])
            else:
                continue

            if other_body == self.ids.left_finger_body:
                left = True
            elif other_body == self.ids.right_finger_body:
                right = True

        return left, right

    def _cube_goal_distance(self) -> float:
        cube = self.data.xpos[self.ids.cube_body]
        return float(
            np.linalg.norm(cube[:2] - self.target_position[:2])
        )

    def _sample_diagnostics(self) -> None:
        cube = self.data.xpos[self.ids.cube_body]
        cube_height = float(cube[2])
        distance = self._cube_goal_distance()

        self._max_cube_height = max(
            self._max_cube_height, cube_height
        )
        self._best_goal_distance = min(
            self._best_goal_distance, distance
        )

        if cube_height > self._initial_cube_height + 0.015:
            self._elevated_sample_count += 1
            self._best_elevated_goal_distance = min(
                self._best_elevated_goal_distance, distance
            )

        left, right = self._cube_finger_contacts()
        self._left_contact_frames += int(left)
        self._right_contact_frames += int(right)
        self._both_contact_frames += int(left and right)
        self._any_finger_contact_frames += int(left or right)

        self._step_count += 1

    def _sync_viewer(self, simulated_steps: int) -> None:
        if self.viewer is None:
            return

        if not self.viewer.is_running():
            raise RuntimeError("MuJoCo viewer was closed.")

        self.viewer.sync()

    def _step_simulation(self, steps: int) -> None:
        count = int(steps)
        if count < 0:
            raise ValueError("steps must be non-negative")

        batch_size = VIEWER_BATCH_SIZE
        batch_start = time.perf_counter()

        for index in range(count):
            mujoco.mj_step(self.model, self.data)
            self._sample_diagnostics()

            if self.viewer is not None and (
                (index + 1) % batch_size == 0
                or index == count - 1
            ):
                self._sync_viewer(batch_size)

                if REALTIME_RENDERING:
                    if (index + 1) % batch_size == 0:
                        simulated_duration = (
                            batch_size * self.model.opt.timestep
                        )
                    else:
                        simulated_duration = (
                            (index % batch_size + 1)
                            * self.model.opt.timestep
                        )

                    elapsed = time.perf_counter() - batch_start
                    remaining = simulated_duration - elapsed
                    if remaining > 0:
                        time.sleep(remaining)

                    batch_start = time.perf_counter()

    def _finger_positions(self) -> list[float]:
        return [
            float(self.data.qpos[address])
            for address in self.finger_qpos_adrs
        ]

    def _snapshot(self) -> dict[str, Any]:
        """Capture a complete, JSON-serializable robot and cube snapshot."""

        # ---------------------------------------------------------
        # Robot and cube positions
        # ---------------------------------------------------------

        cube = np.asarray(
            self.data.xpos[self.ids.cube_body],
            dtype=np.float64,
        ).copy()

        tcp = np.asarray(
            self.data.site_xpos[self.ids.tcp_site],
            dtype=np.float64,
        ).copy()

        # ---------------------------------------------------------
        # Panda arm joint state
        # ---------------------------------------------------------

        arm_joint_positions = np.asarray(
            [
                self.data.qpos[address]
                for address in self.arm_qpos_adrs
            ],
            dtype=np.float64,
        )

        arm_joint_velocities = np.asarray(
            [
                self.data.qvel[address]
                for address in self.arm_dof_adrs
            ],
            dtype=np.float64,
        )

        if arm_joint_positions.shape != (7,):
            raise RuntimeError(
                "Expected seven Panda arm joint positions, "
                f"got shape {arm_joint_positions.shape}."
            )

        if arm_joint_velocities.shape != (7,):
            raise RuntimeError(
                "Expected seven Panda arm joint velocities, "
                f"got shape {arm_joint_velocities.shape}."
            )

        if not (
                np.all(np.isfinite(arm_joint_positions))
                and np.all(np.isfinite(arm_joint_velocities))
        ):
            raise RuntimeError(
                "Non-finite Panda arm joint state detected."
            )

        # ---------------------------------------------------------
        # Finger contacts
        # ---------------------------------------------------------

        left, right = self._cube_finger_contacts()

        # ---------------------------------------------------------
        # Robot and cube orientations
        # ---------------------------------------------------------

        hand_xmat = (
            self.data.xmat[self.ids.hand_body]
            .reshape(3, 3)
            .copy()
        )

        cube_xmat = (
            self.data.xmat[self.ids.cube_body]
            .reshape(3, 3)
            .copy()
        )

        jaw_axis = hand_xmat[:, 1].copy()
        cube_x_axis = cube_xmat[:, 0].copy()
        cube_y_axis = cube_xmat[:, 1].copy()

        # ---------------------------------------------------------
        # Horizontal alignment
        # ---------------------------------------------------------

        jaw_xy = jaw_axis[:2]
        cube_x_xy = cube_x_axis[:2]
        cube_y_xy = cube_y_axis[:2]

        jaw_xy_norm = float(np.linalg.norm(jaw_xy))
        cube_x_xy_norm = float(np.linalg.norm(cube_x_xy))
        cube_y_xy_norm = float(np.linalg.norm(cube_y_xy))

        align_x = (
            abs(
                float(
                    np.dot(jaw_xy, cube_x_xy)
                    / (jaw_xy_norm * cube_x_xy_norm)
                )
            )
            if jaw_xy_norm > 1e-9 and cube_x_xy_norm > 1e-9
            else 0.0
        )

        align_y = (
            abs(
                float(
                    np.dot(jaw_xy, cube_y_xy)
                    / (jaw_xy_norm * cube_y_xy_norm)
                )
            )
            if jaw_xy_norm > 1e-9 and cube_y_xy_norm > 1e-9
            else 0.0
        )

        align_x_3d = abs(
            float(np.dot(jaw_axis, cube_x_axis))
        )

        align_y_3d = abs(
            float(np.dot(jaw_axis, cube_y_axis))
        )

        # ---------------------------------------------------------
        # Cube-finger contact geometry
        # ---------------------------------------------------------

        contact_points: list[dict[str, Any]] = []

        for contact_index in range(self.data.ncon):
            contact = self.data.contact[contact_index]

            geom1 = int(contact.geom1)
            geom2 = int(contact.geom2)

            if geom1 == self.ids.cube_geom:
                other_geom = geom2
            elif geom2 == self.ids.cube_geom:
                other_geom = geom1
            else:
                continue

            other_body = int(
                self.model.geom_bodyid[other_geom]
            )

            if other_body == self.ids.left_finger_body:
                finger_name = "left"
            elif other_body == self.ids.right_finger_body:
                finger_name = "right"
            else:
                continue

            point = np.asarray(
                contact.pos,
                dtype=np.float64,
            ).copy()

            relative_world = point - cube
            relative_local = cube_xmat.T @ relative_world

            contact_points.append(
                {
                    "finger": finger_name,
                    "position": point.astype(float).tolist(),
                    "relative_to_cube_center": (
                        relative_world.astype(float).tolist()
                    ),
                    "relative_to_cube_local": (
                        relative_local.astype(float).tolist()
                    ),
                    "distance": float(contact.dist),
                }
            )

        # ---------------------------------------------------------
        # Snapshot
        # ---------------------------------------------------------

        return {
            # Robot TCP
            "tcp_position": tcp.astype(float).tolist(),

            # Panda arm state: important for post-grasp IK diagnosis
            "arm_joint_positions": (
                arm_joint_positions.astype(float).tolist()
            ),
            "arm_joint_velocities": (
                arm_joint_velocities.astype(float).tolist()
            ),

            # Cube state
            "cube_position": cube.astype(float).tolist(),
            "cube_goal_distance": self._cube_goal_distance(),
            "cube_height": float(cube[2]),
            "cube_max_lift": float(
                self._max_cube_height - self._initial_cube_height
            ),

            # Finger contact state
            "left_finger_contact": float(left),
            "right_finger_contact": float(right),
            "both_fingers_contact": float(left and right),
            "finger_joint_positions": self._finger_positions(),

            # Orientations
            "hand_quaternion_wxyz": (
                self.data.xquat[self.ids.hand_body]
                .astype(float)
                .tolist()
            ),
            "cube_quaternion_wxyz": (
                self.data.xquat[self.ids.cube_body]
                .astype(float)
                .tolist()
            ),

            # Gripper geometry
            "finger_closing_axis_world": (
                jaw_axis.astype(float).tolist()
            ),
            "jaw_axis_vertical_component": float(jaw_axis[2]),

            # Gripper-to-cube alignment
            "jaw_axis_alignment_with_cube_x": align_x,
            "jaw_axis_alignment_with_cube_y": align_y,
            "jaw_axis_alignment_with_cube_x_3d": align_x_3d,
            "jaw_axis_alignment_with_cube_y_3d": align_y_3d,

            # Contact point geometry
            "cube_finger_contact_points": contact_points,

            # Simulation diagnostics
            "step_count": float(self._step_count),
        }

    def _record_action(self, action_type: str, **details: Any) -> None:
        event = {
            "action": action_type,
            **self._snapshot(),
            **details,
        }
        self._action_trace.append(event)

    # ------------------------------------------------------------------
    # Inverse kinematics
    # ------------------------------------------------------------------


    def _solve_ik(
        self,
        target: np.ndarray,
        target_rotation: np.ndarray | None = None,
        iterations: int = 300,
        initial_qpos: np.ndarray | None = None,
    ) -> np.ndarray | None:
        """
        Multi-start damped least-squares inverse kinematics.

        Uses separate MuJoCo data and never modifies the real simulation.
        Retains the global best candidate in self.ik_data, even on failure.
        """

        target = np.asarray(target, dtype=np.float64)

        if target.shape != (3,) or not np.all(np.isfinite(target)):
            raise ValueError("IK target must be a finite 3D position.")

        if target_rotation is not None:
            target_rotation = np.asarray(
                target_rotation, dtype=np.float64
            )
            if (
                target_rotation.shape != (3, 3)
                or not np.all(np.isfinite(target_rotation))
            ):
                raise ValueError(
                    "IK target rotation must be a finite 3x3 matrix."
                )

        # Acceptance and strict convergence tolerances.
        position_tolerance = 0.025
        orientation_tolerance = 0.18
        strict_position_tolerance = 0.002
        strict_orientation_tolerance = 0.035

        # DLS parameters.
        damping_initial = 0.05
        damping_min = 0.005
        damping_max = 0.8
        max_joint_step = 0.06

        line_search_scales = (
            1.0,
            0.5,
            0.25,
            0.125,
            0.0625,
            0.03125,
        )

        # Initial configuration.
        if initial_qpos is None:
            base_q = np.asarray(
                [
                    self.data.qpos[address]
                    for address in self.arm_qpos_adrs
                ],
                dtype=np.float64,
            )
        else:
            base_q = np.asarray(
                initial_qpos, dtype=np.float64
            ).copy()

        if base_q.shape != (7,) or not np.all(np.isfinite(base_q)):
            raise ValueError(
                "initial_qpos must contain exactly seven finite "
                "arm joint positions."
            )

        joint_ranges = np.asarray(
            self.joint_ranges, dtype=np.float64
        )

        if joint_ranges.shape != (7, 2):
            raise ValueError(
                "Expected seven arm joint ranges with shape (7, 2)."
            )

        joint_lower = joint_ranges[:, 0] + 1e-6
        joint_upper = joint_ranges[:, 1] - 1e-6

        base_q = np.clip(base_q, joint_lower, joint_upper)

        # Deterministic multistart seeds.
        perturbations = [
            np.zeros(7),

            np.array([0.35, 0, 0, 0, 0, 0, 0]),
            np.array([-0.35, 0, 0, 0, 0, 0, 0]),

            np.array([0, 0.30, 0, 0, 0, 0, 0]),
            np.array([0, -0.30, 0, 0, 0, 0, 0]),

            np.array([0, 0, 0.35, 0, 0, 0, 0]),
            np.array([0, 0, -0.35, 0, 0, 0, 0]),

            np.array([0, 0, 0, 0.45, 0, 0, 0]),
            np.array([0, 0, 0, -0.45, 0, 0, 0]),

            np.array([0, 0, 0, 0, 0.35, 0, 0]),
            np.array([0, 0, 0, 0, -0.35, 0, 0]),

            np.array([0, 0, 0, 0, 0, 0.45, 0]),
            np.array([0, 0, 0, 0, 0, -0.45, 0]),

            np.array([0, 0, 0, 0, 0, 0, 0.35]),
            np.array([0, 0, 0, 0, 0, 0, -0.35]),

            np.array([0.25, 0.20, 0, 0.35, 0, 0, 0]),
            np.array([-0.25, -0.20, 0, -0.35, 0, 0, 0]),

            np.array([0, 0.20, 0, 0, 0, -0.40, 0]),
            np.array([0, -0.20, 0, 0, 0, 0.40, 0]),

            np.array([0, 0, 0.25, 0, 0.25, 0, 0.25]),
            np.array([0, 0, -0.25, 0, -0.25, 0, -0.25]),

            np.array([0, 0.20, 0.25, 0, 0.25, -0.30, 0.25]),
            np.array([0, -0.20, -0.25, 0, -0.25, 0.30, -0.25]),
        ]

        seeds = []
        seen_seeds = set()

        for perturbation in perturbations:
            candidate = np.clip(
                base_q + perturbation,
                joint_lower,
                joint_upper,
            )

            key = tuple(np.round(candidate, decimals=5))

            if key not in seen_seeds:
                seen_seeds.add(key)
                seeds.append(candidate.copy())

        # Global best candidate and its provenance.
        best_q = None
        best_score = float("inf")
        best_position_residual = float("inf")
        best_orientation_residual = float("inf")
        best_seed_index = -1

        total_iterations = 0
        accepted_updates = 0
        rejected_updates = 0

        def evaluate_configuration(q):
            for address, value in zip(self.arm_qpos_adrs, q):
                self.ik_data.qpos[address] = float(value)

            self.ik_data.qvel[:] = 0.0
            mujoco.mj_forward(self.model, self.ik_data)

            current_position = (
                self.ik_data.site_xpos[self.ids.tcp_site].copy()
            )

            position_error = target - current_position
            position_norm = float(np.linalg.norm(position_error))

            jacp = np.zeros(
                (3, self.model.nv), dtype=np.float64
            )
            jacr = np.zeros(
                (3, self.model.nv), dtype=np.float64
            )

            mujoco.mj_jacSite(
                self.model,
                self.ik_data,
                jacp,
                jacr,
                self.ids.tcp_site,
            )

            position_jacobian = jacp[:, self.arm_dof_adrs]

            normalized_position_error = (
                position_error / position_tolerance
            )

            normalized_position_jacobian = (
                position_jacobian / position_tolerance
            )

            if target_rotation is None:
                orientation_norm = 0.0
                rotation_error = None

                jacobian = normalized_position_jacobian
                error = normalized_position_error

            else:
                current_rotation = (
                    self.ik_data.site_xmat[self.ids.tcp_site]
                    .reshape(3, 3)
                    .copy()
                )

                rotation_error = _rotation_error_world(
                    target_rotation,
                    current_rotation,
                )

                orientation_norm = float(
                    np.linalg.norm(rotation_error)
                )

                normalized_orientation_error = (
                    rotation_error / orientation_tolerance
                )

                # Correct the world-frame angular Jacobian for the
                # SO(3) logarithmic rotation residual.
                angular_jacobian = jacr[:, self.arm_dof_adrs]

                so3_correction = _so3_right_jacobian_inverse(
                    rotation_error
                )

                corrected_angular_jacobian = (
                    so3_correction @ angular_jacobian
                )

                normalized_orientation_jacobian = (
                    corrected_angular_jacobian
                    / orientation_tolerance
                )

                jacobian = np.vstack(
                    [
                        normalized_position_jacobian,
                        normalized_orientation_jacobian,
                    ]
                )

                error = np.concatenate(
                    [
                        normalized_position_error,
                        normalized_orientation_error,
                    ]
                )

            score = float(np.dot(error, error))

            return {
                "score": score,
                "position_norm": position_norm,
                "orientation_norm": orientation_norm,
                "jacobian": jacobian,
                "error": error,
                "rotation_error": rotation_error,
            }

        def update_best(q, evaluation, seed_index):
            nonlocal best_q
            nonlocal best_score
            nonlocal best_position_residual
            nonlocal best_orientation_residual
            nonlocal best_seed_index

            if evaluation["score"] < best_score:
                best_score = float(evaluation["score"])

                best_position_residual = float(
                    evaluation["position_norm"]
                )

                best_orientation_residual = float(
                    evaluation["orientation_norm"]
                )

                best_seed_index = int(seed_index)

                best_q = np.asarray(
                    q, dtype=np.float64
                ).copy()

        # Multistart optimization.
        for seed_index, seed in enumerate(seeds):
            q = seed.copy()

            damping = damping_initial
            stagnant_iterations = 0

            seed_start_accepted = accepted_updates
            seed_start_rejected = rejected_updates

            seed_start_evaluation = evaluate_configuration(q)

            seed_best_score = float(
                seed_start_evaluation["score"]
            )

            seed_best_position = float(
                seed_start_evaluation["position_norm"]
            )

            seed_best_orientation = float(
                seed_start_evaluation["orientation_norm"]
            )

            if seed_index == 0:
                attempt_iterations = max(1, int(iterations))
            else:
                attempt_iterations = max(
                    100, int(iterations) // 2
                )

            seed_iterations = 0
            stop_reason = "iteration_limit"

            for iteration_index in range(attempt_iterations):
                total_iterations += 1
                seed_iterations += 1

                evaluation = evaluate_configuration(q)
                update_best(q, evaluation, seed_index)

                position_norm = float(
                    evaluation["position_norm"]
                )

                orientation_norm = float(
                    evaluation["orientation_norm"]
                )

                if evaluation["score"] < seed_best_score:
                    seed_best_score = float(
                        evaluation["score"]
                    )
                    seed_best_position = position_norm
                    seed_best_orientation = orientation_norm

                # Strict convergence.
                if (
                    position_norm <= strict_position_tolerance
                    and (
                        target_rotation is None
                        or orientation_norm
                        <= strict_orientation_tolerance
                    )
                ):
                    for address, value in zip(
                        self.arm_qpos_adrs, q
                    ):
                        self.ik_data.qpos[address] = float(value)

                    self.ik_data.qvel[:] = 0.0
                    mujoco.mj_forward(self.model, self.ik_data)

                    print(
                        f"[IK SEED {seed_index:02d}] SUCCESS "
                        f"iterations={seed_iterations} "
                        f"position={position_norm:.6f}m "
                        f"orientation="
                        f"{np.degrees(orientation_norm):.3f}deg"
                    )

                    return q.copy()

                jacobian = evaluation["jacobian"]
                error = evaluation["error"]

                system = (
                    jacobian @ jacobian.T
                    + damping**2
                    * np.eye(jacobian.shape[0])
                )

                try:
                    task_solution = np.linalg.solve(
                        system, error
                    )
                except np.linalg.LinAlgError:
                    task_solution = (
                        np.linalg.pinv(system) @ error
                    )

                delta = jacobian.T @ task_solution

                if not np.all(np.isfinite(delta)):
                    damping = min(
                        damping_max, damping * 2.0
                    )

                    rejected_updates += 1
                    stagnant_iterations += 1

                    if (
                        stagnant_iterations >= 15
                        and damping >= 0.4
                    ):
                        stop_reason = "non_finite_updates"
                        break

                    continue

                delta = np.clip(
                    delta,
                    -max_joint_step,
                    max_joint_step,
                )

                # Evaluate every line-search scale and retain the
                # best improving candidate.
                best_trial_q = None
                best_trial_evaluation = None

                for scale in line_search_scales:
                    trial_q = np.clip(
                        q + scale * delta,
                        joint_lower,
                        joint_upper,
                    )

                    trial_evaluation = evaluate_configuration(
                        trial_q
                    )

                    if (
                        trial_evaluation["score"]
                        < evaluation["score"] - 1e-10
                    ):
                        if (
                            best_trial_evaluation is None
                            or trial_evaluation["score"]
                            < best_trial_evaluation["score"]
                        ):
                            best_trial_q = trial_q.copy()
                            best_trial_evaluation = trial_evaluation

                accepted = best_trial_q is not None

                if accepted:
                    q = best_trial_q
                    accepted_updates += 1

                    update_best(
                        q,
                        best_trial_evaluation,
                        seed_index,
                    )

                    if (
                        best_trial_evaluation["score"]
                        < seed_best_score
                    ):
                        seed_best_score = float(
                            best_trial_evaluation["score"]
                        )

                        seed_best_position = float(
                            best_trial_evaluation["position_norm"]
                        )

                        seed_best_orientation = float(
                            best_trial_evaluation["orientation_norm"]
                        )

                    damping = max(
                        damping_min, damping * 0.7
                    )

                    stagnant_iterations = 0

                else:
                    rejected_updates += 1

                    damping = min(
                        damping_max, damping * 2.0
                    )

                    stagnant_iterations += 1

                if (
                    stagnant_iterations >= 15
                    and damping >= 0.4
                ):
                    stop_reason = "stagnation"
                    break

            # Evaluate the final state reached by this seed.
            seed_end_evaluation = evaluate_configuration(q)

            update_best(
                q, seed_end_evaluation, seed_index
            )

            if (
                seed_end_evaluation["score"]
                < seed_best_score
            ):
                seed_best_score = float(
                    seed_end_evaluation["score"]
                )

                seed_best_position = float(
                    seed_end_evaluation["position_norm"]
                )

                seed_best_orientation = float(
                    seed_end_evaluation["orientation_norm"]
                )

            accepted_this_seed = (
                accepted_updates - seed_start_accepted
            )

            rejected_this_seed = (
                rejected_updates - seed_start_rejected
            )

            print(
                f"[IK SEED {seed_index:02d}] "
                f"stop={stop_reason} "
                f"iterations={seed_iterations} "
                f"accepted={accepted_this_seed} "
                f"rejected={rejected_this_seed} "
                f"best_position={seed_best_position:.6f}m "
                f"best_orientation="
                f"{np.degrees(seed_best_orientation):.3f}deg "
                f"best_score={seed_best_score:.6f} "
                f"final_position="
                f"{seed_end_evaluation['position_norm']:.6f}m "
                f"final_orientation="
                f"{np.degrees(seed_end_evaluation['orientation_norm']):.3f}deg "
                f"final_damping={damping:.5f}"
            )

        # Restore the global best candidate into ik_data.
        if best_q is None:
            print("[IK GLOBAL] No finite candidate was produced.")
            return None

        for address, value in zip(
            self.arm_qpos_adrs, best_q
        ):
            self.ik_data.qpos[address] = float(value)

        self.ik_data.qvel[:] = 0.0
        mujoco.mj_forward(self.model, self.ik_data)

        # Independently measure residuals after restoring best_q.
        actual_position = (
            self.ik_data.site_xpos[self.ids.tcp_site].copy()
        )

        position_residual = float(
            np.linalg.norm(actual_position - target)
        )

        if target_rotation is None:
            orientation_residual = 0.0
        else:
            actual_rotation = (
                self.ik_data.site_xmat[self.ids.tcp_site]
                .reshape(3, 3)
                .copy()
            )

            orientation_residual = float(
                np.linalg.norm(
                    _rotation_error_world(
                        target_rotation,
                        actual_rotation,
                    )
                )
            )

        position_ok = (
            position_residual <= position_tolerance
        )

        orientation_ok = (
            target_rotation is None
            or orientation_residual <= orientation_tolerance
        )

        final_accepted = bool(
            position_ok and orientation_ok
        )

        # This is the diagnostic block needed to resolve the
        # discrepancy between per-seed and final IK results.
        print("\n========== GLOBAL IK RESULT ==========")
        print(f"Best seed: {best_seed_index}")
        print(f"Best score: {best_score:.9f}")

        print(
            f"Stored best position residual: "
            f"{best_position_residual:.9f} m"
        )

        print(
            f"Stored best orientation residual: "
            f"{best_orientation_residual:.9f} rad "
            f"({np.degrees(best_orientation_residual):.4f} deg)"
        )

        print(
            f"Recomputed position residual: "
            f"{position_residual:.9f} m "
            f"(limit {position_tolerance:.9f} m)"
        )

        print(
            f"Recomputed orientation residual: "
            f"{orientation_residual:.9f} rad "
            f"({np.degrees(orientation_residual):.4f} deg; "
            f"limit {orientation_tolerance:.9f} rad / "
            f"{np.degrees(orientation_tolerance):.4f} deg)"
        )

        print(f"Position accepted: {position_ok}")
        print(f"Orientation accepted: {orientation_ok}")
        print(f"Final IK accepted: {final_accepted}")
        print("======================================\n")

        if final_accepted:
            return best_q.copy()

        return None


    def diagnose_ik(
            self,
            target: list[float] | np.ndarray,
            orientation_wxyz: list[float] | np.ndarray | None = None,
            initial_qpos: np.ndarray | None = None,
    ) -> dict[str, Any]:
        """
        Run inverse kinematics without moving or stepping the real simulation.

        Args:
            target:
                Desired TCP position [x, y, z] in world coordinates.

            orientation_wxyz:
                Optional desired TCP orientation as [w, x, y, z].

            initial_qpos:
                Optional initial Panda arm configuration containing exactly
                seven joint positions. If omitted, the current real arm
                configuration is used.

        Returns:
            Diagnostic information including:
                - Whether an acceptable IK solution was found.
                - Initial arm configuration.
                - Target and achieved TCP positions.
                - Position and orientation errors.
                - Target and achieved rotation matrices.
                - Accepted solution, if one exists.
                - Best candidate, even if acceptance failed.

        Important:
            The real simulation state (self.data) is never modified.
            IK calculations use the separate self.ik_data object.
        """

        # ---------------------------------------------------------
        # Validate target position
        # ---------------------------------------------------------

        target = np.asarray(
            target,
            dtype=np.float64,
        )

        if (
                target.shape != (3,)
                or not np.all(np.isfinite(target))
        ):
            raise ValueError(
                "IK diagnostic target must be a finite 3D position."
            )

        # ---------------------------------------------------------
        # Capture and validate initial arm configuration
        # ---------------------------------------------------------

        if initial_qpos is None:
            diagnostic_initial_qpos = np.asarray(
                [
                    self.data.qpos[address]
                    for address in self.arm_qpos_adrs
                ],
                dtype=np.float64,
            )
        else:
            diagnostic_initial_qpos = np.asarray(
                initial_qpos,
                dtype=np.float64,
            ).copy()

        if (
                diagnostic_initial_qpos.shape != (7,)
                or not np.all(np.isfinite(diagnostic_initial_qpos))
        ):
            raise ValueError(
                "initial_qpos must contain exactly seven finite "
                "arm joint positions."
            )

        # ---------------------------------------------------------
        # Validate optional target orientation
        # ---------------------------------------------------------

        target_rotation = None
        target_quaternion = None

        if orientation_wxyz is not None:
            target_quaternion = np.asarray(
                orientation_wxyz,
                dtype=np.float64,
            )

            if (
                    target_quaternion.shape != (4,)
                    or not np.all(np.isfinite(target_quaternion))
            ):
                raise ValueError(
                    "orientation_wxyz must contain four finite values."
                )

            quaternion_norm = float(
                np.linalg.norm(target_quaternion)
            )

            if quaternion_norm < 1e-12:
                raise ValueError(
                    "orientation_wxyz cannot be a zero quaternion."
                )

            target_quaternion = (
                    target_quaternion / quaternion_norm
            )

            target_rotation = _quat_wxyz_to_matrix(
                target_quaternion
            )

        # ---------------------------------------------------------
        # Preserve the real simulation state for verification
        # ---------------------------------------------------------

        real_qpos_before = self.data.qpos.copy()
        real_qvel_before = self.data.qvel.copy()
        real_time_before = float(self.data.time)

        # ---------------------------------------------------------
        # Run IK using the separate IK data object
        # ---------------------------------------------------------

        solution = self._solve_ik(
            target,
            target_rotation=target_rotation,
            initial_qpos=diagnostic_initial_qpos,
        )

        # The solver leaves its best candidate in ik_data.
        mujoco.mj_forward(
            self.model,
            self.ik_data,
        )

        # ---------------------------------------------------------
        # Measure achieved TCP pose
        # ---------------------------------------------------------

        actual_position = (
            self.ik_data.site_xpos[
                self.ids.tcp_site
            ].copy()
        )

        actual_rotation = (
            self.ik_data.site_xmat[
                self.ids.tcp_site
            ].reshape(3, 3).copy()
        )

        position_error = float(
            np.linalg.norm(
                actual_position - target
            )
        )

        if target_rotation is None:
            orientation_error = None
        else:
            orientation_error = float(
                np.linalg.norm(
                    _rotation_error_world(
                        target_rotation,
                        actual_rotation,
                    )
                )
            )

        # ---------------------------------------------------------
        # Extract best candidate joint configuration
        # ---------------------------------------------------------

        best_candidate_q = np.asarray(
            [
                self.ik_data.qpos[address]
                for address in self.arm_qpos_adrs
            ],
            dtype=np.float64,
        )

        # ---------------------------------------------------------
        # Verify that the real simulation was not modified
        # ---------------------------------------------------------

        real_state_unchanged = bool(
            np.array_equal(
                self.data.qpos,
                real_qpos_before,
            )
            and np.array_equal(
                self.data.qvel,
                real_qvel_before,
            )
            and float(self.data.time) == real_time_before
        )

        if not real_state_unchanged:
            raise RuntimeError(
                "IK diagnostic unexpectedly modified the real "
                "simulation state."
            )

        # ---------------------------------------------------------
        # Return complete diagnostic information
        # ---------------------------------------------------------

        return {
            "ik_found": bool(solution is not None),

            "position_only": bool(
                target_rotation is None
            ),

            "real_simulation_unchanged": (
                real_state_unchanged
            ),

            "initial_arm_joint_positions": (
                diagnostic_initial_qpos.astype(float).tolist()
            ),

            "target_position": (
                target.astype(float).tolist()
            ),

            "achieved_position": (
                actual_position.astype(float).tolist()
            ),

            "position_error": position_error,

            "target_orientation_wxyz": (
                None
                if target_quaternion is None
                else target_quaternion.astype(float).tolist()
            ),

            "target_rotation_matrix": (
                None
                if target_rotation is None
                else target_rotation.astype(float).tolist()
            ),

            "achieved_rotation_matrix": (
                actual_rotation.astype(float).tolist()
            ),

            "orientation_error_rad": orientation_error,

            "orientation_error_deg": (
                None
                if orientation_error is None
                else float(
                    np.degrees(orientation_error)
                )
            ),

            "solution_q": (
                None
                if solution is None
                else solution.astype(float).tolist()
            ),

            "best_candidate_q": (
                best_candidate_q.astype(float).tolist()
            ),
        }

    # ------------------------------------------------------------------
    # Motion execution
    # ------------------------------------------------------------------

    def _trajectory_sample(self) -> dict[str, Any]:
        cube = self.data.xpos[self.ids.cube_body].copy()
        tcp = self.data.site_xpos[self.ids.tcp_site].copy()
        left, right = self._cube_finger_contacts()

        arm_joint_positions = np.asarray(
            [
                self.data.qpos[address]
                for address in self.arm_qpos_adrs
            ],
            dtype=np.float64,
        )

        arm_joint_velocities = np.asarray(
            [
                self.data.qvel[address]
                for address in self.arm_dof_adrs
            ],
            dtype=np.float64,
        )

        return {
            "tcp_position": tcp.astype(float).tolist(),
            "arm_joint_positions": arm_joint_positions.tolist(),
            "arm_joint_velocities": arm_joint_velocities.tolist(),
            "cube_position": cube.astype(float).tolist(),
            "cube_height": float(cube[2]),
            "cube_goal_distance": self._cube_goal_distance(),
            "left_finger_contact": float(left),
            "right_finger_contact": float(right),
            "finger_joint_positions": self._finger_positions(),
        }

    def move_ee(
        self,
        position: list[float] | np.ndarray,
        steps: int = 500,
        orientation_wxyz: list[float] | np.ndarray | None = None,
    ) -> bool:
        """Move the TCP using IK and a quintic joint-space trajectory."""

        waypoint_index = self._move_count
        self._move_count += 1

        target = np.asarray(position, dtype=np.float64)

        target_rotation = None
        target_quaternion = None

        if orientation_wxyz is not None:
            target_quaternion = np.asarray(
                orientation_wxyz, dtype=np.float64
            )
            target_rotation = _quat_wxyz_to_matrix(target_quaternion)

        if target.shape != (3,) or not np.all(np.isfinite(target)):
            self._record_action(
                "move_ee",
                waypoint_index=waypoint_index,
                target_position=target.astype(float).tolist(),
                reached=0.0,
                tcp_error=-1.0,
                orientation_error_rad=-1.0,
                failure_reason="invalid_target",
            )
            return False

        q_target = self._solve_ik(
            target,
            target_rotation=target_rotation,
        )

        if q_target is None:
            self._record_action(
                "move_ee",
                waypoint_index=waypoint_index,
                target_position=target.astype(float).tolist(),
                target_orientation_wxyz=(
                    target_quaternion.tolist()
                    if target_quaternion is not None
                    else None
                ),
                reached=0.0,
                tcp_error=-1.0,
                orientation_error_rad=-1.0,
                failure_reason="ik_no_pose_solution",
            )
            return False

        start_q = np.asarray(
            [self.data.qpos[address] for address in self.arm_qpos_adrs],
            dtype=np.float64,
        )

        requested_steps = max(1, int(steps))
        tcp_distance = float(
            np.linalg.norm(
                self.data.site_xpos[self.ids.tcp_site] - target
            )
        )

        max_tcp_speed = 0.10
        speed_limited_steps = int(
            np.ceil(
                tcp_distance
                / max_tcp_speed
                / float(self.model.opt.timestep)
            )
        )

        executed_steps = max(requested_steps, speed_limited_steps, 1)
        sample_interval = max(1, executed_steps // 20)

        trajectory_samples: list[dict[str, Any]] = []

        batch_size = VIEWER_BATCH_SIZE
        viewer_batch_start = time.perf_counter()

        for step_index in range(1, executed_steps + 1):
            u = step_index / executed_steps

            blend = (
                10.0 * u**3
                - 15.0 * u**4
                + 6.0 * u**5
            )
            command = start_q + blend * (q_target - start_q)

            for actuator, value in zip(
                self.ids.arm_actuator_ids, command
            ):
                self.data.ctrl[actuator] = float(value)

            mujoco.mj_step(self.model, self.data)
            self._sample_diagnostics()

            if self.viewer is not None and (
                step_index % batch_size == 0
                or step_index == executed_steps
            ):
                if not self.viewer.is_running():
                    raise RuntimeError("MuJoCo viewer was closed.")

                self.viewer.sync()

                if REALTIME_RENDERING:
                    if step_index % batch_size == 0:
                        simulated_duration = (
                            batch_size * self.model.opt.timestep
                        )
                    else:
                        simulated_duration = (
                            (step_index % batch_size)
                            * self.model.opt.timestep
                        )

                    elapsed = (
                        time.perf_counter() - viewer_batch_start
                    )
                    remaining = simulated_duration - elapsed

                    if remaining > 0:
                        time.sleep(remaining)

                    viewer_batch_start = time.perf_counter()

            if (
                step_index % sample_interval == 0
                or step_index == executed_steps
            ):
                sample = self._trajectory_sample()
                sample["fraction"] = float(u)
                trajectory_samples.append(sample)

        actual = self.data.site_xpos[self.ids.tcp_site].copy()
        tcp_error = float(np.linalg.norm(actual - target))

        if target_rotation is None:
            orientation_error = -1.0
            orientation_ok = True
        else:
            actual_rotation = (
                self.data.site_xmat[self.ids.tcp_site]
                .reshape(3, 3)
                .copy()
            )
            orientation_error = float(
                np.linalg.norm(
                    _rotation_error_world(
                        target_rotation, actual_rotation
                    )
                )
            )
            orientation_ok = orientation_error < 0.18

        reached = bool(tcp_error < 0.04 and orientation_ok)

        if tcp_error >= 0.04:
            failure_reason = "tracking_error"
        elif not orientation_ok:
            failure_reason = "orientation_tracking_error"
        else:
            failure_reason = ""

        self._record_action(
            "move_ee",
            waypoint_index=waypoint_index,
            target_position=target.astype(float).tolist(),
            target_orientation_wxyz=(
                target_quaternion.tolist()
                if target_quaternion is not None
                else None
            ),
            reached=float(reached),
            tcp_error=tcp_error,
            orientation_error_rad=orientation_error,
            failure_reason=failure_reason,
            requested_steps=float(requested_steps),
            executed_steps=float(executed_steps),
            movement_duration_seconds=float(
                executed_steps * self.model.opt.timestep
            ),
            nominal_tcp_speed_mps=float(
                tcp_distance
                / (executed_steps * self.model.opt.timestep)
            ),
            trajectory_samples=trajectory_samples,
        )

        return reached

    def set_gripper(
        self,
        opened: bool,
        steps: int = 250,
    ) -> None:
        command = 255.0 if opened else 0.0
        self.data.ctrl[self.ids.gripper_actuator_id] = command
        self._step_simulation(steps)

        self._record_action(
            "set_gripper",
            opened=float(opened),
            gripper_command=command,
            left_contact_frames=float(self._left_contact_frames),
            right_contact_frames=float(self._right_contact_frames),
            both_contact_frames=float(self._both_contact_frames),
        )

    def wait(self, steps: int = 100) -> None:
        self._step_simulation(steps)
        self._record_action(
            "wait",
            requested_steps=float(steps),
        )

    def get_oracle_observation(self) -> dict[str, list[float]]:
        """Privileged observation for debugging only."""

        cube = self.data.xpos[self.ids.cube_body].copy()

        return {
            "source_position": cube.astype(float).tolist(),
            "target_position": self.target_position.astype(float).tolist(),
        }

    def metrics(self) -> dict[str, float]:
        cube = self.data.xpos[self.ids.cube_body].copy()
        horizontal_distance = self._cube_goal_distance()

        height_error = abs(
            float(cube[2] - self.target_position[2])
        )
        speed = float(
            np.linalg.norm(self.data.cvel[self.ids.cube_body][3:])
        )

        success = float(
            horizontal_distance < 0.055
            and height_error < 0.035
            and speed < 0.15
        )

        finger_positions = self._finger_positions()
        left, right = self._cube_finger_contacts()

        best_progress = (
            (
                self._initial_goal_distance - self._best_goal_distance
            ) / self._initial_goal_distance
            if self._initial_goal_distance > 1e-9
            else 0.0
        )

        best_elevated_progress = (
            (
                self._initial_goal_distance
                - self._best_elevated_goal_distance
            ) / self._initial_goal_distance
            if (
                self._initial_goal_distance > 1e-9
                and self._elevated_sample_count
            )
            else 0.0
        )

        result = {
            "success": success,
            "goal_distance": float(horizontal_distance),
            "height_error": float(height_error),
            "cube_speed": float(speed),
            "cube_height": float(cube[2]),
            "max_cube_height": float(self._max_cube_height),
            "max_cube_lift": float(
                self._max_cube_height - self._initial_cube_height
            ),
            "max_goal_progress": float(best_progress),
            "max_elevated_goal_progress": float(
                best_elevated_progress
            ),
            "elevated_sample_count": float(
                self._elevated_sample_count
            ),
            "left_finger_contact_frames": float(
                self._left_contact_frames
            ),
            "right_finger_contact_frames": float(
                self._right_contact_frames
            ),
            "both_finger_contact_frames": float(
                self._both_contact_frames
            ),
            "any_finger_contact_frames": float(
                self._any_finger_contact_frames
            ),
            "grasp_contact_detected": float(
                self._both_contact_frames > 0
            ),
            "cube_lift_detected": float(
                self._max_cube_height
                > self._initial_cube_height + 0.015
            ),
            "left_finger_contact_now": float(left),
            "right_finger_contact_now": float(right),
            "final_finger_joint_1": float(finger_positions[0]),
            "final_finger_joint_2": float(finger_positions[1]),
            "final_gripper_width_estimate": float(
                sum(finger_positions)
            ),
            "simulation_steps": float(self._step_count),
        }

        for index in range(5):
            move_events = [
                event
                for event in self._action_trace
                if (
                    event["action"] == "move_ee"
                    and event.get("waypoint_index") == index
                )
            ]

            if move_events:
                event = move_events[-1]

                result[f"waypoint_{index}_reached"] = float(
                    event.get("reached", 0.0)
                )
                result[f"waypoint_{index}_tcp_error"] = float(
                    event.get("tcp_error", 0.0)
                )
                result[f"waypoint_{index}_cube_height"] = float(
                    event.get("cube_height", cube[2])
                )
                result[
                    f"waypoint_{index}_cube_goal_distance"
                ] = float(
                    event.get("cube_goal_distance", horizontal_distance)
                )
                result[
                    f"waypoint_{index}_orientation_error_rad"
                ] = float(
                    event.get("orientation_error_rad", -1.0)
                )
            else:
                result[f"waypoint_{index}_reached"] = 0.0
                result[f"waypoint_{index}_tcp_error"] = -1.0
                result[f"waypoint_{index}_cube_height"] = -1.0
                result[f"waypoint_{index}_cube_goal_distance"] = -1.0
                result[f"waypoint_{index}_orientation_error_rad"] = -1.0

        return result

    def diagnostics(self) -> dict[str, Any]:
        return {
            "action_trace": [
                dict(event) for event in self._action_trace
            ],
            "metrics": self.metrics(),
        }

    def close(self) -> None:
        if self.viewer is not None:
            self.viewer.close()
            self.viewer = None


class OracleRobotAPI:
    """Restricted debug API with oracle-backed perception."""

    def __init__(self, env: PandaPickPlaceEnv) -> None:
        self._env = env

    def get_observation(self) -> dict[str, list[float]]:
        return self._env.get_oracle_observation()

    def move_ee(
        self,
        position: list[float],
        steps: int = 500,
        orientation_wxyz: list[float] | None = None,
    ) -> bool:
        return self._env.move_ee(
            position,
            steps=steps,
            orientation_wxyz=orientation_wxyz,
        )

    def set_gripper(self, opened: bool, steps: int = 250) -> None:
        self._env.set_gripper(opened, steps=steps)

    def wait(self, steps: int = 100) -> None:
        self._env.wait(steps=steps)
