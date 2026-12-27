from __future__ import annotations

import copy

import numpy as np
import mujoco

from .config import MTCTCConfig
from .scene import build_mtctc_model, sample_layout
import mujoco_env as panda_base


class MTCTCEnv:
    """MuJoCo environment for Multi-Table Colored Tower Construction.

    The agent should receive only the AgentRobotAPI defined in agent.py.
    oracle_state() is reserved for evaluation.

    Debug pick-and-place traces are internal diagnostics. They are not
    returned by get_observation() and are not exposed to the policy.
    """

    def __init__(self, cfg=None, render=False):
        self.cfg = cfg or MTCTCConfig()
        self.render = render
        self.viewer = None

        self.model, self.scene_ids = build_mtctc_model(self.cfg)
        self.data = mujoco.MjData(self.model)
        self.ik_data = mujoco.MjData(self.model)

        self.arm_joint_ids = self.scene_ids["arm_joints"]
        self.arm_actuator_ids = self.scene_ids["arm_actuators"]
        self.finger_joint_ids = self.scene_ids["finger_joints"]
        self.gripper_actuator_id = self.scene_ids["gripper_actuator"]
        self.tcp_site = self.scene_ids["tcp"]

        self.arm_qpos_adrs = [
            int(self.model.jnt_qposadr[j]) for j in self.arm_joint_ids
        ]
        self.arm_dof_adrs = [
            int(self.model.jnt_dofadr[j]) for j in self.arm_joint_ids
        ]
        self.finger_qpos_adrs = [
            int(self.model.jnt_qposadr[j]) for j in self.finger_joint_ids
        ]
        self.joint_ranges = [
            self.model.jnt_range[j].copy() for j in self.arm_joint_ids
        ]

        self._base = panda_base.PandaPickPlaceEnv
        self._install_controller_fields()

        self.renderer = mujoco.Renderer(
            self.model,
            height=self.cfg.image_height,
            width=self.cfg.image_width,
        )

        self.cube_states = []

        # Internal diagnostic state. This is never included in observations.
        self._debug_pick_place_trace = []
        self._debug_active_cube_index = None
        self._debug_active_job = None

        self.reset(self.cfg.seed)

    def _install_controller_fields(self):
        """Install the field names expected by the existing Panda controller."""
        ids = type("Ids", (), {})()

        ids.tcp_site = self.tcp_site
        ids.hand_body = int(
            mujoco.mj_name2id(
                self.model, mujoco.mjtObj.mjOBJ_BODY, "hand"
            )
        )
        ids.cube_joint = int(
            mujoco.mj_name2id(
                self.model, mujoco.mjtObj.mjOBJ_JOINT, "cube_red_00_free"
            )
        )
        ids.arm_joint_ids = self.arm_joint_ids
        ids.arm_actuator_ids = self.arm_actuator_ids
        ids.gripper_actuator_id = self.gripper_actuator_id
        ids.finger_joint_ids = self.finger_joint_ids
        ids.left_finger_body = self.scene_ids["left_finger"]
        ids.right_finger_body = self.scene_ids["right_finger"]
        ids.cube_body = self.scene_ids["cubes"][0]["body"]
        ids.cube_geom = self.scene_ids["cubes"][0]["geom"]
        ids.target_body = -1

        # The legacy controller expects self.ids to have these attributes.
        self.ids = ids

        self.source_position = np.array(
            [0.5, -0.2, self.cfg.table_top + self.cfg.cube_half]
        )
        self.target_position = np.array(
            [0.5, 0.2, self.cfg.table_top + self.cfg.cube_half]
        )

        self._base._reset_diagnostics(self)

    def _cube_meta(self):
        """Return metadata in the same order as sample_layout()."""
        return self.scene_ids["cubes"]

    # ------------------------------------------------------------------
    # Multi-cube contact diagnostics
    # ------------------------------------------------------------------

    def _reset_multi_cube_contact_diagnostics(self):
        """Reset contact statistics and debug trace for every cube."""
        self._cube_contact_frame_counts = [
            {"left": 0, "right": 0, "both": 0, "any": 0}
            for _ in self._cube_meta()
        ]

        self._cube_contact_current = [
            {"left": False, "right": False}
            for _ in self._cube_meta()
        ]

        self._cube_geom_to_index = {
            int(meta["geom"]): index
            for index, meta in enumerate(self._cube_meta())
        }

        self._last_raw_cube_contacts = []

        self._debug_pick_place_trace = []
        self._debug_active_cube_index = None
        self._debug_active_job = None

    def _sample_multi_cube_contacts(self):
        contacts = [
            {"left": False, "right": False}
            for _ in self._cube_meta()
        ]

        left_body = int(self.ids.left_finger_body)
        right_body = int(self.ids.right_finger_body)

        raw_cube_contacts = []

        for contact_index in range(self.data.ncon):
            contact = self.data.contact[contact_index]

            geom1 = int(contact.geom1)
            geom2 = int(contact.geom2)

            body1 = int(self.model.geom_bodyid[geom1])
            body2 = int(self.model.geom_bodyid[geom2])

            if (
                geom1 in self._cube_geom_to_index
                or geom2 in self._cube_geom_to_index
            ):
                raw_cube_contacts.append({
                    "geom1": geom1,
                    "geom2": geom2,
                    "body1": body1,
                    "body2": body2,
                })

            if geom1 in self._cube_geom_to_index:
                cube_index = self._cube_geom_to_index[geom1]
                other_body = body2
            elif geom2 in self._cube_geom_to_index:
                cube_index = self._cube_geom_to_index[geom2]
                other_body = body1
            else:
                continue

            if other_body == left_body:
                contacts[cube_index]["left"] = True
            elif other_body == right_body:
                contacts[cube_index]["right"] = True

        for index, state in enumerate(contacts):
            left = state["left"]
            right = state["right"]

            counts = self._cube_contact_frame_counts[index]
            counts["left"] += int(left)
            counts["right"] += int(right)
            counts["both"] += int(left and right)
            counts["any"] += int(left or right)

        self._cube_contact_current = contacts
        self._last_raw_cube_contacts = raw_cube_contacts

    def _sample_diagnostics(self):
        """Preserve legacy diagnostics and additionally track all cubes."""
        self._base._sample_diagnostics(self)
        self._sample_multi_cube_contacts()

    def cube_contact_diagnostics(self):
        """Return contact statistics for every cube.

        This is evaluator/debugging information, not an agent observation.
        """
        result = []

        for index, meta in enumerate(self._cube_meta()):
            current = self._cube_contact_current[index]
            counts = self._cube_contact_frame_counts[index]

            result.append({
                "object_id": meta["name"],
                "color": meta["color"],
                "left_contact_now": current["left"],
                "right_contact_now": current["right"],
                "both_contacts_now": (
                    current["left"] and current["right"]
                ),
                "left_contact_frames": counts["left"],
                "right_contact_frames": counts["right"],
                "both_contact_frames": counts["both"],
                "any_contact_frames": counts["any"],
            })

        return result

    # ------------------------------------------------------------------
    # Pick-and-place debug trace
    # ------------------------------------------------------------------

    def begin_debug_job(self, color, source_xy, job=None):
        """Select the intended cube internally and record before_grasp.

        The selection uses the actual scene state only for diagnostics.
        No actual cube position is returned to the agent.
        """
        color = str(color).lower()
        source_xy = np.asarray(source_xy, dtype=float).reshape(-1)

        if source_xy.size < 2:
            raise ValueError("source_xy must contain at least x and y.")

        candidates = []

        for index, meta in enumerate(self._cube_meta()):
            if str(meta["color"]).lower() != color:
                continue

            body_id = int(meta["body"])
            actual_xy = np.asarray(
                self.data.xpos[body_id][:2],
                dtype=float,
            )
            distance = float(np.linalg.norm(actual_xy - source_xy[:2]))

            candidates.append((distance, index))

        if not candidates:
            self._debug_active_cube_index = None
            self._debug_active_job = copy.deepcopy(job)
            print(
                f"[PICK DEBUG] WARNING: no cube with color={color!r} "
                "was found."
            )
            return

        candidates.sort(key=lambda item: item[0])
        source_distance, cube_index = candidates[0]

        self._debug_active_cube_index = int(cube_index)
        self._debug_active_job = copy.deepcopy(job)

        meta = self._cube_meta()[cube_index]

        if source_distance > 0.08:
            print(
                "[PICK DEBUG] WARNING: selected cube is relatively far "
                f"from detected source: {source_distance:.4f} m"
            )

        self._record_debug_checkpoint(
            stage="before_grasp",
            source_distance=source_distance,
        )

    def debug_checkpoint(self, stage, job=None):
        """Record a checkpoint for the currently selected cube."""
        self._record_debug_checkpoint(
            stage=str(stage),
            job=job,
        )

    def _record_debug_checkpoint(
            self,
            stage,
            source_distance=None,
            job=None,
    ):
        """Record a detailed diagnostic checkpoint for the selected cube."""

        index = self._debug_active_cube_index

        if index is None:
            print(
                f"[PICK DEBUG] Skipping {stage}: no active cube selected."
            )
            return

        meta = self._cube_meta()[index]
        body_id = int(meta["body"])

        # Cube state.
        position = np.asarray(
            self.data.xpos[body_id],
            dtype=float,
        ).copy()

        quaternion = np.asarray(
            self.data.xquat[body_id],
            dtype=float,
        ).copy()

        # Robot arm state: seven Panda joints.
        arm_joint_positions = np.asarray(
            self.data.qpos[self.arm_qpos_adrs],
            dtype=float,
        ).copy()

        arm_joint_velocities = np.asarray(
            self.data.qvel[self.arm_dof_adrs],
            dtype=float,
        ).copy()

        # Current and cumulative finger contacts.
        current_contacts = self._cube_contact_current[index]
        contact_counts = self._cube_contact_frame_counts[index]

        finger_contact_now = {
            "left": bool(current_contacts["left"]),
            "right": bool(current_contacts["right"]),
            "both": bool(
                current_contacts["left"]
                and current_contacts["right"]
            ),
        }

        # Construct diagnostic record.
        record = {
            "stage": str(stage),

            "object_id": str(meta["name"]),
            "color": str(meta["color"]),

            "job": copy.deepcopy(
                job if job is not None else self._debug_active_job
            ),

            "sim_time": float(self.data.time),
            "sim_steps": int(getattr(self, "_step_count", 0)),

            # Cube pose.
            "position": position.tolist(),
            "quaternion_wxyz": quaternion.tolist(),

            # Robot arm configuration.
            "arm_joint_positions": arm_joint_positions.tolist(),
            "arm_joint_velocities": arm_joint_velocities.tolist(),

            # Gripper contacts.
            "finger_contact_now": finger_contact_now,
            "finger_contact_frames": dict(contact_counts),

            # Total contacts in the simulation.
            "ncon": int(self.data.ncon),
        }

        if source_distance is not None:
            record["detected_source_distance"] = float(source_distance)

        self._debug_pick_place_trace.append(record)

        # Terminal diagnostic output.
        print(
            f"\n[PICK DEBUG] {stage}"
            f"\n  cube: {record['object_id']} ({record['color']})"
            f"\n  cube position: "
            f"[{position[0]:.4f}, {position[1]:.4f}, {position[2]:.4f}]"
            f"\n  arm joints: "
            f"{np.array2string(arm_joint_positions, precision=4)}"
            f"\n  arm velocities: "
            f"{np.array2string(arm_joint_velocities, precision=4)}"
            f"\n  finger contact now: "
            f"left={finger_contact_now['left']}, "
            f"right={finger_contact_now['right']}"
            f"\n  cumulative contact frames: "
            f"left={contact_counts['left']}, "
            f"right={contact_counts['right']}, "
            f"both={contact_counts['both']}"
            f"\n  simulation time: {self.data.time:.3f}s"
            f"\n  total contacts in scene: {self.data.ncon}"
        )

    def end_debug_job(self):
        """Clear the active cube selection without deleting its trace."""
        self._debug_active_cube_index = None
        self._debug_active_job = None

    def get_debug_pick_place_trace(self):
        """Return a copy of the diagnostic trace for terminal/debug use."""
        return copy.deepcopy(self._debug_pick_place_trace)

    # ------------------------------------------------------------------
    # Reset and observations
    # ------------------------------------------------------------------

    def reset(self, seed=None):
        seed = self.cfg.seed if seed is None else int(seed)

        # Reset the robot and simulation to the valid Panda keyframe.
        if self.model.nkey > 0:
            mujoco.mj_resetDataKeyframe(
                self.model,
                self.data,
                0,
            )
        else:
            mujoco.mj_resetData(self.model, self.data)

        # Synchronize arm actuator controls with joint positions.
        self.data.ctrl[self.arm_actuator_ids] = (
            self.data.qpos[self.arm_qpos_adrs]
        )

        # Generate a new randomized cube layout.
        self.cube_states = sample_layout(self.cfg, seed)

        # Apply cube positions and orientations.
        for meta, state in zip(self._cube_meta(), self.cube_states):
            qpos = meta["qpos"]

            self.data.qpos[qpos:qpos + 3] = state["position"]

            yaw = float(state["yaw"])
            self.data.qpos[qpos + 3:qpos + 7] = [
                np.cos(yaw / 2.0),
                0.0,
                0.0,
                np.sin(yaw / 2.0),
            ]

            dof = meta["dof"]
            self.data.qvel[dof:dof + 6] = 0.0

        # Update simulation-derived positions and contacts.
        mujoco.mj_forward(self.model, self.data)
        self._reset_multi_cube_contact_diagnostics()

        self.source_position = np.asarray(
            self.cube_states[0]["position"],
            dtype=float,
        )

        self.target_position = np.array([
            0.5,
            0.0,
            self.cfg.table_top + self.cfg.cube_half,
        ])

        self._base._reset_diagnostics(self)

        return self.observe_rgb()

    def observe_rgb(self):
        self.renderer.update_scene(self.data, camera="overview")
        return self.renderer.render().copy()

    def get_observation(self):
        # Deliberately excludes oracle state and debug trace.
        return {
            "rgb": self.observe_rgb(),
            "step_count": int(getattr(self, "_step_count", 0)),
        }

    # ------------------------------------------------------------------
    # Existing Panda controller methods
    # ------------------------------------------------------------------

    def move_ee(self, position, steps=360, orientation_wxyz=None):
        return self._base.move_ee(
            self,
            position,
            steps=steps,
            orientation_wxyz=orientation_wxyz,
        )

    def set_gripper(self, opened, steps=180):
        return self._base.set_gripper(
            self,
            opened=opened,
            steps=steps,
        )

    def wait(self, steps=100):
        return self._base.wait(self, steps=steps)

    def _step_simulation(self, steps):
        return self._base._step_simulation(self, steps)

    def _record_action(self, *args, **kwargs):
        return self._base._record_action(self, *args, **kwargs)

    def _cube_finger_contacts(self):
        return self._base._cube_finger_contacts(self)

    def _cube_goal_distance(self):
        return self._base._cube_goal_distance(self)

    def _sync_viewer(self, simulated_steps):
        return self._base._sync_viewer(self, simulated_steps)

    def _finger_positions(self):
        return self._base._finger_positions(self)

    def _snapshot(self):
        return self._base._snapshot(self)

    def _solve_ik(self, *args, **kwargs):
        return self._base._solve_ik(self, *args, **kwargs)

    def _trajectory_sample(self):
        return self._base._trajectory_sample(self)

    # ------------------------------------------------------------------
    # Metrics and evaluator-only state
    # ------------------------------------------------------------------

    def metrics(self):
        return {
            "sim_steps": float(getattr(self, "_step_count", 0)),
            "moves": float(getattr(self, "_move_count", 0)),
        }

    def oracle_state(self):
        """Exact state for evaluator use only. Never pass this to the agent."""
        result = []

        for meta, initial in zip(self._cube_meta(), self.cube_states):
            body_id = meta["body"]

            result.append({
                "object_id": meta["name"],
                "color": meta["color"],
                "position": self.data.xpos[body_id].copy().tolist(),
                "quaternion_wxyz": self.data.xquat[body_id].copy().tolist(),
                "initial_table": int(initial["table"]),
            })

        return result

    def diagnose_ik(self, target, orientation_wxyz=None, initial_qpos=None):
        return self._base.diagnose_ik(
            self,
            target,
            orientation_wxyz=orientation_wxyz,
            initial_qpos=initial_qpos,
        )

    def close(self):
        if getattr(self, "renderer", None) is not None:
            self.renderer.close()
            self.renderer = None

        if self.viewer is not None:
            self.viewer.close()
            self.viewer = None