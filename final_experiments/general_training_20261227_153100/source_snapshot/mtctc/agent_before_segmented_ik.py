
from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .yolo_perception import YOLOPerception
from .planning import assign_colors, order_objects, tower_position_xy
from .evolved_manipulation import get_motion_parameters
from .placement_geometry import (
    find_tower_top_detection,
    plan_next_placement,
)


# =====================================================================
# Robot and camera configuration
# =====================================================================

HAND_ORIENTATION = [
    0.0,
    0.7071067811865476,
    0.7071067811865476,
    0.0,
]

OBSERVATION_POSE = np.array([0.18, 0.0, 0.65], dtype=float)

OBSERVATION_RETREAT_HEIGHT = 0.20
OBSERVATION_WAIT_STEPS = 150

CAMERA_Z = 1.85


# =====================================================================
# Initial perception
# =====================================================================

INITIAL_SCAN_FRAMES = 5
INITIAL_SCAN_WAIT_STEPS = 60

DETECTION_FUSION_DISTANCE = 0.022
MIN_DETECTION_AREA = 60
MIN_DETECTION_CONFIDENCE = 0.25


# =====================================================================
# Grasp verification
# =====================================================================

GRASP_VERIFY_FRAMES = 3
GRASP_VERIFY_WAIT_STEPS = 50

GRASP_SOURCE_RADIUS = 0.040
MIN_GRASP_ABSENT_FRAMES = 2


# =====================================================================
# Tower verification
# =====================================================================

TOWER_VERIFY_FRAMES = 3
TOWER_VERIFY_WAIT_STEPS = 60

MIN_TOWER_VERIFY_FRAMES = 2

TOWER_MAX_CENTER_VARIATION = 0.020

TOWER_AREA_SAFETY_FACTOR = 0.92
TOWER_MIN_AREA_GROWTH = 1.02


# =====================================================================
# Geometry-aware manipulation
# =====================================================================

MIN_CARRY_CLEARANCE = 0.045

TOWER_MAX_TARGET_CENTER_ERROR = 0.025

TOWER_YAW_TOLERANCE = np.deg2rad(12.0)

MIN_YAW_CONFIDENCE = 0.25

# Mechanical calibration:
# This offset depends on the relationship between the YOLO yaw
# convention and the gripper's physical closing axis.
#
# If the gripper closes along the perpendicular cube axis,
# try MTCTC_GRASP_YAW_OFFSET=1.57079632679.
GRASP_YAW_OFFSET = float(
    os.getenv("MTCTC_GRASP_YAW_OFFSET", "0.0")
)

# A square cube has equivalent orientations every 90 degrees.
CUBE_YAW_PERIOD = np.pi / 2.0

# Long Cartesian motions are decomposed into short IK targets. Each
# waypoint is solved from the robot's latest configuration, which can
# avoid asking the IK solver to jump directly to a distant pose.
MAX_CARTESIAN_SEGMENT = float(
    os.getenv("MTCTC_MAX_CARTESIAN_SEGMENT", "0.035")
)
MIN_SEGMENT_STEPS = int(
    os.getenv("MTCTC_MIN_SEGMENT_STEPS", "80")
)


# =====================================================================
# Restricted robot API
# =====================================================================

class AgentRobotAPI:
    """Restricted interface available to the policy.

    The policy receives:
      - RGB camera observations
      - robot movement commands
      - public task configuration

    It does not receive MuJoCo model/data or oracle state.

    Debug methods are trigger-only and do not return physical state.
    """

    def __init__(self, env):
        self._env = env
        self.cfg = env.cfg

    def observe_rgb(self):
        return self._env.observe_rgb()

    def move_ee(
        self,
        position,
        steps=None,
        orientation_wxyz=None,
    ):
        if steps is None:
            steps = self.cfg.move_steps

        return self._env.move_ee(
            position,
            steps=steps,
            orientation_wxyz=orientation_wxyz,
        )

    def set_gripper(self, opened, steps=None):
        if steps is None:
            steps = self.cfg.gripper_steps

        return self._env.set_gripper(
            opened,
            steps=steps,
        )

    def wait(self, steps=100):
        return self._env.wait(steps=steps)

    # -------------------------------------------------------------
    # Internal diagnostic triggers
    # -------------------------------------------------------------

    def begin_debug_job(self, color, source_xy, job=None):
        method = getattr(
            self._env,
            "begin_debug_job",
            None,
        )

        if callable(method):
            method(
                color=color,
                source_xy=source_xy,
                job=job,
            )

    def debug_checkpoint(self, stage, job=None):
        method = getattr(
            self._env,
            "debug_checkpoint",
            None,
        )

        if callable(method):
            method(
                stage=stage,
                job=job,
            )

    def end_debug_job(self):
        method = getattr(
            self._env,
            "end_debug_job",
            None,
        )

        if callable(method):
            method()


# =====================================================================
# MTCTC agent
# =====================================================================

class MTCTCAgent:
    """Camera-driven MTCTC reference agent.

    Policy inputs:
      - RGB camera observations
      - restricted robot API
      - public task configuration

    The policy does not access:
      - MuJoCo internal state
      - MuJoCo model/data
      - cube_states
      - oracle_state()
    """

    def __init__(self, env):

        if isinstance(env, AgentRobotAPI):
            self.robot = env
        else:
            self.robot = AgentRobotAPI(env)

        self.cfg = self.robot.cfg

        self.motion_parameters = get_motion_parameters()

        self.move_steps = int(
            self.motion_parameters["MOVE_STEPS"]
        )

        self.gripper_steps = int(
            self.motion_parameters["GRIPPER_STEPS"]
        )

        model_path = Path(
            os.getenv(
                "MTCTC_YOLO_MODEL",
                "openevolve_yolo_output/training_runs/"
                "bf4a159170c02430/train/weights/best.pt",
            )
        )

        if not model_path.is_absolute():
            model_path = Path.cwd() / model_path

        if not model_path.exists():
            raise FileNotFoundError(
                f"YOLO model not found: {model_path}\n"
                "Set MTCTC_YOLO_MODEL to the path of best.pt."
            )

        device = os.getenv(
            "MTCTC_DEVICE",
            "0",
        )

        self.perception = YOLOPerception(
            model_path=str(model_path),
            width=self.cfg.image_width,
            height=self.cfg.image_height,
            camera_xyz=(0.50, 0.0, CAMERA_Z),
            fovy_deg=self.cfg.camera_fovy_deg,
            table_z=self.cfg.table_top,
            cube_half=self.cfg.cube_half,
            table_centers=self.cfg.table_centers,
            confidence=MIN_DETECTION_CONFIDENCE,
            device=device,
        )

    # =================================================================
    # Basic RGB perception
    # =================================================================

    def scan(self, debug_filename="debug_rgb.png"):
        """Capture one RGB image and return YOLO detections."""

        rgb = self.robot.observe_rgb()

        if rgb is None:
            return []

        image = np.asarray(rgb)

        if image.ndim != 3 or image.shape[2] < 3:
            return []

        image = image[:, :, :3]

        try:
            cv2.imwrite(
                debug_filename,
                cv2.cvtColor(
                    image,
                    cv2.COLOR_RGB2BGR,
                ),
            )
        except (ValueError, cv2.error):
            pass

        detections = self.perception.detect(image)

        if detections is None:
            return []

        for detection in detections:

            if detection.get("centroid_uv") is not None:
                continue

            bbox = detection.get("bbox")

            if bbox is None:
                continue

            bbox = np.asarray(
                bbox,
                dtype=float,
            )

            if (
                bbox.shape != (4,)
                or not np.all(np.isfinite(bbox))
            ):
                continue

            x, y, width, height = bbox

            detection["centroid_uv"] = [
                float(x + 0.5 * width),
                float(y + 0.5 * height),
            ]

        return detections

    # =================================================================
    # Initial camera positioning
    # =================================================================

    def _move_to_initial_observation_pose(self, log):
        """Move the arm away from the camera view before scanning."""

        result = self.robot.move_ee(
            OBSERVATION_POSE.tolist(),
            steps=self.move_steps,
            orientation_wxyz=HAND_ORIENTATION,
        )

        if result is False:

            log["observation_warnings"].append({
                "stage": "initial_observation_pose",
                "reason": (
                    "Could not reach the dedicated initial "
                    "observation pose. Scanning will continue "
                    "from the current pose."
                ),
            })

            return False

        self.robot.wait(
            steps=OBSERVATION_WAIT_STEPS
        )

        return True

    # =================================================================
    # Detection utilities
    # =================================================================

    @staticmethod
    def _detection_position(detection):

        try:
            position = np.asarray(
                detection.get("position"),
                dtype=float,
            )

            if position.shape != (3,):
                return None

            if not np.all(np.isfinite(position)):
                return None

            return position

        except (TypeError, ValueError):
            return None

    @staticmethod
    def _detection_score(detection):

        try:
            confidence = float(
                detection.get("confidence", 0.0)
            )

            area = float(
                detection.get("pixel_area", 0.0)
            )

        except (TypeError, ValueError):
            return -float("inf")

        if (
            not np.isfinite(confidence)
            or not np.isfinite(area)
        ):
            return -float("inf")

        return confidence + 0.0001 * area

    # =================================================================
    # Yaw utilities
    # =================================================================

    @staticmethod
    def _normalize_angle(angle):

        return float(
            (float(angle) + np.pi)
            % (2.0 * np.pi)
            - np.pi
        )

    @staticmethod
    def _canonical_square_yaw(yaw):
        """Return the equivalent square-cube yaw in [-45, 45)."""

        return float(
            (
                float(yaw)
                + CUBE_YAW_PERIOD / 2.0
            )
            % CUBE_YAW_PERIOD
            - CUBE_YAW_PERIOD / 2.0
        )

    @staticmethod
    def _square_yaw_error(yaw_a, yaw_b):
        """Angular difference for square-cube symmetry."""

        difference = float(yaw_a) - float(yaw_b)

        return abs(
            (
                difference
                + CUBE_YAW_PERIOD / 2.0
            )
            % CUBE_YAW_PERIOD
            - CUBE_YAW_PERIOD / 2.0
        )

    @staticmethod
    def _detection_yaw(detection):
        """Return camera-derived (yaw, valid).

        The yaw value is assumed to be in radians.
        """

        if not bool(
            detection.get("yaw_valid", False)
        ):
            return 0.0, False

        try:
            yaw = float(
                detection.get("yaw")
            )

            confidence = float(
                detection.get(
                    "orientation_confidence",
                    1.0,
                )
            )

        except (TypeError, ValueError):
            return 0.0, False

        if not np.isfinite(yaw):
            return 0.0, False

        if (
            not np.isfinite(confidence)
            or confidence < MIN_YAW_CONFIDENCE
        ):
            return 0.0, False

        return (
            MTCTCAgent._canonical_square_yaw(yaw),
            True,
        )

    # =================================================================
    # Multi-frame detection fusion
    # =================================================================

    def _fuse_detections(self, frame_detections):
        """Merge repeated RGB observations into distinct cube hypotheses.

        Association uses:
          - same predicted color
          - nearby RGB-derived world positions
          - at most one detection from each frame per cluster

        Yaw is fused separately using 90-degree square symmetry.
        """

        clusters = []

        for frame_index, detections in enumerate(frame_detections):

            for detection in detections:

                color = str(
                    detection.get("color", "")
                ).lower()

                if color not in (
                    "red",
                    "green",
                    "blue",
                ):
                    continue

                position = self._detection_position(
                    detection
                )

                if position is None:
                    continue

                try:
                    confidence = float(
                        detection.get("confidence", 0.0)
                    )

                    area = int(
                        detection.get("pixel_area", 0)
                    )

                except (TypeError, ValueError):
                    continue

                if (
                    confidence < MIN_DETECTION_CONFIDENCE
                    or area < MIN_DETECTION_AREA
                ):
                    continue

                best_cluster = None
                best_distance = float("inf")

                for cluster in clusters:

                    if cluster["color"] != color:
                        continue

                    if (
                        frame_index
                        in cluster["frame_indices"]
                    ):
                        continue

                    cluster_position = np.asarray(
                        cluster["position"],
                        dtype=float,
                    )

                    distance = float(
                        np.linalg.norm(
                            position[:2]
                            - cluster_position[:2]
                        )
                    )

                    if (
                        distance <= DETECTION_FUSION_DISTANCE
                        and distance < best_distance
                    ):
                        best_cluster = cluster
                        best_distance = distance

                candidate = dict(detection)

                candidate["_frame_index"] = int(
                    frame_index
                )

                if best_cluster is None:

                    clusters.append({
                        "color": color,
                        "position": position.tolist(),
                        "best": candidate,
                        "observations": [candidate],
                        "frame_indices": {
                            int(frame_index)
                        },
                    })

                    continue

                best_cluster["observations"].append(
                    candidate
                )

                best_cluster["frame_indices"].add(
                    int(frame_index)
                )

                if (
                    self._detection_score(candidate)
                    > self._detection_score(
                        best_cluster["best"]
                    )
                ):
                    best_cluster["best"] = candidate

                positions = [
                    self._detection_position(item)
                    for item in best_cluster["observations"]
                ]

                positions = [
                    item
                    for item in positions
                    if item is not None
                ]

                best_cluster["position"] = np.mean(
                    np.asarray(
                        positions,
                        dtype=float,
                    ),
                    axis=0,
                ).tolist()

        fused = []

        for cluster in clusters:

            detection = dict(
                cluster["best"]
            )

            detection["position"] = list(
                cluster["position"]
            )

            detection["observation_count"] = len(
                cluster["observations"]
            )

            detection["observed_frame_count"] = len(
                cluster["frame_indices"]
            )

            # Important: actually use multi-frame yaw fusion.
            fused_yaw, yaw_valid, yaw_consistency = (
                self._fuse_cluster_yaw(
                    cluster["observations"]
                )
            )

            detection["yaw"] = float(
                fused_yaw
            )

            detection["yaw_valid"] = bool(
                yaw_valid
            )

            detection["orientation_confidence"] = float(
                yaw_consistency
            )

            fused.append(detection)

        return fused

    @staticmethod
    def _fuse_cluster_yaw(observations):
        """Fuse yaw using the 90-degree symmetry of square cubes."""

        valid_yaws = []

        for item in observations:

            yaw, valid = MTCTCAgent._detection_yaw(
                item
            )

            if valid:
                valid_yaws.append(yaw)

        if not valid_yaws:
            return 0.0, False, 0.0

        angles = (
            np.asarray(
                valid_yaws,
                dtype=float,
            )
            * 4.0
        )

        vector = np.mean(
            np.exp(1j * angles)
        )

        if abs(vector) < 1e-8:
            return 0.0, False, 0.0

        yaw = float(
            np.angle(vector) / 4.0
        )

        yaw = MTCTCAgent._canonical_square_yaw(
            yaw
        )

        consistency = float(
            abs(vector)
        )

        return yaw, True, consistency

    def _initial_scan(self, log):
        """Capture and fuse several RGB frames."""

        self._move_to_initial_observation_pose(
            log
        )

        frame_detections = []

        for frame_index in range(INITIAL_SCAN_FRAMES):

            if frame_index > 0:
                self.robot.wait(
                    steps=INITIAL_SCAN_WAIT_STEPS
                )

            filename = (
                "debug_initial_rgb.png"
                if frame_index == 0
                else f"debug_initial_rgb_{frame_index}.png"
            )

            detections = self.scan(
                debug_filename=filename
            )

            frame_detections.append(
                detections
            )

            log["initial_scan_frames"].append({
                "frame": frame_index,
                "detection_count": len(detections),
            })

        fused = self._fuse_detections(
            frame_detections
        )

        log["initial_raw_detection_count"] = sum(
            len(frame)
            for frame in frame_detections
        )

        log["initial_fused_detection_count"] = len(
            fused
        )

        log["initial_fused_detections"] = fused

        return fused

    # =================================================================
    # Inventory validation
    # =================================================================

    def _expected_cubes_per_color(self):
        """Read the public benchmark inventory configuration."""

        value = getattr(
            self.cfg,
            "cubes_per_color",
            None,
        )

        if value is None:
            raise AttributeError(
                "MTCTC configuration does not expose "
                "cubes_per_color. The agent cannot validate "
                "the expected inventory."
            )

        value = int(value)

        if value <= 0:
            raise ValueError(
                f"Invalid cubes_per_color value: {value}"
            )

        return value

    def _validate_inventory(self, detections, log):

        expected = self._expected_cubes_per_color()

        counts = {
            "red": 0,
            "green": 0,
            "blue": 0,
        }

        for detection in detections:

            color = str(
                detection.get("color", "")
            ).lower()

            if color in counts:
                counts[color] += 1

        log["expected_cubes_per_color"] = expected

        log["perceived_cubes_per_color"] = dict(
            counts
        )

        errors = {}

        for color, count in counts.items():

            if count != expected:

                errors[color] = {
                    "expected": expected,
                    "detected": count,
                    "difference": count - expected,
                }

        log["inventory_validation"] = {
            "valid": not errors,
            "errors": errors,
        }

        return not errors

    # =================================================================
    # Quaternion and grasp orientation
    # =================================================================

    @staticmethod
    def _quat_multiply_wxyz(q1, q2):
        """Quaternion product in MuJoCo wxyz convention."""

        w1, x1, y1, z1 = np.asarray(
            q1,
            dtype=float,
        )

        w2, x2, y2, z2 = np.asarray(
            q2,
            dtype=float,
        )

        return np.array([
            w1*w2 - x1*x2 - y1*y2 - z1*z2,
            w1*x2 + x1*w2 + y1*z2 - z1*y2,
            w1*y2 - x1*z2 + y1*w2 + z1*x2,
            w1*z2 + x1*y2 - y1*x2 + z1*w2,
        ], dtype=float)

    @classmethod
    def _orientation_for_yaw(cls, yaw):
        """Rotate the nominal hand orientation around world Z.

        This assumes:
          - quaternions use wxyz order;
          - yaw is expressed in world coordinates;
          - left multiplication applies the world-Z rotation.
        """

        base = np.asarray(
            HAND_ORIENTATION,
            dtype=float,
        )

        base /= np.linalg.norm(base)

        yaw = float(yaw)

        qz = np.array([
            np.cos(yaw / 2.0),
            0.0,
            0.0,
            np.sin(yaw / 2.0),
        ])

        result = cls._quat_multiply_wxyz(
            qz,
            base,
        )

        result /= np.linalg.norm(result)

        return result.tolist()

    @classmethod
    def _orientation_for_detection(cls, detection):
        """Create a gripper orientation from camera-estimated yaw."""

        yaw, valid = cls._detection_yaw(
            detection
        )

        if not valid:
            yaw = 0.0

        yaw += GRASP_YAW_OFFSET

        yaw = cls._canonical_square_yaw(
            yaw
        )

        return cls._orientation_for_yaw(
            yaw
        )

    # =================================================================
    # Dynamic carry height
    # =================================================================

    def _compute_carry_height(
        self,
        source,
        target_xy,
        log,
        grasp_offset,
        lift_height,
        min_transit_height,
        transit_clearance,
    ):
        """Calculate a safe lift/transit height.

        The carried cube must pass above the tallest currently
        verified tower with an additional safety clearance.

        The robot TCP is assumed to be vertically offset from the
        cube center by GRASP_Z_OFFSET:

            cube_center_z = ee_z - grasp_offset

        This relationship must match the physical grasp calibration.
        """

        source = np.asarray(
            source,
            dtype=float,
        )

        target_xy = np.asarray(
            target_xy,
            dtype=float,
        )

        cube_half = float(
            self.cfg.cube_half
        )

        cube_size = 2.0 * cube_half

        table_top = float(
            self.cfg.table_top
        )

        placed_counts = list(
            log.get(
                "placed_per_tower",
                {},
            ).values()
        )

        tallest_tower_count = max(
            placed_counts,
            default=0,
        )

        # Even before any placement, another unstacked cube
        # is treated as an obstacle.
        tallest_obstacle_count = max(
            1,
            int(tallest_tower_count),
        )

        highest_obstacle_top = (
            table_top
            + cube_size * tallest_obstacle_count
        )

        clearance = max(
            MIN_CARRY_CLEARANCE,
            float(transit_clearance),
        )

        required_cube_center_z = (
            highest_obstacle_top
            + cube_half
            + clearance
        )

        required_ee_z = (
            required_cube_center_z
            + float(grasp_offset)
        )

        legacy_lift_ee_z = (
            float(source[2])
            + float(lift_height)
        )

        minimum_transit_ee_z = (
            table_top
            + float(min_transit_height)
        )

        carry_ee_z = max(
            required_ee_z,
            legacy_lift_ee_z,
            minimum_transit_ee_z,
        )

        lift_position = source.copy()

        lift_position[2] = carry_ee_z

        transit_position = np.array([
            target_xy[0],
            target_xy[1],
            carry_ee_z,
        ], dtype=float)

        geometry = {
            "tallest_tower_count": int(
                tallest_tower_count
            ),
            "tallest_obstacle_count": int(
                tallest_obstacle_count
            ),
            "highest_obstacle_top": float(
                highest_obstacle_top
            ),
            "clearance": float(clearance),
            "required_cube_center_z": float(
                required_cube_center_z
            ),
            "required_ee_z": float(
                required_ee_z
            ),
            "legacy_lift_ee_z": float(
                legacy_lift_ee_z
            ),
            "minimum_transit_ee_z": float(
                minimum_transit_ee_z
            ),
            "selected_ee_z": float(
                carry_ee_z
            ),
            "lift_position": lift_position.tolist(),
            "transit_position": transit_position.tolist(),
        }

        log.setdefault(
            "carry_height_plans",
            [],
        ).append(geometry)

        return (
            lift_position,
            transit_position,
            geometry,
        )

    # =================================================================
    # Movement and waits
    # =================================================================

    def _move(
        self,
        position,
        orientation,
        stage,
        job,
        log,
        steps=None,
    ):

        if steps is None:
            steps = self.move_steps

        try:
            position = np.asarray(
                position,
                dtype=float,
            )

        except (TypeError, ValueError):
            position = np.asarray(
                [],
                dtype=float,
            )

        if (
            position.shape != (3,)
            or not np.all(np.isfinite(position))
        ):

            log["failures"].append({
                **job,
                "stage": f"{stage}_invalid_position",
                "position": position.tolist(),
            })

            return False

        result = self.robot.move_ee(
            position.tolist(),
            steps=steps,
            orientation_wxyz=orientation,
        )

        if result is False:

            log["failures"].append({
                **job,
                "stage": stage,
                "position": position.tolist(),
            })

            return False

        return True

    def _move_segmented(
        self,
        start_position,
        target_position,
        orientation,
        stage,
        job,
        log,
        max_segment=MAX_CARTESIAN_SEGMENT,
    ):
        """Move through short Cartesian waypoints at fixed orientation.

        ``start_position`` must be the last Cartesian target that was
        successfully reached. The method deliberately stops on the first
        failed segment: after a failed IK command the actual end-effector
        pose is not exposed by the policy, so retrying from a guessed pose
        would be unsafe.
        """
        try:
            start = np.asarray(start_position, dtype=float)
            target = np.asarray(target_position, dtype=float)
            segment_length = float(max_segment)
        except (TypeError, ValueError):
            log.setdefault("failures", []).append({
                **job,
                "stage": f"{stage}_invalid_path",
                "start": repr(start_position),
                "target": repr(target_position),
            })
            return False

        if (
            start.shape != (3,)
            or target.shape != (3,)
            or not np.all(np.isfinite(start))
            or not np.all(np.isfinite(target))
            or not np.isfinite(segment_length)
            or segment_length <= 0.0
        ):
            log.setdefault("failures", []).append({
                **job,
                "stage": f"{stage}_invalid_path",
                "start": start.tolist(),
                "target": target.tolist(),
                "max_segment": segment_length,
            })
            return False

        distance = float(np.linalg.norm(target - start))
        segment_count = max(
            1,
            int(np.ceil(distance / segment_length)),
        )
        segment_steps = max(
            MIN_SEGMENT_STEPS,
            int(np.ceil(self.move_steps / segment_count)),
        )

        movement_record = {
            **job,
            "stage": stage,
            "start": start.tolist(),
            "target": target.tolist(),
            "distance": distance,
            "segment_count": segment_count,
            "segment_steps": segment_steps,
            "completed_segments": 0,
            "success": False,
        }
        log.setdefault("segmented_movements", []).append(
            movement_record
        )

        for index in range(1, segment_count + 1):
            fraction = index / segment_count
            waypoint = start + fraction * (target - start)
            segment_stage = (
                f"{stage}_segment_{index}_of_{segment_count}"
            )

            success = self._move(
                position=waypoint,
                orientation=orientation,
                stage=segment_stage,
                job=job,
                log=log,
                steps=segment_steps,
            )

            log.setdefault("segmented_waypoints", []).append({
                **job,
                "stage": stage,
                "segment": index,
                "segment_count": segment_count,
                "waypoint": waypoint.tolist(),
                "success": bool(success),
            })

            if not success:
                movement_record["failed_segment"] = index
                movement_record["last_successful_waypoint"] = (
                    start + ((index - 1) / segment_count)
                    * (target - start)
                ).tolist()
                movement_record["failed_waypoint"] = waypoint.tolist()
                return False

            movement_record["completed_segments"] = index

        movement_record["success"] = True
        return True

    def _wait(self, parameter_name):

        steps = int(
            self.motion_parameters[parameter_name]
        )

        if steps > 0:
            self.robot.wait(steps)

    def _transport(
        self,
        start_position,
        target,
        orientation,
        job,
        log,
    ):
        """Transport the held cube through short fixed-orientation IK steps.

        There is intentionally no blind height retry. If a segment fails,
        the controller cannot observe the exact current TCP pose through
        its restricted API, so it must stop rather than plan from a stale
        assumed start position.
        """
        target = np.asarray(target, dtype=float)
        start_position = np.asarray(start_position, dtype=float)

        if (
            target.shape != (3,)
            or start_position.shape != (3,)
            or not np.all(np.isfinite(target))
            or not np.all(np.isfinite(start_position))
        ):
            log.setdefault("transport_attempts", []).append({
                **job,
                "success": False,
                "reason": "invalid_start_or_target",
                "start": start_position.tolist(),
                "target": target.tolist(),
            })
            return False

        success = self._move_segmented(
            start_position=start_position,
            target_position=target,
            orientation=orientation,
            stage="transport",
            job=job,
            log=log,
        )

        log.setdefault("transport_attempts", []).append({
            **job,
            "attempt": 0,
            "start": start_position.tolist(),
            "target": target.tolist(),
            "success": bool(success),
        })

        if success:
            log.setdefault("actual_transport_targets", []).append(
                target.tolist()
            )

        return success

    # =================================================================
    # Grasp verification
    # =================================================================

    def _verify_grasp(
        self,
        source,
        color,
        orientation,
        job,
        log,
    ):
        """Verify source-region clearance using RGB observations.

        This does not prove that the cube is held securely.
        It only verifies that the original source region appears clear.
        """

        source_xy = np.asarray(
            source[:2],
            dtype=float,
        )

        frame_results = []

        absent_frames = 0

        for frame_index in range(GRASP_VERIFY_FRAMES):

            self.robot.wait(
                steps=GRASP_VERIFY_WAIT_STEPS
            )

            detections = self.scan()

            matching = []

            for detection in detections:

                if detection.get("color") != color:
                    continue

                detected_position = self._detection_position(
                    detection
                )

                if detected_position is None:
                    continue

                detected_xy = detected_position[:2]

                distance = float(
                    np.linalg.norm(
                        detected_xy - source_xy
                    )
                )

                if distance <= GRASP_SOURCE_RADIUS:

                    matching.append({
                        "position": detection["position"],
                        "distance": distance,
                        "confidence": detection.get(
                            "confidence",
                            0.0,
                        ),
                    })

            source_visible = len(matching) > 0

            if not source_visible:
                absent_frames += 1

            frame_results.append({
                "frame": frame_index,
                "source_visible": source_visible,
                "matching_detections": matching,
            })

        verified = (
            absent_frames >= MIN_GRASP_ABSENT_FRAMES
        )

        verification_record = {
            "table": job["table"],
            "color": color,
            "level": job["level"],
            "verified": verified,
            "verification_type": (
                "source_region_clearance_only"
            ),
            "source_visible_frames": (
                GRASP_VERIFY_FRAMES - absent_frames
            ),
            "source_absent_frames": absent_frames,
            "required_absent_frames": (
                MIN_GRASP_ABSENT_FRAMES
            ),
            "source_radius": GRASP_SOURCE_RADIUS,
            "frames": frame_results,
        }

        log.setdefault(
            "grasp_verification",
            [],
        ).append(verification_record)

        print(
            f"[GRASP VERIFY] "
            f"color={color}, "
            f"table={job['table']}, "
            f"level={job['level']}, "
            f"source_absent={absent_frames}/"
            f"{GRASP_VERIFY_FRAMES}, "
            f"verified={verified}"
        )

        return verified

    # =================================================================
    # Camera observation positioning
    # =================================================================

    def _prepare_camera_observation(
        self,
        place_position,
        orientation,
        job,
        log,
    ):

        place_position = np.asarray(
            place_position,
            dtype=float,
        )

        retreat_position = place_position.copy()

        retreat_position[2] = max(
            float(place_position[2])
            + OBSERVATION_RETREAT_HEIGHT,
            float(self.cfg.table_top)
            + OBSERVATION_RETREAT_HEIGHT,
        )

        retreat_ok = self._move(
            retreat_position,
            orientation,
            "observation_vertical_retreat",
            job,
            log,
        )

        if not retreat_ok:

            log["observation_warnings"].append({
                **job,
                "reason": (
                    "Could not complete vertical retreat "
                    "before observation."
                ),
            })

            return False

        observation_ok = self._move(
            OBSERVATION_POSE,
            HAND_ORIENTATION,
            "observation_clear_pose",
            job,
            log,
        )

        if not observation_ok:

            log["observation_warnings"].append({
                **job,
                "reason": (
                    "Dedicated observation pose was unreachable; "
                    "scanning from the vertical retreat position."
                ),
            })

        self.robot.wait(
            steps=OBSERVATION_WAIT_STEPS
        )

        return True

    # =================================================================
    # Tower observation utilities
    # =================================================================

    @staticmethod
    def _detection_signature(detection):
        """Build a compact signature for diagnostic logging."""

        centroid = detection.get(
            "centroid_uv"
        )

        bbox = detection.get(
            "bbox"
        )

        if centroid is None or bbox is None:
            return None

        centroid = np.asarray(
            centroid,
            dtype=float,
        )

        bbox = np.asarray(
            bbox,
            dtype=float,
        )

        if (
            centroid.shape != (2,)
            or bbox.shape != (4,)
            or not np.all(np.isfinite(centroid))
            or not np.all(np.isfinite(bbox))
        ):
            return None

        try:
            area = float(
                detection.get("pixel_area", 0.0)
            )
        except (TypeError, ValueError):
            area = 0.0

        return {
            "centroid": centroid.tolist(),
            "bbox": bbox.tolist(),
            "area": area,
        }

    # =================================================================
    # Tower verification
    # =================================================================

    def _verify_tower_top(
        self,
        table,
        color,
        level,
        nominal_target_xy,
        target_yaw,
        tower_centers_xy,
        tower_yaws,
        place_position,
        log,
    ):
        """Verify placement using multiple fresh RGB observations.

        Verification includes:
          - repeated detection of the tower top;
          - consistency across frames;
          - distance from the planned target center;
          - apparent pixel-area growth;
          - yaw agreement when camera orientation is reliable.
        """

        cube_half = float(
            self.cfg.cube_half
        )

        table_top = float(
            self.cfg.table_top
        )

        nominal_target_xy = np.asarray(
            nominal_target_xy,
            dtype=float,
        )

        target_yaw = float(
            target_yaw
        )

        placed_count = int(level) + 1

        top_surface_z = (
            table_top
            + 2.0 * cube_half * placed_count
        )

        job = {
            "table": int(table),
            "color": color,
            "level": int(level),
        }

        observation_orientation = (
            self._orientation_for_yaw(
                target_yaw + GRASP_YAW_OFFSET
            )
        )

        observation_ready = self._prepare_camera_observation(
            place_position=place_position,
            orientation=observation_orientation,
            job=job,
            log=log,
        )

        if not observation_ready:

            log["verification_failures"].append({
                **job,
                "reason": (
                    "Could not move to a camera-clear "
                    "observation position."
                ),
            })

            return False

        frame_candidates = []

        for frame_index in range(TOWER_VERIFY_FRAMES):

            if frame_index > 0:
                self.robot.wait(
                    steps=TOWER_VERIFY_WAIT_STEPS
                )

            detections = self.scan(
                debug_filename=(
                    f"debug_verification_{table}_"
                    f"{color}_{level}_{frame_index}.png"
                )
            )

            found = find_tower_top_detection(
                detections=detections,
                color=color,
                nominal_xy=nominal_target_xy,
                camera_geometry=self.perception.geometry,
                object_z=top_surface_z,
                max_distance=0.045,
                min_confidence=MIN_DETECTION_CONFIDENCE,
            )

            if found is None:
                continue

            observed_detection, observed_xyz = found

            observed_xyz = np.asarray(
                observed_xyz,
                dtype=float,
            )

            if (
                observed_xyz.shape != (3,)
                or not np.all(np.isfinite(observed_xyz))
            ):
                continue

            try:
                pixel_area = float(
                    observed_detection.get(
                        "pixel_area",
                        0.0,
                    )
                )

                confidence = float(
                    observed_detection.get(
                        "confidence",
                        0.0,
                    )
                )

            except (TypeError, ValueError):
                continue

            if (
                not np.isfinite(pixel_area)
                or pixel_area <= 0
                or not np.isfinite(confidence)
            ):
                continue

            frame_candidates.append({
                "frame": frame_index,
                "detection": observed_detection,
                "xyz": observed_xyz,
                "pixel_area": pixel_area,
                "confidence": confidence,
            })

        if (
            len(frame_candidates)
            < MIN_TOWER_VERIFY_FRAMES
        ):

            log["verification_failures"].append({
                **job,
                "reason": (
                    "The tower top was not detected consistently "
                    "in enough fresh RGB frames."
                ),
                "valid_frames": len(frame_candidates),
                "required_frames": MIN_TOWER_VERIFY_FRAMES,
                "total_frames": TOWER_VERIFY_FRAMES,
            })

            return False

        # -------------------------------------------------------------
        # Center consistency between frames
        # -------------------------------------------------------------

        centers = np.asarray(
            [
                item["xyz"][:2]
                for item in frame_candidates
            ],
            dtype=float,
        )

        observed_center_xy = np.median(
            centers,
            axis=0,
        )

        center_deviations = np.linalg.norm(
            centers - observed_center_xy[None, :],
            axis=1,
        )

        maximum_center_deviation = float(
            np.max(center_deviations)
        )

        if (
            maximum_center_deviation
            > TOWER_MAX_CENTER_VARIATION
        ):

            log["verification_failures"].append({
                **job,
                "reason": (
                    "Tower-top projected position was inconsistent "
                    "across verification frames."
                ),
                "maximum_center_deviation": (
                    maximum_center_deviation
                ),
                "allowed_center_deviation": (
                    TOWER_MAX_CENTER_VARIATION
                ),
                "frame_centers": centers.tolist(),
            })

            return False

        # -------------------------------------------------------------
        # Check actual observed position against planned position
        # -------------------------------------------------------------

        target_center_error = float(
            np.linalg.norm(
                observed_center_xy - nominal_target_xy
            )
        )

        if (
            target_center_error
            > TOWER_MAX_TARGET_CENTER_ERROR
        ):

            log["verification_failures"].append({
                **job,
                "reason": (
                    "Observed tower center is too far from "
                    "the corrected placement target."
                ),
                "observed_center_xy": (
                    observed_center_xy.tolist()
                ),
                "target_center_xy": (
                    nominal_target_xy.tolist()
                ),
                "target_center_error": (
                    target_center_error
                ),
                "allowed_target_center_error": (
                    TOWER_MAX_TARGET_CENTER_ERROR
                ),
            })

            return False

        # -------------------------------------------------------------
        # Confidence and pixel area
        # -------------------------------------------------------------

        observed_area = float(
            np.median([
                item["pixel_area"]
                for item in frame_candidates
            ])
        )

        observed_confidence = float(
            np.median([
                item["confidence"]
                for item in frame_candidates
            ])
        )

        representative = max(
            frame_candidates,
            key=lambda item: item["confidence"],
        )

        observed_detection = representative[
            "detection"
        ]

        signature = self._detection_signature(
            observed_detection
        )

        tower_key = f"{int(table)}:{color}"

        base_areas = log["tower_base_pixel_area"]

        observed_area_ratio = 1.0
        minimum_area_ratio = 1.0
        expected_area_ratio = 1.0

        if level == 0:

            base_areas[tower_key] = observed_area

        else:

            base_area = base_areas.get(
                tower_key
            )

            if (
                base_area is None
                or base_area <= 0
            ):

                log["verification_failures"].append({
                    **job,
                    "reason": (
                        "No valid level-zero pixel-area reference "
                        "exists for this tower."
                    ),
                })

                return False

            first_top_z = (
                table_top + 2.0 * cube_half
            )

            camera_distance_first = (
                CAMERA_Z - first_top_z
            )

            camera_distance_current = (
                CAMERA_Z - top_surface_z
            )

            if (
                camera_distance_first <= 0
                or camera_distance_current <= 0
            ):

                log["verification_failures"].append({
                    **job,
                    "reason": (
                        "Invalid camera-to-tower geometry "
                        "for the pixel-area check."
                    ),
                })

                return False

            expected_area_ratio = (
                camera_distance_first
                / camera_distance_current
            ) ** 2

            observed_area_ratio = (
                observed_area / float(base_area)
            )

            minimum_area_ratio = max(
                TOWER_MIN_AREA_GROWTH,
                expected_area_ratio
                * TOWER_AREA_SAFETY_FACTOR,
            )

            if (
                observed_area_ratio
                < minimum_area_ratio
            ):

                log["verification_failures"].append({
                    **job,
                    "reason": (
                        "The detected top does not show enough "
                        "apparent pixel-area growth to support "
                        "the expected increase in tower height."
                    ),
                    "base_pixel_area": float(base_area),
                    "observed_pixel_area": observed_area,
                    "observed_area_ratio": (
                        observed_area_ratio
                    ),
                    "expected_area_ratio": (
                        expected_area_ratio
                    ),
                    "minimum_area_ratio": (
                        minimum_area_ratio
                    ),
                })

                return False

        # -------------------------------------------------------------
        # Verify yaw if the camera provides a valid estimate
        # -------------------------------------------------------------

        observed_yaw, observed_yaw_valid = (
            self._detection_yaw(
                observed_detection
            )
        )

        yaw_error = None

        if observed_yaw_valid:

            yaw_error = self._square_yaw_error(
                observed_yaw,
                target_yaw,
            )

            if yaw_error > TOWER_YAW_TOLERANCE:

                log["verification_failures"].append({
                    **job,
                    "reason": (
                        "Observed tower-top orientation differs "
                        "from the planned cube orientation."
                    ),
                    "observed_yaw": float(observed_yaw),
                    "target_yaw": float(target_yaw),
                    "yaw_error": float(yaw_error),
                    "allowed_yaw_error": float(
                        TOWER_YAW_TOLERANCE
                    ),
                    "yaw_visually_verified": True,
                })

                return False

        else:
            # This is a planning fallback, not visual evidence.
            observed_yaw = self._canonical_square_yaw(
                target_yaw
            )

        # -------------------------------------------------------------
        # Update verified tower geometry
        # -------------------------------------------------------------

        key = (
            int(table),
            str(color),
        )

        tower_centers_xy.setdefault(
            key,
            [],
        ).append(
            observed_center_xy.tolist()
        )

        tower_yaws.setdefault(
            key,
            [],
        ).append(
            float(observed_yaw)
        )

        if signature is not None:

            log["tower_top_signatures"].setdefault(
                tower_key,
                [],
            ).append(signature)

        log["tower_observations"].append({

            "table": int(table),
            "color": color,
            "level": int(level),

            "observed_center_xy": (
                observed_center_xy.tolist()
            ),

            "target_center_xy": (
                nominal_target_xy.tolist()
            ),

            "target_center_error": (
                target_center_error
            ),

            "observed_yaw": float(
                observed_yaw
            ),

            "target_yaw": float(
                target_yaw
            ),

            "yaw_visually_verified": bool(
                observed_yaw_valid
            ),

            "yaw_error": (
                None
                if yaw_error is None
                else float(yaw_error)
            ),

            "top_surface_z": float(
                top_surface_z
            ),

            "confidence": observed_confidence,

            "pixel_area": observed_area,

            "observed_area_ratio": (
                observed_area_ratio
            ),

            "expected_area_ratio": (
                expected_area_ratio
            ),

            "minimum_area_ratio": (
                minimum_area_ratio
            ),

            "maximum_center_deviation": (
                maximum_center_deviation
            ),

            "valid_verification_frames": len(
                frame_candidates
            ),

            "observation_detection": {
                "bbox": observed_detection.get(
                    "bbox"
                ),
                "centroid_uv": observed_detection.get(
                    "centroid_uv"
                ),
                "yaw": observed_detection.get(
                    "yaw"
                ),
                "yaw_valid": observed_detection.get(
                    "yaw_valid"
                ),
                "orientation_confidence": (
                    observed_detection.get(
                        "orientation_confidence"
                    )
                ),
            },
        })

        return True

    # =================================================================
    # Main policy
    # =================================================================

    def run(self):

        log: dict[str, Any] = {

            "detections": [],

            "count_matrix": None,

            "assignment": {},

            "completed": 0,

            "attempted": 0,

            "failures": [],

            "verification_failures": [],

            "geometry_rejections": [],

            "observation_warnings": [],

            "initial_scan_frames": [],

            "initial_raw_detection_count": 0,

            "initial_fused_detection_count": 0,

            "initial_fused_detections": [],

            "inventory_validation": None,

            "tower_observations": [],

            "tower_top_signatures": {},

            "tower_base_pixel_area": {},

            "placed_per_tower": {},

            "grasp_verification": [],

            "transport_attempts": [],

            "segmented_movements": [],

            "segmented_waypoints": [],

            "actual_transport_targets": [],

            "carry_height_plans": [],

            "motion_parameters": dict(
                self.motion_parameters
            ),

            "grasp_orientation_strategy": (
                "camera_yaw_with_square_symmetry"
            ),

            "carry_height_strategy": (
                "dynamic_highest_tower_clearance"
            ),

            "cartesian_path_strategy": (
                "short_segmented_ik_waypoints"
            ),

            "max_cartesian_segment": float(
                MAX_CARTESIAN_SEGMENT
            ),

            "placement_verification_strategy": (
                "camera_center_and_optional_yaw_verification"
            ),

            "aborted": False,

            "abort_reason": None,

            "gripper_commanded_closed": False,
        }

        # -------------------------------------------------------------
        # 1. Initial RGB scan
        # -------------------------------------------------------------

        try:

            detections = self._initial_scan(
                log
            )

        except Exception as exc:

            log["aborted"] = True

            log["abort_reason"] = (
                f"Initial RGB perception failed: "
                f"{type(exc).__name__}: {exc}"
            )

            log["not_completed"] = 0

            return log

        log["detections"] = detections

        # -------------------------------------------------------------
        # 2. Validate inventory
        # -------------------------------------------------------------

        try:

            inventory_valid = self._validate_inventory(
                detections,
                log,
            )

        except (
            AttributeError,
            TypeError,
            ValueError,
        ) as exc:

            log["aborted"] = True

            log["abort_reason"] = (
                f"Could not validate benchmark inventory: {exc}"
            )

            log["not_completed"] = 0

            return log

        if not inventory_valid:

            log["aborted"] = True

            log["abort_reason"] = (
                "Initial perception inventory does not match "
                "the configured number of cubes per color. "
                "No manipulation was started."
            )

            log["not_completed"] = 0

            return log

        # -------------------------------------------------------------
        # 3. Estimate distribution and build manipulation jobs
        # -------------------------------------------------------------

        assignment, counts = assign_colors(
            detections,
            self.cfg.table_centers,
        )

        jobs = order_objects(
            detections,
            assignment,
            self.cfg.table_centers,
        )

        log["count_matrix"] = counts.tolist()

        log["assignment"] = assignment

        log["attempted"] = len(jobs)

        expected_total = (
            3 * self._expected_cubes_per_color()
        )

        if len(jobs) != expected_total:

            log["aborted"] = True

            log["abort_reason"] = (
                f"Planning produced {len(jobs)} jobs, but "
                f"the configured inventory requires "
                f"{expected_total}. No manipulation was started."
            )

            log["not_completed"] = 0

            return log

        if not jobs:

            log["aborted"] = True

            log["abort_reason"] = (
                "No valid cube manipulation jobs were created."
            )

            log["not_completed"] = 0

            return log

        # -------------------------------------------------------------
        # 4. Open gripper before manipulation
        # -------------------------------------------------------------

        self.robot.set_gripper(
            True,
            steps=self.gripper_steps,
        )

        table_top = float(
            self.cfg.table_top
        )

        cube_half = float(
            self.cfg.cube_half
        )

        parameters = self.motion_parameters

        approach_height = float(
            parameters["APPROACH_HEIGHT"]
        )

        lift_height = float(
            parameters["LIFT_HEIGHT"]
        )

        grasp_offset = float(
            parameters["GRASP_Z_OFFSET"]
        )

        min_transit_height = float(
            parameters["MIN_TRANSIT_HEIGHT"]
        )

        transit_clearance = float(
            parameters["TRANSIT_CLEARANCE"]
        )

        tower_centers_xy: dict[
            tuple[int, str],
            list[list[float]],
        ] = {}

        tower_yaws: dict[
            tuple[int, str],
            list[float],
        ] = {}

        # -------------------------------------------------------------
        # 5. Execute pick-and-place jobs
        # -------------------------------------------------------------

        for table, color, detection, level in jobs:

            table = int(table)

            level = int(level)

            job = {
                "table": table,
                "color": color,
                "level": level,
            }

            source = self._detection_position(
                detection
            )

            if source is None:

                log["failures"].append({
                    **job,
                    "stage": "invalid_detection_position",
                })

                log["aborted"] = True

                log["abort_reason"] = (
                    "A cube detection had an invalid 3D position."
                )

                break

            # ---------------------------------------------------------
            # 5.1 Estimate source orientation from camera
            # ---------------------------------------------------------

            source_yaw, source_yaw_valid = (
                self._detection_yaw(
                    detection
                )
            )

            grasp_orientation = (
                self._orientation_for_detection(
                    detection
                )
            )

            # Preserve the source cube's orientation when placing it.
            target_yaw = float(
                source_yaw
            )

            target_orientation = (
                self._orientation_for_yaw(
                    self._canonical_square_yaw(
                        target_yaw + GRASP_YAW_OFFSET
                    )
                )
            )

            log.setdefault(
                "orientation_estimates",
                [],
            ).append({

                **job,

                "source_yaw": float(
                    source_yaw
                ),

                "source_yaw_valid": bool(
                    source_yaw_valid
                ),

                "target_yaw": float(
                    target_yaw
                ),

                "grasp_yaw_offset": float(
                    GRASP_YAW_OFFSET
                ),
            })

            # ---------------------------------------------------------
            # 5.2 Calculate nominal destination
            # ---------------------------------------------------------

            key = (
                table,
                str(color),
            )

            nominal_target_xy = np.asarray(
                tower_position_xy(
                    table,
                    color,
                    self.cfg.table_centers,
                ),
                dtype=float,
            )

            if (
                nominal_target_xy.shape != (2,)
                or not np.all(
                    np.isfinite(nominal_target_xy)
                )
            ):

                log["geometry_rejections"].append({
                    **job,
                    "reason": (
                        "Invalid nominal tower target coordinates."
                    ),
                })

                log["aborted"] = True

                log["abort_reason"] = (
                    "The nominal tower target was invalid."
                )

                break

            # ---------------------------------------------------------
            # 5.3 Calculate corrected stacking position
            # ---------------------------------------------------------

            if level == 0:

                target_xy = nominal_target_xy.copy()

            else:

                known_centers = tower_centers_xy.get(
                    key,
                    [],
                )

                known_yaws = tower_yaws.get(
                    key,
                    [],
                )

                if len(known_centers) != level:

                    log["geometry_rejections"].append({
                        **job,
                        "reason": (
                            "Missing visually verified lower tower levels."
                        ),
                        "verified_levels": len(
                            known_centers
                        ),
                    })

                    log["aborted"] = True

                    log["abort_reason"] = (
                        "Tower history is incomplete; "
                        "refusing to stack."
                    )

                    break

                try:

                    placement_plan = plan_next_placement(
                        tower_centers_xy=known_centers,
                        default_target_xy=nominal_target_xy,
                        cube_half=cube_half,
                        tower_yaws=known_yaws,
                        desired_yaw=source_yaw,
                        safety_margin=0.003,
                        max_center_correction=0.012,
                    )

                except (
                    TypeError,
                    ValueError,
                    FloatingPointError,
                ) as exc:

                    log["geometry_rejections"].append({
                        **job,
                        "reason": (
                            f"Placement geometry error: {exc}"
                        ),
                    })

                    log["aborted"] = True

                    log["abort_reason"] = (
                        "Placement geometry could not be evaluated."
                    )

                    break

                if not placement_plan.stable:

                    log["geometry_rejections"].append({
                        **job,
                        "reason": placement_plan.reason,
                        "minimum_support_margin": float(
                            placement_plan.minimum_support_margin
                        ),
                    })

                    log["aborted"] = True

                    log["abort_reason"] = (
                        "The proposed tower extension failed "
                        "the support check."
                    )

                    break

                target_xy = np.asarray(
                    placement_plan.target_xy,
                    dtype=float,
                )

                if (
                    target_xy.shape != (2,)
                    or not np.all(np.isfinite(target_xy))
                ):

                    log["geometry_rejections"].append({
                        **job,
                        "reason": (
                            "Placement planner returned invalid coordinates."
                        ),
                    })

                    log["aborted"] = True

                    log["abort_reason"] = (
                        "The corrected placement coordinates were invalid."
                    )

                    break

            # ---------------------------------------------------------
            # 5.4 Compute target pose
            # ---------------------------------------------------------

            target_z = (
                table_top
                + cube_half
                + 2.0 * cube_half * level
            )

            target_center = np.array([
                target_xy[0],
                target_xy[1],
                target_z,
            ], dtype=float)

            grasp_position = source.copy()

            grasp_position[2] += grasp_offset

            approach_position = source.copy()

            approach_position[2] += approach_height

            place_position = target_center.copy()

            place_position[2] += grasp_offset

            # ---------------------------------------------------------
            # 5.5 Compute dynamic carry height
            # ---------------------------------------------------------

            (
                lift_position,
                transit_position,
                carry_geometry,
            ) = self._compute_carry_height(
                source=source,
                target_xy=target_xy,
                log=log,
                grasp_offset=grasp_offset,
                lift_height=lift_height,
                min_transit_height=min_transit_height,
                transit_clearance=transit_clearance,
            )

            log.setdefault(
                "job_geometry",
                [],
            ).append({

                **job,

                "source": source.tolist(),

                "nominal_target_xy": (
                    nominal_target_xy.tolist()
                ),

                "corrected_target_xy": (
                    target_xy.tolist()
                ),

                "target_z": float(
                    target_z
                ),

                "grasp_position": (
                    grasp_position.tolist()
                ),

                "approach_position": (
                    approach_position.tolist()
                ),

                "lift_position": (
                    lift_position.tolist()
                ),

                "transit_position": (
                    transit_position.tolist()
                ),

                "place_position": (
                    place_position.tolist()
                ),

                "carry_geometry": carry_geometry,
            })

            # ---------------------------------------------------------
            # 5.6 Start diagnostic trace
            # ---------------------------------------------------------

            self.robot.begin_debug_job(
                color=color,
                source_xy=source[:2],
                job=job,
            )

            # ---------------------------------------------------------
            # 5.7 Approach source
            # ---------------------------------------------------------

            if not self._move(
                approach_position,
                grasp_orientation,
                "approach",
                job,
                log,
            ):

                self.robot.end_debug_job()

                self.robot.set_gripper(
                    True,
                    steps=self.gripper_steps,
                )

                log["aborted"] = True

                log["abort_reason"] = (
                    "Robot failed to reach the source approach waypoint."
                )

                break

            # ---------------------------------------------------------
            # 5.8 Descend to grasp
            # ---------------------------------------------------------

            self.robot.debug_checkpoint(
                "before_grasp",
                job=job,
            )

            if not self._move(
                grasp_position,
                grasp_orientation,
                "grasp",
                job,
                log,
            ):

                self.robot.end_debug_job()

                self.robot.set_gripper(
                    True,
                    steps=self.gripper_steps,
                )

                log["aborted"] = True

                log["abort_reason"] = (
                    "Robot failed to reach the grasp waypoint."
                )

                break

            # ---------------------------------------------------------
            # 5.9 Close gripper
            # ---------------------------------------------------------

            self.robot.set_gripper(
                False,
                steps=self.gripper_steps,
            )

            log["gripper_commanded_closed"] = True

            self._wait(
                "GRASP_WAIT_STEPS"
            )

            self.robot.debug_checkpoint(
                "after_close",
                job=job,
            )

            # ---------------------------------------------------------
            # 5.10 Lift above the tallest obstacle
            # ---------------------------------------------------------

            if not self._move_segmented(
                start_position=grasp_position,
                target_position=lift_position,
                orientation=grasp_orientation,
                stage="lift",
                job=job,
                log=log,
            ):

                self.robot.debug_checkpoint(
                    "lift_failed",
                    job=job,
                )

                # Do not open the gripper. The cube may still
                # be held, and opening it could drop the cube.
                log["aborted"] = True

                log["abort_reason"] = (
                    "Robot failed during lift. The gripper remains "
                    "closed because the cube may still be held."
                )

                self.robot.end_debug_job()

                break

            self.robot.debug_checkpoint(
                "after_lift",
                job=job,
            )

            # ---------------------------------------------------------
            # 5.11 Verify source-region clearance
            # ---------------------------------------------------------

            if not self._verify_grasp(
                source=source,
                color=color,
                orientation=grasp_orientation,
                job=job,
                log=log,
            ):

                self.robot.debug_checkpoint(
                    "grasp_verification_failed",
                    job=job,
                )

                log["aborted"] = True

                log["abort_reason"] = (
                    "The original source region could not be "
                    "verified as clear after lifting. The gripper "
                    "remains closed."
                )

                self.robot.end_debug_job()

                break

            # ---------------------------------------------------------
            # 5.12 Reorient the held cube at a safe height
            # ---------------------------------------------------------

            if not self._move(
                lift_position,
                target_orientation,
                "reorient_for_transport",
                job,
                log,
            ):

                self.robot.debug_checkpoint(
                    "reorientation_failed",
                    job=job,
                )

                log["aborted"] = True

                log["abort_reason"] = (
                    "Robot failed to reorient the held cube "
                    "at the elevated carry position. The gripper "
                    "remains closed."
                )

                self.robot.end_debug_job()

                break

            self.robot.debug_checkpoint(
                "after_reorient_for_transport",
                job=job,
            )

            # ---------------------------------------------------------
            # 5.13 Transport above destination
            # ---------------------------------------------------------

            if not self._transport(
                start_position=lift_position,
                target=transit_position,
                orientation=target_orientation,
                job=job,
                log=log,
            ):

                self.robot.debug_checkpoint(
                    "transport_failed",
                    job=job,
                )

                log["aborted"] = True

                log["abort_reason"] = (
                    "The segmented transport path failed. "
                    "The gripper remains closed."
                )

                self.robot.end_debug_job()

                break

            self.robot.debug_checkpoint(
                "after_transport",
                job=job,
            )

            # ---------------------------------------------------------
            # 5.14 Descend to target
            # ---------------------------------------------------------

            if not self._move_segmented(
                start_position=transit_position,
                target_position=place_position,
                orientation=target_orientation,
                stage="place",
                job=job,
                log=log,
            ):

                self.robot.debug_checkpoint(
                    "place_failed",
                    job=job,
                )

                log["aborted"] = True

                log["abort_reason"] = (
                    "Robot failed to reach the placement waypoint. "
                    "The gripper remains closed."
                )

                self.robot.end_debug_job()

                break

            # ---------------------------------------------------------
            # 5.15 Release
            # ---------------------------------------------------------

            self.robot.set_gripper(
                True,
                steps=self.gripper_steps,
            )

            log["gripper_commanded_closed"] = False

            self._wait(
                "RELEASE_WAIT_STEPS"
            )

            self.robot.debug_checkpoint(
                "after_release",
                job=job,
            )

            self.robot.end_debug_job()

            # ---------------------------------------------------------
            # 5.16 Verify placement from fresh RGB observations
            # ---------------------------------------------------------

            if not self._verify_tower_top(
                table=table,
                color=color,
                level=level,

                # Important: verify against the corrected target,
                # not the original nominal tower coordinates.
                nominal_target_xy=target_xy,

                target_yaw=target_yaw,

                tower_centers_xy=tower_centers_xy,

                tower_yaws=tower_yaws,

                place_position=place_position,

                log=log,
            ):

                log["aborted"] = True

                log["abort_reason"] = (
                    "A released cube could not be reliably "
                    "verified from the RGB observations."
                )

                break

            # ---------------------------------------------------------
            # 5.17 Count only visually verified placements
            # ---------------------------------------------------------

            log["completed"] += 1

            tower_key = f"{table}:{color}"

            log["placed_per_tower"][tower_key] = (
                log["placed_per_tower"].get(
                    tower_key,
                    0,
                ) + 1
            )

        # -------------------------------------------------------------
        # 6. Final cleanup, settling and result accounting
        # -------------------------------------------------------------

        self.robot.end_debug_job()

        self._wait(
            "STABILITY_WAIT_STEPS"
        )

        log["not_completed"] = max(
            0,
            len(jobs) - int(log["completed"]),
        )

        log["all_jobs_completed"] = (
            log["completed"] == len(jobs)
            and not log["aborted"]
        )

        return log
