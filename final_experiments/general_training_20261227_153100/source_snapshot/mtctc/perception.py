from __future__ import annotations

import cv2
import numpy as np


class RGBPerception:
    """
    RGB-only cube detector.

    Performs HSV color segmentation, connected-component analysis,
    geometric filtering and pinhole projection.

    Does not access MuJoCo model state, cube positions or oracle data.
    """

    # Expected image-space size of a cube.
    MIN_AREA = 40
    MAX_AREA = 1000

    MIN_SIDE = 5
    MAX_SIDE = 60

    # Bounding-box aspect ratio.
    MIN_ASPECT_RATIO = 0.45
    MAX_ASPECT_RATIO = 2.2

    def __init__(
        self,
        width,
        height,
        camera_xyz,
        fovy_deg,
        table_z,
        cube_half,
        table_centers=None,
        table_half_size=(0.27, 0.135),
    ):
        self.width = int(width)
        self.height = int(height)

        self.cam = np.asarray(camera_xyz, dtype=float)

        if self.cam.shape != (3,):
            raise ValueError("camera_xyz must contain 3 coordinates")

        if fovy_deg <= 0 or fovy_deg >= 180:
            raise ValueError("fovy_deg must be between 0 and 180 degrees")

        self.fx = self.height / (
            2.0 * np.tan(np.deg2rad(fovy_deg) / 2.0)
        )
        self.fy = self.fx

        self.cx = (self.width - 1) / 2.0
        self.cy = (self.height - 1) / 2.0

        self.object_z = float(table_z + cube_half)

        self.table_centers = (
            np.asarray(table_centers, dtype=float)
            if table_centers is not None
            else np.asarray([
                (0.50, -0.31),
                (0.50, 0.00),
                (0.50, 0.31),
            ], dtype=float)
        )

        self.table_half_size = np.asarray(
            table_half_size, dtype=float
        )

        self.kernel = np.ones((3, 3), dtype=np.uint8)

        self.masks = {
            "red": (
                (0, 100, 70),
                (12, 255, 255),
                (168, 100, 70),
                (180, 255, 255),
            ),
            "green": (
                (35, 65, 55),
                (88, 255, 255),
            ),
            "blue": (
                (90, 65, 50),
                (140, 255, 255),
            ),
        }

    def pixel_to_world(self, u, v):
        """
        Project a pixel onto the horizontal plane at object_z.

        Assumes a vertically oriented camera with no camera tilt.
        This projection must be calibrated against the actual
        MuJoCo camera pose before being treated as ground truth.
        """

        depth = self.cam[2] - self.object_z

        if depth <= 0:
            raise ValueError("Camera must be above the object plane")

        x = self.cam[0] + (u - self.cx) * depth / self.fx
        y = self.cam[1] - (v - self.cy) * depth / self.fy

        return np.array([x, y, self.object_z], dtype=float)

    def _inside_table_workspace(self, position):
        """Check whether an estimated XY position belongs to a table."""

        x, y = position[:2]

        for center in self.table_centers:
            dx = abs(x - center[0])
            dy = abs(y - center[1])

            if (
                dx <= self.table_half_size[0]
                and dy <= self.table_half_size[1]
            ):
                return True

        return False

    def _make_color_mask(self, hsv, color):
        """Create a binary mask for one color."""

        bounds = self.masks[color]

        if color == "red":
            lower1, upper1, lower2, upper2 = bounds

            mask1 = cv2.inRange(
                hsv,
                np.array(lower1, dtype=np.uint8),
                np.array(upper1, dtype=np.uint8),
            )

            mask2 = cv2.inRange(
                hsv,
                np.array(lower2, dtype=np.uint8),
                np.array(upper2, dtype=np.uint8),
            )

            mask = cv2.bitwise_or(mask1, mask2)

        else:
            lower, upper = bounds

            mask = cv2.inRange(
                hsv,
                np.array(lower, dtype=np.uint8),
                np.array(upper, dtype=np.uint8),
            )

        mask = cv2.morphologyEx(
            mask,
            cv2.MORPH_OPEN,
            self.kernel,
        )

        return mask

    def _component_confidence(self, area, aspect_ratio):
        """
        Heuristic confidence based on component size and shape.

        This is not a calibrated probability.
        """

        ideal_area = 250.0

        area_score = np.exp(
            -abs(np.log(max(area, 1) / ideal_area))
        )

        shape_score = np.exp(
            -abs(np.log(max(aspect_ratio, 1e-6)))
        )

        confidence = 0.7 * area_score + 0.3 * shape_score

        return float(np.clip(confidence, 0.0, 1.0))

    def detect(self, rgb):
        """
        Detect colored objects in an RGB image.

        Returns a list of dictionaries containing:
            color
            position
            pixel_area
            bbox
            confidence

        The confidence is a heuristic score, not a probability.
        """

        rgb = np.asarray(rgb)

        if rgb.ndim != 3 or rgb.shape[2] != 3:
            raise ValueError(
                "Expected RGB image with shape (height, width, 3)"
            )

        if rgb.shape[:2] != (self.height, self.width):
            raise ValueError(
                f"Expected image size {(self.height, self.width)}, "
                f"got {rgb.shape[:2]}"
            )

        if rgb.dtype != np.uint8:
            rgb = np.clip(rgb, 0, 255).astype(np.uint8)

        hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)

        detections = []

        for color in ("red", "green", "blue"):
            mask = self._make_color_mask(hsv, color)

            count, labels, stats, centroids = (
                cv2.connectedComponentsWithStats(
                    mask,
                    connectivity=8,
                )
            )

            for i in range(1, count):
                area = int(stats[i, cv2.CC_STAT_AREA])

                # Reject implausibly small or large components.
                if not (self.MIN_AREA <= area <= self.MAX_AREA):
                    continue

                x = int(stats[i, cv2.CC_STAT_LEFT])
                y = int(stats[i, cv2.CC_STAT_TOP])
                w = int(stats[i, cv2.CC_STAT_WIDTH])
                h = int(stats[i, cv2.CC_STAT_HEIGHT])

                # Reject implausible bounding-box dimensions.
                if (
                    w < self.MIN_SIDE
                    or h < self.MIN_SIDE
                    or w > self.MAX_SIDE
                    or h > self.MAX_SIDE
                ):
                    continue

                aspect_ratio = w / max(h, 1)

                if not (
                    self.MIN_ASPECT_RATIO
                    <= aspect_ratio
                    <= self.MAX_ASPECT_RATIO
                ):
                    continue

                u, v = centroids[i]

                position = self.pixel_to_world(u, v)

                # Reject detections outside all three tables.
                if not self._inside_table_workspace(position):
                    continue

                confidence = self._component_confidence(
                    area,
                    aspect_ratio,
                )

                detections.append({
                    "color": color,
                    "position": position.tolist(),
                    "pixel_area": area,
                    "bbox": [x, y, w, h],
                    "confidence": confidence,
                })

        detections.sort(
            key=lambda d: (
                d["color"],
                d["position"][0],
                d["position"][1],
            )
        )

        return detections
