from __future__ import annotations

import cv2
import numpy as np


class RGBPerception:
    """
    Instance-aware RGB cube detector.

    Separates touching cubes of the same color using a
    distance-transform marker strategy and watershed.

    Output format is compatible with the existing agent:
    {
        "color": str,
        "position": [x, y, z],
        "pixel_area": int,
        "bbox": (x, y, width, height),
        "confidence": float,
    }
    """

    COLORS = ("red", "green", "blue")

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
        self.camera_xyz = np.asarray(camera_xyz, dtype=float)
        self.fovy_deg = float(fovy_deg)
        self.table_z = float(table_z)
        self.cube_half = float(cube_half)

        self.table_centers = table_centers or (
            (0.50, -0.31),
            (0.50, 0.00),
            (0.50, 0.31),
        )
        self.table_half_size = table_half_size

        self.object_z = self.table_z + self.cube_half

        self.focal_length = (
            self.height
            / (2.0 * np.tan(np.deg2rad(self.fovy_deg) / 2.0))
        )

        # HSV thresholds. OpenCV hue range is 0..179.
        self.color_ranges = {
            "red": (
                (np.array([0, 90, 65]), np.array([12, 255, 255])),
                (np.array([168, 90, 65]), np.array([179, 255, 255])),
            ),
            "green": (
                (np.array([35, 65, 45]), np.array([90, 255, 255])),
            ),
            "blue": (
                (np.array([90, 65, 45]), np.array([135, 255, 255])),
            ),
        }

        self.min_area = 40
        self.max_area = 1000
        self.min_side = 5
        self.max_side = 60

        self.open_kernel = np.ones((3, 3), np.uint8)
        self.close_kernel = np.ones((3, 3), np.uint8)

    def pixel_to_world(self, u, v):
        """
        Project image coordinates onto the horizontal cube-top plane.

        Assumes a vertically downward camera with no camera rotation.
        """
        depth = self.camera_xyz[2] - self.object_z

        x = self.camera_xyz[0] + (
            (u - self.width / 2.0) * depth / self.focal_length
        )

        y = self.camera_xyz[1] - (
            (v - self.height / 2.0) * depth / self.focal_length
        )

        return np.array([x, y, self.object_z], dtype=float)

    def _inside_table_workspace(self, position):
        x, y = position[:2]
        hx, hy = self.table_half_size

        for cx, cy in self.table_centers:
            if abs(x - cx) <= hx and abs(y - cy) <= hy:
                return True

        return False

    def _make_color_mask(self, hsv, color):
        ranges = self.color_ranges[color]
        mask = np.zeros(hsv.shape[:2], dtype=np.uint8)

        for lower, upper in ranges:
            mask |= cv2.inRange(hsv, lower, upper)

        mask = cv2.morphologyEx(
            mask,
            cv2.MORPH_OPEN,
            self.open_kernel,
        )

        mask = cv2.morphologyEx(
            mask,
            cv2.MORPH_CLOSE,
            self.close_kernel,
        )

        return mask

    def _watershed_instances(self, rgb, mask):
        """
        Split a binary color mask into separate object instances.

        Distance-transform peaks are used as foreground markers.
        Watershed assigns pixels between neighboring markers.
        """
        if cv2.countNonZero(mask) == 0:
            return []

        distance = cv2.distanceTransform(
            mask,
            cv2.DIST_L2,
            5,
        )

        # Find local maxima of the distance map.
        dilated = cv2.dilate(
            distance,
            np.ones((7, 7), np.uint8),
        )

        local_maxima = (
            (distance >= dilated - 1e-4)
            & (distance >= 2.5)
            & (mask > 0)
        ).astype(np.uint8)

        # Group neighboring pixels belonging to the same peak.
        peak_count, peak_labels = cv2.connectedComponents(
            local_maxima,
            connectivity=8,
        )

        # If no reliable peak was found, use the whole component
        # as one provisional instance.
        if peak_count <= 1:
            count, labels = cv2.connectedComponents(
                mask,
                connectivity=8,
            )

            return [
                (labels == idx).astype(np.uint8) * 255
                for idx in range(1, count)
            ]

        # Watershed marker convention:
        # 0 = unknown, 1 = background, 2+ = foreground instances.
        markers = np.zeros(mask.shape, dtype=np.int32)

        # Background is outside the color mask.
        markers[mask == 0] = 1

        # Each distance-transform peak becomes a separate marker.
        markers[peak_labels > 0] = peak_labels[peak_labels > 0] + 1

        # Watershed expects a three-channel uint8 image.
        watershed_image = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

        cv2.watershed(watershed_image, markers)

        instances = []

        for label_id in range(2, peak_count + 1):
            instance = (
                (markers == label_id) & (mask > 0)
            ).astype(np.uint8) * 255

            if cv2.countNonZero(instance) > 0:
                instances.append(instance)

        return instances

    def _describe_instance(self, instance):
        area = int(cv2.countNonZero(instance))

        if area < self.min_area or area > self.max_area:
            return None

        ys, xs = np.where(instance > 0)

        if len(xs) == 0:
            return None

        x_min = int(xs.min())
        x_max = int(xs.max())
        y_min = int(ys.min())
        y_max = int(ys.max())

        box_width = x_max - x_min + 1
        box_height = y_max - y_min + 1

        if (
            box_width < self.min_side
            or box_height < self.min_side
            or box_width > self.max_side
            or box_height > self.max_side
        ):
            return None

        aspect = box_width / max(box_height, 1)

        if not 0.45 <= aspect <= 2.2:
            return None

        # Use the pixel centroid rather than the bounding-box center.
        moments = cv2.moments(instance)

        if moments["m00"] <= 0:
            return None

        cx = moments["m10"] / moments["m00"]
        cy = moments["m01"] / moments["m00"]

        confidence = min(
            1.0,
            0.5 + 0.5 * min(area / 180.0, 1.0),
        )

        return {
            "pixel_center": (float(cx), float(cy)),
            "pixel_area": area,
            "bbox": (x_min, y_min, box_width, box_height),
            "confidence": float(confidence),
        }

    def detect(self, rgb):
        if rgb is None:
            raise ValueError("RGB image is None.")

        if rgb.ndim != 3 or rgb.shape[2] != 3:
            raise ValueError(
                f"Expected RGB image (H, W, 3), got {rgb.shape}"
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

        for color in self.COLORS:
            mask = self._make_color_mask(hsv, color)

            instances = self._watershed_instances(rgb, mask)

            for instance in instances:
                description = self._describe_instance(instance)

                if description is None:
                    continue

                u, v = description["pixel_center"]
                position = self.pixel_to_world(u, v)

                if not self._inside_table_workspace(position):
                    continue

                detections.append({
                    "color": color,
                    "position": position.tolist(),
                    "pixel_area": description["pixel_area"],
                    "bbox": description["bbox"],
                    "confidence": description["confidence"],
                })

        return detections
