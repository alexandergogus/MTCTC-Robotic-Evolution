from __future__ import annotations

import numpy as np


class CameraGeometry:
    """Pinhole projection for the fixed overhead MTCTC camera."""

    def __init__(
        self,
        width: int,
        height: int,
        camera_xyz=(0.50, 0.0, 1.85),
        fovy_deg: float = 43.0,
        object_z: float = 0.325,
    ):
        self.width = int(width)
        self.height = int(height)

        self.camera_xyz = np.asarray(camera_xyz, dtype=float)
        self.fovy_deg = float(fovy_deg)
        self.object_z = float(object_z)

        if self.width <= 0 or self.height <= 0:
            raise ValueError("Image dimensions must be positive.")

        if not 0.0 < self.fovy_deg < 180.0:
            raise ValueError("fovy_deg must be between 0 and 180.")

        self.focal_length = (
            self.height
            / (2.0 * np.tan(np.deg2rad(self.fovy_deg) / 2.0))
        )

    def pixel_to_world(self, u: float, v: float, object_z=None):
        """Project a pixel onto a horizontal plane at object_z."""

        z = self.object_z if object_z is None else float(object_z)
        depth = self.camera_xyz[2] - z

        if depth <= 0:
            raise ValueError("Object plane must be below the camera.")

        x = self.camera_xyz[0] + (
            (float(u) - self.width / 2.0)
            * depth / self.focal_length
        )

        y = self.camera_xyz[1] - (
            (float(v) - self.height / 2.0)
            * depth / self.focal_length
        )

        return np.array([x, y, z], dtype=float)

    def world_to_pixel(self, x: float, y: float, object_z=None):
        """Project a world point onto the image plane."""

        z = self.object_z if object_z is None else float(object_z)
        depth = self.camera_xyz[2] - z

        if depth <= 0:
            raise ValueError("Object plane must be below the camera.")

        u = self.width / 2.0 + (
            (float(x) - self.camera_xyz[0])
            * self.focal_length / depth
        )

        v = self.height / 2.0 - (
            (float(y) - self.camera_xyz[1])
            * self.focal_length / depth
        )

        return np.array([u, v], dtype=float)
