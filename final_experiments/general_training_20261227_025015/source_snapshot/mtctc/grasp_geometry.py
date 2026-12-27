
"""Image-mask geometry helpers for camera-only cube grasping.

No MuJoCo dependency.

Yaw is expressed in world XY coordinates. Since the objects are square,
orientation is canonicalized modulo pi/2.
"""
from __future__ import annotations

import math
from typing import Optional

import cv2
import numpy as np


CUBE_YAW_PERIOD = math.pi / 2.0


def _canonical_square_yaw(yaw: float) -> float:
    """Canonicalize square orientation to [-pi/4, pi/4)."""
    return float(
        (yaw + math.pi / 4.0) % CUBE_YAW_PERIOD
        - math.pi / 4.0
    )


def _mask_rectangle_geometry(
    mask: np.ndarray,
    min_pixels: int = 20,
):
    """Fit a minimum-area rectangle to the largest mask contour."""
    binary = np.asarray(mask) > 0

    if binary.ndim != 2:
        return None

    if int(binary.sum()) < min_pixels:
        return None

    image = binary.astype(np.uint8)

    contours, _ = cv2.findContours(
        image,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE,
    )

    if not contours:
        return None

    contour = max(contours, key=cv2.contourArea)

    contour_area = float(cv2.contourArea(contour))

    if contour_area < min_pixels:
        return None

    rectangle = cv2.minAreaRect(contour)
    width, height = map(float, rectangle[1])

    if width < 2.0 or height < 2.0:
        return None

    corners = cv2.boxPoints(rectangle).astype(np.float64)

    edges = np.roll(corners, -1, axis=0) - corners
    lengths = np.linalg.norm(edges, axis=1)

    edge_index = int(np.argmax(lengths))
    edge = edges[edge_index]

    edge_length = float(lengths[edge_index])

    if edge_length < 2.0:
        return None

    # A square has equivalent edges. Selecting either side is valid
    # because the resulting yaw is canonicalized modulo 90 degrees.
    image_angle = math.atan2(
        float(edge[1]),
        float(edge[0]),
    )

    # Image v increases downwards; world Y points in the opposite direction.
    world_yaw = _canonical_square_yaw(-image_angle)

    aspect_ratio = max(width, height) / min(width, height)

    # A square should have an aspect ratio close to one.
    square_score = math.exp(
        -abs(math.log(max(aspect_ratio, 1e-9))) / 0.55
    )

    rectangle_area = width * height
    rectangularity = min(
        1.0,
        contour_area / max(rectangle_area, 1e-9),
    )

    perimeter = float(cv2.arcLength(contour, True))
    approximation = cv2.approxPolyDP(
        contour,
        0.035 * perimeter,
        True,
    )

    # A four-corner contour is particularly useful for square objects.
    polygon_score = math.exp(
        -0.45 * abs(len(approximation) - 4)
    )

    size_score = min(
        1.0,
        contour_area / float(4 * min_pixels),
    )

    confidence = float(np.clip(
        square_score
        * rectangularity
        * polygon_score
        * size_score,
        0.0,
        1.0,
    ))

    return {
        "yaw": world_yaw,
        "confidence": confidence,
        "area": contour_area,
        "aspect_ratio": aspect_ratio,
        "rectangularity": rectangularity,
        "corner_count": len(approximation),
    }


def image_mask_yaw(
    mask: np.ndarray,
    *,
    min_anisotropy: float = 1.12,
    min_pixels: int = 20,
) -> Optional[float]:
    """Estimate square-mask orientation in world radians.

    min_anisotropy is retained for compatibility with the previous API.
    PCA anisotropy is no longer used because it rejects square masks.
    """
    _ = min_anisotropy

    geometry = _mask_rectangle_geometry(
        mask,
        min_pixels=min_pixels,
    )

    if geometry is None:
        return None

    if geometry["confidence"] < 0.15:
        return None

    return float(geometry["yaw"])


def image_mask_orientation(
    mask: np.ndarray,
    *,
    min_anisotropy: float = 1.12,
    min_pixels: int = 20,
) -> tuple[Optional[float], float]:
    """Return (yaw, confidence) from a segmentation mask.

    Confidence is a geometric quality score, not a calibrated probability.
    """
    _ = min_anisotropy

    geometry = _mask_rectangle_geometry(
        mask,
        min_pixels=min_pixels,
    )

    if geometry is None:
        return None, 0.0

    yaw = float(geometry["yaw"])
    confidence = float(geometry["confidence"])

    if confidence < 0.15:
        return None, confidence

    return yaw, confidence


def yaw_to_grasp_quaternion(
    yaw: float,
    base_orientation_wxyz: np.ndarray | tuple[
        float, float, float, float
    ],
) -> list[float]:
    """Rotate a fixed grasp orientation about world Z by cube yaw.

    Quaternion convention: MuJoCo w-x-y-z.
    """
    base = np.asarray(
        base_orientation_wxyz,
        dtype=float,
    ).reshape(4)

    norm = float(np.linalg.norm(base))

    if norm < 1e-12:
        raise ValueError(
            "base_orientation_wxyz must be a non-zero quaternion"
        )

    base = base / norm

    half = 0.5 * float(yaw)

    qz = np.array([
        math.cos(half),
        0.0,
        0.0,
        math.sin(half),
    ], dtype=float)

    w1, x1, y1, z1 = qz
    w2, x2, y2, z2 = base

    result = np.array([
        w1*w2 - x1*x2 - y1*y2 - z1*z2,
        w1*x2 + x1*w2 + y1*z2 - z1*y2,
        w1*y2 - x1*z2 + y1*w2 + z1*x2,
        w1*z2 + x1*y2 - y1*x2 + z1*w2,
    ], dtype=float)

    result /= np.linalg.norm(result)

    return result.tolist()
