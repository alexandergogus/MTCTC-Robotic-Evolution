"""RGB-derived geometry helpers for MTCTC tower placement.

This module is policy-safe: it uses only YOLO detections, image centroids,
known camera calibration, configured table geometry and known cube dimensions.
It does not read MuJoCo state, model/data objects, or oracle state.

The stability test is a conservative quasi-static support-polygon approximation;
it is not a physics or collision guarantee.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np


@dataclass(frozen=True)
class PlacementPlan:
    target_xy: tuple[float, float]
    target_yaw: float
    predicted_com_xy: tuple[float, float]
    stable: bool
    minimum_support_margin: float
    reason: str


def _xy(value, name: str) -> np.ndarray:
    result = np.asarray(value, dtype=float)
    if result.shape != (2,) or not np.all(np.isfinite(result)):
        raise ValueError(f"{name} must be a finite XY pair.")
    return result


def _support_margin(point_xy, support_xy, support_yaw, cube_half) -> float:
    delta = np.asarray(point_xy, dtype=float) - np.asarray(support_xy, dtype=float)
    c, s = np.cos(support_yaw), np.sin(support_yaw)
    local_x = c * delta[0] + s * delta[1]
    local_y = -s * delta[0] + c * delta[1]
    return float(cube_half - max(abs(local_x), abs(local_y)))


def assess_stack_stability(
    centers_xy: Sequence[Sequence[float]],
    yaws: Sequence[float] | None = None,
    cube_half: float = 0.025,
    safety_margin: float = 0.003,
) -> tuple[bool, float, str]:
    """Check each cube interface using the COM of the cubes above it."""
    if cube_half <= 0 or safety_margin < 0 or safety_margin >= cube_half:
        raise ValueError("Invalid cube_half or safety_margin.")

    centers = [_xy(p, "cube center") for p in centers_xy]
    if len(centers) <= 1:
        return True, cube_half, "Single cube or empty tower."

    if yaws is None or len(yaws) == 0:
        angles = [0.0] * len(centers)
    else:
        if len(yaws) != len(centers):
            raise ValueError("yaws must contain one angle per cube.")
        angles = [float(a) for a in yaws]
        if not np.all(np.isfinite(angles)):
            raise ValueError("Tower yaws must be finite.")

    margins = []
    for support_index in range(len(centers) - 1):
        upper_com = np.mean(centers[support_index + 1 :], axis=0)
        margins.append(
            _support_margin(
                upper_com, centers[support_index], angles[support_index], cube_half
            )
        )

    minimum = float(min(margins))
    if minimum < safety_margin:
        return False, minimum, (
            "Projected upper-substack COM is too close to or outside a support edge."
        )
    return True, minimum, "All cube interfaces pass the conservative support check."


def plan_next_placement(
    tower_centers_xy: Sequence[Sequence[float]],
    default_target_xy: Sequence[float],
    cube_half: float = 0.025,
    tower_yaws: Sequence[float] | None = None,
    desired_yaw: float | None = None,
    safety_margin: float = 0.003,
    max_center_correction: float = 0.012,
) -> PlacementPlan:
    """Align a new cube with the observed top cube, subject to safety checks."""
    nominal = _xy(default_target_xy, "default_target_xy")
    existing = [_xy(p, "tower center") for p in tower_centers_xy]

    if tower_yaws is None or len(tower_yaws) == 0:
        existing_yaws = [0.0] * len(existing)
    else:
        if len(tower_yaws) != len(existing):
            raise ValueError("tower_yaws must contain one angle per existing cube.")
        existing_yaws = [float(a) for a in tower_yaws]

    target_yaw = (
        float(desired_yaw)
        if desired_yaw is not None
        else (existing_yaws[-1] if existing_yaws else 0.0)
    )
    target_xy = existing[-1].copy() if existing else nominal.copy()
    correction = float(np.linalg.norm(target_xy - nominal))

    if correction > max_center_correction:
        return PlacementPlan(
            tuple(map(float, target_xy)), target_yaw, tuple(map(float, target_xy)),
            False, -correction,
            f"Observed tower top is {correction:.4f} m from nominal; refusing to propagate it.",
        )

    candidate_centers = existing + [target_xy]
    candidate_yaws = existing_yaws + [target_yaw]
    stable, margin, reason = assess_stack_stability(
        candidate_centers, candidate_yaws, cube_half, safety_margin
    )
    predicted_com = np.mean(np.asarray(candidate_centers), axis=0)
    return PlacementPlan(
        tuple(map(float, target_xy)), target_yaw,
        tuple(map(float, predicted_com)), stable, float(margin), reason,
    )


def estimate_tower_top_from_detection(detection: dict, camera_geometry, object_z: float) -> np.ndarray:
    """Reproject a YOLO image centroid onto a known horizontal height plane."""
    centroid = detection.get("centroid_uv", detection.get("centroid"))
    if centroid is None:
        raise ValueError("Detection is missing centroid_uv.")
    uv = np.asarray(centroid, dtype=float)
    if uv.shape != (2,) or not np.all(np.isfinite(uv)):
        raise ValueError("centroid_uv must be a finite (u, v) pair.")
    point = np.asarray(
        camera_geometry.pixel_to_world(float(uv[0]), float(uv[1]), object_z=object_z),
        dtype=float,
    )
    if point.shape != (3,) or not np.all(np.isfinite(point)):
        raise ValueError("Camera projection returned an invalid 3D point.")
    return point


def find_tower_top_detection(
    detections: Sequence[dict],
    color: str,
    nominal_xy: Sequence[float],
    camera_geometry,
    object_z: float,
    *,
    max_distance: float = 0.045,
    min_confidence: float = 0.25,
) -> tuple[dict, np.ndarray] | None:
    """Find the same-color detection closest to a tower target at known height.

    Returns (detection, projected_xyz), or None if no plausible observation is
    available. This is intentionally conservative: it never substitutes an
    unverified intended target for a missing visual observation.
    """
    nominal = _xy(nominal_xy, "nominal_xy")
    candidates = []
    for detection in detections:
        if detection.get("color") != color:
            continue
        if float(detection.get("confidence", 0.0)) < min_confidence:
            continue
        try:
            point = estimate_tower_top_from_detection(detection, camera_geometry, object_z)
        except (TypeError, ValueError):
            continue
        distance = float(np.linalg.norm(point[:2] - nominal))
        if distance <= max_distance:
            candidates.append((distance, detection, point))

    if not candidates:
        return None
    candidates.sort(key=lambda item: item[0])
    # Reject near-ties: the image alone cannot reliably tell which object is
    # the tower top if two same-color detections project almost equally close.
    if len(candidates) > 1 and candidates[1][0] - candidates[0][0] < 0.004:
        return None
    _, detection, point = candidates[0]
    return detection, point
