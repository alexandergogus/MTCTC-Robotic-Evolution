"""Geometry-aware cube tower placement for MTCTC.

This module contains pure geometry only. It does not access MuJoCo, robot state,
or oracle information, so it can safely be used by the RGB-only policy.

Coordinates are world-frame XY positions in metres. Cube yaw is rotation about Z.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Sequence

import numpy as np


@dataclass(frozen=True)
class TowerGeometry:
    """Estimated horizontal geometry of one tower."""

    centers_xy: tuple[tuple[float, float], ...]
    yaws: tuple[float, ...] = ()

    @property
    def height(self) -> int:
        return len(self.centers_xy)

    @property
    def top_center(self) -> np.ndarray | None:
        if not self.centers_xy:
            return None
        return np.asarray(self.centers_xy[-1], dtype=float)


@dataclass(frozen=True)
class PlacementPlan:
    """A proposed placement and geometric stability diagnostics."""

    target_xy: tuple[float, float]
    target_yaw: float
    predicted_com_xy: tuple[float, float]
    stable: bool
    minimum_support_margin: float
    reason: str


def _xy(value: Sequence[float], name: str) -> np.ndarray:
    arr = np.asarray(value, dtype=float)
    if arr.shape != (2,) or not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must be a finite XY pair.")
    return arr


def _wrap_half_turn(angle: float) -> float:
    """Wrap square-cube yaw difference to [-pi/4, pi/4)."""
    return ((float(angle) + np.pi / 4.0) % (np.pi / 2.0)) - np.pi / 4.0


def _point_in_square_margin(
    point_xy: np.ndarray,
    square_center_xy: np.ndarray,
    square_yaw: float,
    half_size: float,
) -> float:
    """Return signed distance to the nearest edge of a rotated square.

    Positive means inside; negative means outside. This is a conservative
    square-support approximation for equal-sized, flat-faced cubes.
    """
    delta = point_xy - square_center_xy
    c, s = np.cos(square_yaw), np.sin(square_yaw)
    # Transform world displacement into the support cube's local frame.
    local_x = c * delta[0] + s * delta[1]
    local_y = -s * delta[0] + c * delta[1]
    return float(half_size - max(abs(local_x), abs(local_y)))


def assess_stack_stability(
    centers_xy: Sequence[Sequence[float]],
    yaws: Sequence[float] | None = None,
    cube_half: float = 0.025,
    safety_margin: float = 0.003,
) -> tuple[bool, float, str]:
    """Check every cube/support interface using the upper-substack COM.

    For interface k, the projected COM of cubes k..top must remain inside
    the support square of cube k-1. The bottom cube is supported by the table
    and is therefore not tested against another cube.

    This is a quasi-static geometric check. It does not model friction,
    impacts, compliance, or dynamic motion.
    """
    if cube_half <= 0 or safety_margin < 0 or safety_margin >= cube_half:
        raise ValueError("Invalid cube_half or safety_margin.")

    centers = [_xy(p, "center") for p in centers_xy]
    if len(centers) <= 1:
        return True, float(cube_half), "Single cube or empty tower."

    if yaws is None or len(yaws) == 0:
        angles = [0.0] * len(centers)
    else:
        if len(yaws) != len(centers):
            raise ValueError("yaws must have one value per cube.")
        angles = [float(a) for a in yaws]

    margins = []
    # Each support cube must support the COM of itself and every cube above.
    for support_index in range(len(centers) - 1):
        upper_centers = centers[support_index + 1 :]
        projected_com = np.mean(upper_centers, axis=0)
        margin = _point_in_square_margin(
            projected_com,
            centers[support_index],
            angles[support_index],
            cube_half,
        )
        margins.append(margin)

    minimum_margin = float(min(margins))
    if minimum_margin < safety_margin:
        return (
            False,
            minimum_margin,
            "Projected upper-substack COM is too close to or outside a support edge.",
        )
    return True, minimum_margin, "All cube interfaces pass the conservative support check."


def plan_next_placement(
    tower_centers_xy: Sequence[Sequence[float]],
    default_target_xy: Sequence[float],
    cube_half: float = 0.025,
    tower_yaws: Sequence[float] | None = None,
    desired_yaw: float | None = None,
    safety_margin: float = 0.003,
    max_center_correction: float = 0.012,
) -> PlacementPlan:
    """Plan a placement aligned with the visible/estimated top of a tower.

    If a tower already exists, the next cube is aligned with its top cube.
    Otherwise the configured tower target is used.

    The proposed center is rejected if the correction from the configured
    tower location is too large, or if the resulting stack fails the
    conservative support-polygon check.
    """
    base_target = _xy(default_target_xy, "default_target_xy")
    existing = [_xy(p, "tower center") for p in tower_centers_xy]

    if tower_yaws is None or len(tower_yaws) == 0:
        existing_yaws = [0.0] * len(existing)
    else:
        if len(tower_yaws) != len(existing):
            raise ValueError("tower_yaws must have one value per existing cube.")
        existing_yaws = [float(a) for a in tower_yaws]

    if desired_yaw is None:
        target_yaw = existing_yaws[-1] if existing_yaws else 0.0
    else:
        target_yaw = float(desired_yaw)

    if existing:
        target_xy = existing[-1].copy()
    else:
        target_xy = base_target.copy()

    correction = float(np.linalg.norm(target_xy - base_target))
    if correction > max_center_correction:
        return PlacementPlan(
            target_xy=tuple(map(float, target_xy)),
            target_yaw=target_yaw,
            predicted_com_xy=tuple(map(float, target_xy)),
            stable=False,
            minimum_support_margin=-correction,
            reason=(
                f"Observed tower top is {correction:.4f} m from its nominal "
                "target; refusing to propagate a potentially misplaced tower."
            ),
        )

    candidate_centers = existing + [target_xy]
    candidate_yaws = existing_yaws + [target_yaw]
    stable, margin, reason = assess_stack_stability(
        candidate_centers,
        candidate_yaws,
        cube_half=cube_half,
        safety_margin=safety_margin,
    )

    # The upper-substack COM after adding the new cube.
    predicted_com = np.mean(np.asarray(candidate_centers, dtype=float), axis=0)

    return PlacementPlan(
        target_xy=tuple(map(float, target_xy)),
        target_yaw=target_yaw,
        predicted_com_xy=tuple(map(float, predicted_com)),
        stable=stable,
        minimum_support_margin=float(margin),
        reason=reason,
    )


def estimate_tower_top_from_detection(
    detection: dict,
    camera_geometry,
    object_z: float,
) -> np.ndarray:
    """Reproject a YOLO mask centroid at a known tower-top height.

    `detection` must contain the image-space mask centroid fields `centroid_uv`
    or `centroid` as (u, v). This helper intentionally does not guess a height.
    """
    centroid = detection.get("centroid_uv", detection.get("centroid"))
    if centroid is None:
        raise ValueError("Detection has no image-space centroid.")
    uv = np.asarray(centroid, dtype=float)
    if uv.shape != (2,) or not np.all(np.isfinite(uv)):
        raise ValueError("Detection centroid must be a finite (u, v) pair.")
    return np.asarray(
        camera_geometry.pixel_to_world(float(uv[0]), float(uv[1]), object_z=object_z),
        dtype=float,
    )
