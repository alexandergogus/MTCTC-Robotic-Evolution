"""
Safety checks for MTCTC's oracle-assisted manipulation diagnostics.

This module is intended for diagnose_full_stacking.py. It is NOT an
RGB-only policy module: it reads simulator state for diagnostic verification.
The autonomous agent must not import or call these functions.
"""

from __future__ import annotations

from typing import Iterable, Mapping, Any
import numpy as np


def _xyz(value: Any, label: str = "position") -> np.ndarray:
    arr = np.asarray(value, dtype=float).reshape(-1)
    if arr.size < 3 or not np.all(np.isfinite(arr[:3])):
        raise ValueError(f"{label} must contain three finite coordinates; got {value!r}")
    return arr[:3].copy()


def cube_positions(env) -> dict[str, np.ndarray]:
    """
    Return {cube_name: world_xyz} using MTCTCEnv._cube_meta() and data.xpos.

    The current MTCTC metadata uses meta['body'] for the MuJoCo body ID.
    """
    result: dict[str, np.ndarray] = {}
    for meta in env._cube_meta():
        name = str(meta["name"])
        body_id = int(meta["body"])
        result[name] = _xyz(env.data.xpos[body_id], f"position of {name}")
    return result


def snapshot_cubes(
    env,
    names: Iterable[str] | None = None,
) -> dict[str, np.ndarray]:
    """Snapshot all cubes, or only the named cubes, before a risky movement."""
    current = cube_positions(env)
    if names is None:
        return {name: pos.copy() for name, pos in current.items()}

    wanted = set(names)
    missing = wanted.difference(current)
    if missing:
        raise KeyError(f"Unknown cube names in snapshot: {sorted(missing)}")
    return {name: current[name].copy() for name in wanted}


def displacement_report(
    env,
    before: Mapping[str, Any],
    *,
    tolerance: float = 0.008,
) -> dict:
    """
    Compare protected cubes with their previous positions.

    A displacement above 8 mm is treated as an unintended disturbance by
    default. Returns details; it does not silently modify the environment.
    """
    if tolerance <= 0:
        raise ValueError("tolerance must be positive")

    after = cube_positions(env)
    entries = []
    moved = []

    for name, old_value in before.items():
        if name not in after:
            entries.append({
                "name": name,
                "missing": True,
                "displacement": float("inf"),
                "horizontal": float("inf"),
                "moved": True,
            })
            moved.append(name)
            continue

        old = _xyz(old_value, f"snapshot for {name}")
        new = after[name]
        delta = new - old
        total = float(np.linalg.norm(delta))
        horizontal = float(np.linalg.norm(delta[:2]))
        is_moved = total > tolerance or horizontal > tolerance

        entries.append({
            "name": name,
            "before": old.tolist(),
            "after": new.tolist(),
            "displacement": total,
            "horizontal": horizontal,
            "moved": is_moved,
        })
        if is_moved:
            moved.append(name)

    return {
        "ok": not moved,
        "tolerance": float(tolerance),
        "moved_names": moved,
        "entries": entries,
    }


def bilateral_contact_ok(
    contact_report: Mapping[str, Any],
    *,
    min_bilateral_frames: int = 5,
) -> tuple[bool, str]:
    """
    Validate the contact dictionary already printed by the diagnostic.

    Expected keys include both_contacts_now and both_contact_frames.
    Requiring a few bilateral frames avoids accepting a single transient
    contact sample.
    """
    if not isinstance(contact_report, Mapping):
        return False, "Contact report is not a mapping."

    both_now = bool(contact_report.get("both_contacts_now", False))
    both_frames = int(contact_report.get("both_contact_frames", 0) or 0)

    left_frames = int(contact_report.get("left_contact_frames", 0) or 0)
    right_frames = int(contact_report.get("right_contact_frames", 0) or 0)

    if both_frames >= min_bilateral_frames:
        return True, (
            f"Bilateral contact verified for {both_frames} frames "
            f"(left={left_frames}, right={right_frames})."
        )

    if both_now and min_bilateral_frames <= 1:
        return True, "Bilateral contact is currently present."

    return False, (
        "Bilateral contact rejected: "
        f"both_now={both_now}, both_frames={both_frames}, "
        f"left_frames={left_frames}, right_frames={right_frames}; "
        f"need at least {min_bilateral_frames} bilateral frames."
    )


def lift_ok(
    before_position: Any,
    after_position: Any,
    *,
    min_vertical_lift: float = 0.05,
    max_horizontal_drift: float = 0.05,
) -> tuple[bool, dict]:
    """
    Confirm the object followed the gripper after a lift command.

    A controller return value alone is not accepted as proof of a grasp.
    """
    before = _xyz(before_position, "pre-lift cube position")
    after = _xyz(after_position, "post-lift cube position")
    delta = after - before

    vertical = float(delta[2])
    horizontal = float(np.linalg.norm(delta[:2]))
    ok = vertical >= min_vertical_lift and horizontal <= max_horizontal_drift

    return ok, {
        "vertical_lift": vertical,
        "horizontal_drift": horizontal,
        "min_vertical_lift": float(min_vertical_lift),
        "max_horizontal_drift": float(max_horizontal_drift),
        "ok": bool(ok),
    }


def placement_ok(
    actual_position: Any,
    expected_position: Any,
    *,
    xy_tolerance: float = 0.012,
    z_tolerance: float = 0.012,
) -> tuple[bool, dict]:
    """Check the released cube's final centre against its intended tower slot."""
    actual = _xyz(actual_position, "actual placement position")
    expected = _xyz(expected_position, "expected placement position")

    xy_error = float(np.linalg.norm(actual[:2] - expected[:2]))
    z_error = float(abs(actual[2] - expected[2]))
    ok = xy_error <= xy_tolerance and z_error <= z_tolerance

    return ok, {
        "actual": actual.tolist(),
        "expected": expected.tolist(),
        "xy_error": xy_error,
        "z_error": z_error,
        "xy_tolerance": float(xy_tolerance),
        "z_tolerance": float(z_tolerance),
        "ok": bool(ok),
    }


def stability_ok(
    before_settle: Any,
    after_settle: Any,
    *,
    max_displacement: float = 0.004,
) -> tuple[bool, dict]:
    """Check that a released cube does not continue moving while settling."""
    before = _xyz(before_settle, "pre-settle position")
    after = _xyz(after_settle, "post-settle position")
    displacement = float(np.linalg.norm(after - before))
    ok = displacement <= max_displacement

    return ok, {
        "displacement": displacement,
        "max_displacement": float(max_displacement),
        "ok": bool(ok),
    }


def print_displacement_report(report: Mapping[str, Any], stage: str) -> None:
    """Readable console output for the diagnostic log."""
    print("\n" + "-" * 70)
    print(f"PROTECTED-CUBE CHECK: {stage}")
    print("-" * 70)

    for item in report.get("entries", []):
        if item.get("missing"):
            print(f"{item['name']}: MISSING FROM ENVIRONMENT")
            continue

        status = "MOVED" if item["moved"] else "OK"
        print(
            f"{item['name']}: {status}; "
            f"total={item['displacement']:.5f} m, "
            f"horizontal={item['horizontal']:.5f} m"
        )

    if report.get("ok", False):
        print("Protected cubes remain within the displacement tolerance.")
    else:
        print("STOP: at least one previously placed cube was displaced.")
        print("Moved cubes:", report.get("moved_names", []))
