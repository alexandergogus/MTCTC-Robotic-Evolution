from __future__ import annotations

import numpy as np

from mtctc.planning import assign_colors, order_objects, tower_position_xy


# EVOLVE-BLOCK-START

APPROACH_HEIGHT = 0.12
GRASP_OFFSET = 0.010
LIFT_HEIGHT = 0.16
RELEASE_OFFSET = 0.010

MOVE_STEPS = 360
GRIPPER_STEPS = 180
WAIT_STEPS = 30

HAND_ORIENTATION = [
    0.0,
    0.7071067811865476,
    0.7071067811865476,
    0.0,
]


def quaternion_multiply(a, b):
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return [
        aw * bw - ax * bx - ay * by - az * bz,
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
    ]


def grasp_orientation(obj):
    yaw = float(obj.get("yaw", 0.0))
    q_yaw = [
        float(np.cos(yaw / 2.0)),
        0.0,
        0.0,
        float(np.sin(yaw / 2.0)),
    ]
    return quaternion_multiply(q_yaw, HAND_ORIENTATION)


def move(robot, position, orientation):
    return bool(
        robot.move_ee(
            np.asarray(position, dtype=float).tolist(),
            steps=MOVE_STEPS,
            orientation_wxyz=orientation,
        )
    )


def solve(robot, task=None):
    """RGB-only MTCTC policy. Exact simulator state is not exposed."""
    task = task or {}
    cfg = robot.cfg
    detections = robot.scan()

    if not detections:
        return {
            "success": False,
            "completed": 0,
            "attempted": 0,
            "detections": [],
            "assignment": {},
            "error": "No objects detected",
        }

    assignment, count_matrix = assign_colors(
        detections,
        cfg.table_centers,
    )
    jobs = order_objects(detections, assignment, cfg.table_centers)
    # Each colour has its own tower, even when multiple colours share a table.
    placed_per_color = {"red": 0, "green": 0, "blue": 0}

    log = {
        "success": False,
        "detections": detections,
        "count_matrix": np.asarray(count_matrix).tolist(),
        "assignment": dict(assignment),
        "completed": 0,
        "attempted": len(jobs),
        "failures": [],
    }

    robot.set_gripper(True, steps=GRIPPER_STEPS)

    for table, color, obj, _planned_level in jobs:
        source = np.asarray(obj["position"], dtype=float)
        target_xy = tower_position_xy(table, color, cfg.table_centers)
        tx, ty = float(target_xy[0]), float(target_xy[1])
        level = placed_per_color[color]

        target = np.array([
            tx,
            ty,
            cfg.table_top + cfg.cube_half
            + 2.0 * cfg.cube_half * level,
        ])
        orientation = grasp_orientation(obj)

        waypoints = [
            source + np.array([0.0, 0.0, APPROACH_HEIGHT]),
            source + np.array([0.0, 0.0, GRASP_OFFSET]),
            source + np.array([0.0, 0.0, LIFT_HEIGHT]),
            np.array([tx, ty, target[2] + LIFT_HEIGHT]),
            target + np.array([0.0, 0.0, RELEASE_OFFSET]),
        ]

        success = True
        for index, waypoint in enumerate(waypoints):
            reached = move(robot, waypoint, orientation)
            if not reached:
                success = False
                log["failures"].append({
                    "color": color,
                    "table": int(table),
                    "stage": int(index),
                })
                break

            if index == 1:
                robot.set_gripper(False, steps=GRIPPER_STEPS)
                robot.wait(steps=WAIT_STEPS)
            elif index == 4:
                robot.set_gripper(True, steps=GRIPPER_STEPS)
                robot.wait(steps=WAIT_STEPS)

        if success:
            placed_per_color[color] += 1
            log["completed"] += 1
        else:
            robot.set_gripper(True, steps=GRIPPER_STEPS)

    robot.wait(steps=cfg.stability_steps)
    log["placed_per_color"] = placed_per_color
    log["success"] = log["completed"] == len(jobs)
    return log

# EVOLVE-BLOCK-END
