from __future__ import annotations

import numpy as np

from .scene import COLOR_ORDER


# Each color has its own permanent tower location on every table.
# The offsets are along the table's Y axis.
COLOR_TOWER_Y_OFFSETS = {
    "red": 0.0,
    "green": -0.095,
    "blue": 0.095,
}

def nearest_table(position, table_centers):
    """Return the index of the closest table to an XY position."""
    xy = np.asarray(position, dtype=float)[:2]

    distances = [
        float(np.linalg.norm(xy - np.asarray(center, dtype=float)[:2]))
        for center in table_centers
    ]

    return int(np.argmin(distances))


def tower_position_xy(table, color, table_centers):
    """Return the fixed XY centre of a color's tower on a given table."""
    if color not in COLOR_TOWER_Y_OFFSETS:
        raise ValueError(f"Unknown cube color: {color}")

    center = np.asarray(table_centers[int(table)], dtype=float)[:2].copy()
    center[1] += COLOR_TOWER_Y_OFFSETS[color]

    return center


def count_detections_by_table(detections, table_centers):
    """
    Count camera detections by table and color.

    Rows: tables.
    Columns: COLOR_ORDER.
    """
    counts = np.zeros((len(table_centers), len(COLOR_ORDER)), dtype=int)

    for detection in detections:
        color = detection.get("color")

        if color not in COLOR_ORDER:
            continue

        position = detection.get("position")

        if position is None or len(position) < 2:
            continue

        table = nearest_table(position, table_centers)
        color_index = COLOR_ORDER.index(color)

        counts[table, color_index] += 1

    return counts


def assign_colors(detections, table_centers):
    """
    Independently assign each color to the table with the most
    detected cubes of that color.

    Returns:
        assignment: {color: table_index}
        counts: table-by-color integer matrix

    Ties are resolved deterministically in favor of the lowest
    table index.
    """
    counts = count_detections_by_table(detections, table_centers)

    assignment = {}

    for color_index, color in enumerate(COLOR_ORDER):
        assignment[color] = int(np.argmax(counts[:, color_index]))

    return assignment, counts


def order_objects(detections, assignment, table_centers):
    """
    Produce manipulation jobs.

    Each job is:
        (table, color, detection, tower_level)

    Objects are ordered by distance from their assigned tower.
    """
    jobs = []

    for color in COLOR_ORDER:
        if color not in assignment:
            continue

        table = int(assignment[color])
        target_xy = tower_position_xy(table, color, table_centers)

        objects = [
            detection
            for detection in detections
            if detection.get("color") == color
            and detection.get("position") is not None
        ]

        objects.sort(
            key=lambda detection: float(
                np.linalg.norm(
                    np.asarray(detection["position"], dtype=float)[:2]
                    - target_xy
                )
            )
        )

        for level, detection in enumerate(objects):
            jobs.append((table, color, detection, level))

    return jobs