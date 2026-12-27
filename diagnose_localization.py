
from itertools import permutations

import numpy as np

from mtctc.config import MTCTCConfig
from mtctc.env import MTCTCEnv
from mtctc.instance_perception import RGBPerception


def optimal_matching(true_objects, detections):
    """
    Match RGB detections to ground-truth objects of the same color.

    Uses minimum-cost assignment when counts are equal.
    When counts differ, only accepts matches within 1.5 cm.
    """

    if not true_objects or not detections:
        return []

    true_xy = np.array(
        [obj["position"][:2] for obj in true_objects],
        dtype=float,
    )

    detected_xy = np.array(
        [det["position"][:2] for det in detections],
        dtype=float,
    )

    distances = np.linalg.norm(
        true_xy[:, None, :] - detected_xy[None, :, :],
        axis=2,
    )

    n_true, n_detected = distances.shape

    # Case 1: Equal numbers of real objects and detections.
    if n_true == n_detected:
        best_perm = min(
            permutations(range(n_detected)),
            key=lambda p: sum(
                distances[i, p[i]]
                for i in range(n_true)
            ),
        )

        return [
            (
                true_objects[i],
                detections[best_perm[i]],
                float(distances[i, best_perm[i]]),
            )
            for i in range(n_true)
        ]

    # Case 2: Different numbers.
    # Only accept physically plausible matches.
    MAX_MATCH_DISTANCE = 0.015  # 1.5 cm

    candidates = sorted(
        (
            float(distances[i, j]),
            i,
            j,
        )
        for i in range(n_true)
        for j in range(n_detected)
    )

    used_true = set()
    used_detected = set()
    matches = []

    for distance, i, j in candidates:

        if distance > MAX_MATCH_DISTANCE:
            break

        if i in used_true or j in used_detected:
            continue

        used_true.add(i)
        used_detected.add(j)

        matches.append(
            (
                true_objects[i],
                detections[j],
                distance,
            )
        )

    return matches


def main(seed=7):
    cfg = MTCTCConfig(seed=seed)
    env = MTCTCEnv(cfg=cfg, render=False)

    try:
        # Reset and capture the initial camera image.
        rgb = env.reset(seed)

        # Ground truth is used only in this diagnostic.
        true_objects = env.oracle_state()

        # Run the same RGB detector used by the agent.
        perception = RGBPerception(
            width=cfg.image_width,
            height=cfg.image_height,
            camera_xyz=np.array([0.50, 0.0, 1.85]),
            fovy_deg=cfg.camera_fovy_deg,
            table_z=cfg.table_top,
            cube_half=cfg.cube_half,
            table_centers=cfg.table_centers,
            table_half_size=cfg.table_half_size,
        )

        detections = perception.detect(rgb)

        print("\nCAMERA LOCALIZATION DIAGNOSTIC")
        print("=" * 65)
        print(f"Seed:                 {seed}")
        print(f"Image shape:          {rgb.shape}")
        print(f"Ground-truth cubes:   {len(true_objects)}")
        print(f"Detected objects:     {len(detections)}")

        colors = ("red", "green", "blue")
        all_errors = []

        for color in colors:
            true_group = [
                obj for obj in true_objects
                if obj["color"] == color
            ]
            detected_group = [
                det for det in detections
                if det["color"] == color
            ]

            matches = optimal_matching(true_group, detected_group)
            matched_true_ids = {
                obj["object_id"] for obj, det, error in matches
            }

            matched_detection_ids = {
                id(det) for obj, det, error in matches
            }

            unmatched_true = [
                obj for obj in true_group
                if obj["object_id"] not in matched_true_ids
            ]

            unmatched_detections = [
                det for det in detected_group
                if id(det) not in matched_detection_ids
            ]

            if unmatched_true:
                print("\nUnmatched ground-truth cubes:")
                for obj in unmatched_true:
                    print(
                        f"  {obj['object_id']}: "
                        f"{np.round(obj['position'], 4)}"
                    )

            if unmatched_detections:
                print("\nUnmatched camera detections:")
                for det in unmatched_detections:
                    print(
                        f"  position={np.round(det['position'], 4)}, "
                        f"area={det.get('pixel_area')}, "
                        f"confidence={det.get('confidence')}"
                    )

            print(f"\n--- {color.upper()} ---")
            print(
                f"Ground truth: {len(true_group)}, "
                f"detections: {len(detected_group)}, "
                f"matched: {len(matches)}"
            )

            color_errors = []

            for true_obj, detection, error in matches:
                true_pos = np.asarray(true_obj["position"])
                detected_pos = np.asarray(detection["position"])

                dx = detected_pos[0] - true_pos[0]
                dy = detected_pos[1] - true_pos[1]
                dz = detected_pos[2] - true_pos[2]

                error_cm = error * 100.0
                color_errors.append(error_cm)
                all_errors.append(error_cm)

                print(
                    f"{true_obj['object_id']:12s} "
                    f"error={error_cm:6.2f} cm | "
                    f"dx={dx * 100:+6.2f} cm "
                    f"dy={dy * 100:+6.2f} cm "
                    f"dz={dz * 100:+6.2f} cm"
                )

            if color_errors:
                print(
                    f"Mean XY error: {np.mean(color_errors):.2f} cm"
                )
                print(
                    f"Max XY error:  {np.max(color_errors):.2f} cm"
                )

        print("\n" + "=" * 65)
        print("OVERALL RESULTS")

        if all_errors:
            print(f"Matched objects: {len(all_errors)}")
            print(f"Mean XY error:   {np.mean(all_errors):.2f} cm")
            print(f"Median XY error: {np.median(all_errors):.2f} cm")
            print(f"Max XY error:    {np.max(all_errors):.2f} cm")
            print(
                "RMSE XY:         "
                f"{np.sqrt(np.mean(np.square(all_errors))):.2f} cm"
            )
        else:
            print("No objects could be matched.")

        print("\nDETECTION COUNTS")
        for color in colors:
            count = sum(
                det["color"] == color for det in detections
            )
            print(f"{color:5s}: {count}")

    finally:
        env.close()


if __name__ == "__main__":
    main(seed=7)
