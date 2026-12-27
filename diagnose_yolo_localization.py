from collections import defaultdict

import numpy as np

from mtctc.config import MTCTCConfig
from mtctc.env import MTCTCEnv
from mtctc.yolo_perception import YOLOPerception


MODEL_PATH = (
    "runs/segment/runs/mtctc/yolo11s_seg_gpu/weights/best.pt"
)

# Maximum allowed distance for a detection-to-object match.
MATCH_THRESHOLD = 0.08  # meters


def match_detections(ground_truth, detections):
    """
    Greedy one-to-one matching by XY distance.
    Pairs farther than MATCH_THRESHOLD are treated as unmatched.
    """
    candidates = []

    for gt_idx, gt in enumerate(ground_truth):
        for det_idx, det in enumerate(detections):
            distance = np.linalg.norm(
                np.asarray(gt["position"][:2])
                - np.asarray(det["position"][:2])
            )
            candidates.append((distance, gt_idx, det_idx))

    candidates.sort(key=lambda item: item[0])

    matched_gt = set()
    matched_det = set()
    errors = []

    for distance, gt_idx, det_idx in candidates:
        if distance > MATCH_THRESHOLD:
            break

        if gt_idx in matched_gt or det_idx in matched_det:
            continue

        matched_gt.add(gt_idx)
        matched_det.add(det_idx)
        errors.append(distance)

    unmatched_gt = [
        i for i in range(len(ground_truth))
        if i not in matched_gt
    ]
    unmatched_det = [
        i for i in range(len(detections))
        if i not in matched_det
    ]

    return errors, unmatched_gt, unmatched_det


def main():
    cfg = MTCTCConfig(seed=7)
    env = MTCTCEnv(cfg)

    try:
        rgb = env.reset(seed=7)

        perception = YOLOPerception(
            model_path=MODEL_PATH,
            width=cfg.image_width,
            height=cfg.image_height,
            camera_xyz=(0.50, 0.0, 1.85),
            fovy_deg=cfg.camera_fovy_deg,
            table_z=cfg.table_top,
            cube_half=cfg.cube_half,
            table_centers=cfg.table_centers,
            table_half_size=cfg.table_half_size,
            confidence_threshold=0.25,
            device=0,
        )

        detections = perception.detect(rgb)
        ground_truth = env.oracle_state()

        gt_by_color = defaultdict(list)
        det_by_color = defaultdict(list)

        for obj in ground_truth:
            gt_by_color[obj["color"]].append(obj)

        for det in detections:
            det_by_color[det["color"]].append(det)

        all_errors = []
        total_gt = 0
        total_det = 0
        total_matches = 0

        print("\nYOLO LOCALIZATION DIAGNOSTIC")
        print("=" * 65)
        print(f"Ground-truth objects: {len(ground_truth)}")
        print(f"YOLO detections:      {len(detections)}")
        print(f"Match threshold:      {MATCH_THRESHOLD * 100:.1f} cm")

        for color in ("red", "green", "blue"):
            gt = gt_by_color[color]
            det = det_by_color[color]

            errors, missed, extra = match_detections(gt, det)

            total_gt += len(gt)
            total_det += len(det)
            total_matches += len(errors)
            all_errors.extend(errors)

            precision = len(errors) / len(det) if det else 0.0
            recall = len(errors) / len(gt) if gt else 0.0

            print(f"\n--- {color.upper()} ---")
            print(f"Ground truth: {len(gt)}")
            print(f"Detections:   {len(det)}")
            print(f"Matched:      {len(errors)}")
            print(f"Missed:       {len(missed)}")
            print(f"Extra:        {len(extra)}")
            print(f"Precision:    {precision:.4f}")
            print(f"Recall:       {recall:.4f}")

            if errors:
                errors_cm = np.asarray(errors) * 100
                print(f"Mean XY error: {errors_cm.mean():.3f} cm")
                print(f"Max XY error:  {errors_cm.max():.3f} cm")

            if missed:
                print("Missed object IDs:")
                for idx in missed:
                    print(" ", gt[idx]["object_id"])

            if extra:
                print("Unmatched detections:")
                for idx in extra:
                    print(
                        f"  position={det[idx]['position']}, "
                        f"confidence={det[idx]['confidence']:.3f}"
                    )

        print("\n" + "=" * 65)
        print("OVERALL")

        precision = total_matches / total_det if total_det else 0.0
        recall = total_matches / total_gt if total_gt else 0.0

        print(f"Matched:   {total_matches}/{total_gt}")
        print(f"Precision: {precision:.4f}")
        print(f"Recall:    {recall:.4f}")

        if all_errors:
            errors_cm = np.asarray(all_errors) * 100
            print(f"Mean XY localization error: {errors_cm.mean():.3f} cm")
            print(f"Median XY localization error: {np.median(errors_cm):.3f} cm")
            print(f"Max XY localization error: {errors_cm.max():.3f} cm")
            print(
                "90th percentile error: "
                f"{np.percentile(errors_cm, 90):.3f} cm"
            )

    finally:
        env.close()


if __name__ == "__main__":
    main()
