from collections import defaultdict

import numpy as np

from mtctc.config import MTCTCConfig
from mtctc.env import MTCTCEnv
from mtctc.yolo_perception import YOLOPerception


MODEL_PATH = (
    "runs/segment/runs/mtctc/yolo11s_seg_gpu/weights/best.pt"
)

SEEDS = range(20000, 20050)
MATCH_THRESHOLD = 0.08


def match_detections(ground_truth, detections):
    candidates = []

    for gt_idx, gt in enumerate(ground_truth):
        for det_idx, det in enumerate(detections):
            distance = np.linalg.norm(
                np.asarray(gt["position"][:2])
                - np.asarray(det["position"][:2])
            )
            candidates.append((distance, gt_idx, det_idx))

    candidates.sort(key=lambda x: x[0])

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

    return (
        errors,
        len(ground_truth) - len(matched_gt),
        len(detections) - len(matched_det),
    )


def main():
    cfg = MTCTCConfig()
    env = MTCTCEnv(cfg)

    try:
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

        all_errors = []
        total_gt = 0
        total_det = 0
        total_matched = 0
        total_missed = 0
        total_extra = 0

        scene_errors = []
        failed_scenes = []

        print("\nMULTI-SEED YOLO LOCALIZATION EVALUATION")
        print("=" * 65)

        for i, seed in enumerate(SEEDS, start=1):
            rgb = env.reset(seed=seed)

            detections = perception.detect(rgb)
            ground_truth = env.oracle_state()

            gt_by_color = defaultdict(list)
            det_by_color = defaultdict(list)

            for obj in ground_truth:
                gt_by_color[obj["color"]].append(obj)

            for det in detections:
                det_by_color[det["color"]].append(det)

            seed_errors = []
            seed_matched = 0
            seed_missed = 0
            seed_extra = 0

            for color in ("red", "green", "blue"):
                errors, missed, extra = match_detections(
                    gt_by_color[color],
                    det_by_color[color],
                )

                seed_errors.extend(errors)
                seed_matched += len(errors)
                seed_missed += missed
                seed_extra += extra

            all_errors.extend(seed_errors)

            total_gt += len(ground_truth)
            total_det += len(detections)
            total_matched += seed_matched
            total_missed += seed_missed
            total_extra += seed_extra

            if seed_errors:
                scene_errors.append(
                    np.mean(seed_errors) * 100
                )

            if seed_missed or seed_extra or seed_matched != 18:
                failed_scenes.append(seed)

            print(
                f"[{i:02d}/{len(SEEDS)}] "
                f"Seed {seed}: "
                f"det={len(detections):2d}, "
                f"matched={seed_matched:2d}/18, "
                f"missed={seed_missed}, "
                f"extra={seed_extra}, "
                f"mean_error="
                f"{np.mean(seed_errors) * 100:.3f} cm"
                if seed_errors else
                f"[{i:02d}/{len(SEEDS)}] Seed {seed}: "
                f"No successful matches"
            )

        print("\n" + "=" * 65)
        print("AGGREGATE RESULTS")
        print("=" * 65)

        precision = total_matched / total_det if total_det else 0
        recall = total_matched / total_gt if total_gt else 0

        print(f"Scenes evaluated: {len(SEEDS)}")
        print(f"Ground-truth objects: {total_gt}")
        print(f"Detections: {total_det}")
        print(f"Matched: {total_matched}")
        print(f"Missed: {total_missed}")
        print(f"Extra: {total_extra}")
        print(f"Precision: {precision:.4f}")
        print(f"Recall: {recall:.4f}")

        if all_errors:
            errors_cm = np.asarray(all_errors) * 100

            print("\nLOCALIZATION ERROR")
            print(f"Mean:   {errors_cm.mean():.3f} cm")
            print(f"Median: {np.median(errors_cm):.3f} cm")
            print(f"Std:    {errors_cm.std():.3f} cm")
            print(f"P90:    {np.percentile(errors_cm, 90):.3f} cm")
            print(f"Max:    {errors_cm.max():.3f} cm")

        if scene_errors:
            print("\nPER-SCENE MEAN ERROR")
            print(f"Mean: {np.mean(scene_errors):.3f} cm")
            print(f"Std:  {np.std(scene_errors):.3f} cm")
            print(f"Worst scene: {np.max(scene_errors):.3f} cm")

        print("\nScenes with missed/extra objects:")
        print(failed_scenes if failed_scenes else "None")

    finally:
        env.close()


if __name__ == "__main__":
    main()
