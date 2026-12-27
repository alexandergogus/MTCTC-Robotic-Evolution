from pathlib import Path

from mtctc.config import MTCTCConfig
from mtctc.env import MTCTCEnv
from mtctc.yolo_perception import YOLOPerception


def main():
    cfg = MTCTCConfig(seed=7)

    model_path = (
        "runs/segment/runs/mtctc/"
        "yolo11s_seg_gpu/weights/best.pt"
    )

    env = MTCTCEnv(cfg)

    try:
        rgb = env.reset(seed=7)

        perception = YOLOPerception(
            model_path=model_path,
            width=cfg.image_width,
            height=cfg.image_height,
            camera_xyz=(0.50, 0.0, 1.85),
            fovy_deg=cfg.camera_fovy_deg,
            table_z=cfg.table_top,
            cube_half=cfg.cube_half,
            table_centers=cfg.table_centers,
            table_half_size=cfg.table_half_size,
            device=0,
        )

        detections = perception.detect(rgb)

        print("\nYOLO PERCEPTION TEST")
        print("=" * 60)

        print("Detected cubes:", len(detections))

        for color in ("red", "green", "blue"):
            color_detections = [
                d for d in detections
                if d["color"] == color
            ]

            print(
                f"{color:6s}: "
                f"{len(color_detections)}"
            )

        print("\nDETECTIONS")
        print("-" * 60)

        for i, detection in enumerate(detections):
            print(
                f"{i:02d} | "
                f"{detection['color']:5s} | "
                f"position={detection['position']} | "
                f"confidence={detection['confidence']:.3f}"
            )

        print("\nTest completed.")

    finally:
        env.close()


if __name__ == "__main__":
    main()
