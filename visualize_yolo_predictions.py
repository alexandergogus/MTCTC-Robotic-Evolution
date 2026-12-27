from pathlib import Path
from ultralytics import YOLO

def main():
    model_path = Path(
        "runs/segment/runs/mtctc/yolo11s_seg_gpu/weights/best.pt"
    )

    image_dir = Path(
        "datasets/mtctc_yolo_test/images/val"
    )

    model = YOLO(str(model_path))

    images = sorted(
        p for p in image_dir.iterdir()
        if p.suffix.lower() in {".png", ".jpg", ".jpeg"}
    )[:20]

    if not images:
        raise RuntimeError(f"No images found in {image_dir}")

    print(f"Visualizing {len(images)} unseen images...")

    model.predict(
        source=[str(p) for p in images],
        imgsz=640,
        conf=0.25,
        device=0,
        retina_masks=True,
        save=True,
        project="runs/mtctc_predictions",
        name="heldout_visual",
        exist_ok=True,
    )

    print("Predictions saved to:")
    print("runs/mtctc_predictions/heldout_visual")


if __name__ == "__main__":
    main()
