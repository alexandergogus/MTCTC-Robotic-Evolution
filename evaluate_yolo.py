from pathlib import Path
from ultralytics import YOLO


def main():
    model_path = Path(
        "runs/segment/runs/mtctc/yolo11s_seg_gpu/weights/best.pt"
    ).resolve()

    test_yaml = Path(
        "datasets/mtctc_yolo_test/data.yaml"
    ).resolve()

    if not model_path.exists():
        raise FileNotFoundError(f"Model not found: {model_path}")

    if not test_yaml.exists():
        raise FileNotFoundError(f"Dataset not found: {test_yaml}")

    print("Loading:", model_path)
    model = YOLO(str(model_path))

    print("\nEvaluating on independent test scenes...")

    metrics = model.val(
        data=str(test_yaml),
        split="val",
        imgsz=640,
        batch=8,
        device=0,
        workers=4,
        plots=True,
        project="runs/mtctc_eval",
        name="heldout_test",
        exist_ok=True,
    )

    print("\n========== TEST RESULTS ==========")
    print("Box mAP50:", metrics.box.map50)
    print("Box mAP50-95:", metrics.box.map)
    print("Mask mAP50:", metrics.seg.map50)
    print("Mask mAP50-95:", metrics.seg.map)


if __name__ == "__main__":
    main()
