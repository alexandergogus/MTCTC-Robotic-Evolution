from pathlib import Path
import torch
from ultralytics import YOLO


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is not available!")

    print("GPU:", torch.cuda.get_device_name(0))
    print("VRAM:", round(
        torch.cuda.get_device_properties(0).total_memory / 1024**3, 2
    ), "GB")

    dataset_yaml = Path(
        "datasets/mtctc_yolo/data.yaml"
    ).resolve()

    if not dataset_yaml.exists():
        raise FileNotFoundError(dataset_yaml)

    # Small segmentation model with pretrained weights.
    model = YOLO("yolo11s-seg.pt")

    results = model.train(
        data=str(dataset_yaml),

        # Training
        epochs=100,
        imgsz=640,
        batch=8,

        # GPU
        device=0,
        workers=4,
        cache="ram",
        amp=True,

        # Optimization
        optimizer="AdamW",
        lr0=0.001,
        cos_lr=True,
        weight_decay=0.0005,

        # Validation
        val=True,
        patience=20,
        plots=True,

        # Reproducibility
        seed=42,
        deterministic=True,

        # Output
        project="runs/mtctc",
        name="yolo11s_seg_gpu",
        exist_ok=True,
        verbose=True,
    )

    print("\nTraining completed!")
    print("Results:", results.save_dir)
    print(
        "Best model:",
        Path(results.save_dir) / "weights" / "best.pt"
    )


if __name__ == "__main__":
    main()
