
from pathlib import Path

import cv2
import numpy as np


ROOT = Path("datasets/mtctc_yolo")
SPLIT = "val"
NUM_IMAGES = 6

CLASS_NAMES = {
    0: "red",
    1: "green",
    2: "blue",
}

COLORS = {
    0: (0, 0, 255),
    1: (0, 255, 0),
    2: (255, 0, 0),
}


def visualize(image_path, label_path):
    image = cv2.imread(str(image_path))

    if image is None:
        raise RuntimeError(f"Cannot read {image_path}")

    height, width = image.shape[:2]

    if not label_path.exists():
        raise FileNotFoundError(label_path)

    lines = label_path.read_text(encoding="utf-8").splitlines()

    for line in lines:
        values = line.split()

        if len(values) < 7 or len(values[1:]) % 2 != 0:
            raise ValueError(f"Invalid YOLO polygon: {line}")

        class_id = int(values[0])

        if class_id not in CLASS_NAMES:
            raise ValueError(f"Unknown class ID: {class_id}")

        coords = np.asarray(
            [float(x) for x in values[1:]],
            dtype=np.float32,
        ).reshape(-1, 2)

        points = coords.copy()
        points[:, 0] *= width
        points[:, 1] *= height

        points = np.round(points).astype(np.int32)

        color = COLORS[class_id]

        cv2.polylines(
            image,
            [points],
            isClosed=True,
            color=color,
            thickness=2,
        )

        center = points.mean(axis=0).astype(int)

        cv2.putText(
            image,
            CLASS_NAMES[class_id],
            tuple(center),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.4,
            color,
            1,
            cv2.LINE_AA,
        )

    return image, len(lines)


def main():
    image_dir = ROOT / "images" / SPLIT
    label_dir = ROOT / "labels" / SPLIT

    image_paths = sorted(image_dir.glob("*.jpg"))[:NUM_IMAGES]

    if not image_paths:
        raise RuntimeError("No images found.")

    previews = []

    for image_path in image_paths:
        label_path = label_dir / f"{image_path.stem}.txt"

        image, count = visualize(image_path, label_path)

        print(f"{image_path.name}: {count} instances")

        previews.append(image)

    # Arrange previews in a 2-column grid.
    target_width = 640
    resized = []

    for image in previews:
        scale = target_width / image.shape[1]
        new_height = int(image.shape[0] * scale)

        resized.append(
            cv2.resize(image, (target_width, new_height))
        )

    rows = []

    for i in range(0, len(resized), 2):
        row_images = resized[i:i + 2]

        if len(row_images) == 1:
            row_images.append(np.zeros_like(row_images[0]))

        rows.append(np.hstack(row_images))

    preview = np.vstack(rows)

    output = ROOT / "dataset_preview.jpg"

    cv2.imwrite(str(output), preview)

    print("\nSaved:", output.resolve())


if __name__ == "__main__":
    main()
