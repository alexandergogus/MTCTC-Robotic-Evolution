from __future__ import annotations

import random
from pathlib import Path

import cv2
import mujoco
import numpy as np

from .config import MTCTCConfig
from .env import MTCTCEnv


CLASS_IDS = {
    "red": 0,
    "green": 1,
    "blue": 2,
}

CLASS_NAMES = [
    "red_cube",
    "green_cube",
    "blue_cube",
]


class DatasetGenerator:
    """Generate YOLO instance-segmentation data from MuJoCo."""

    def __init__(
        self,
        output_dir="datasets/mtctc_yolo",
        config=None,
        seed=42,
        val_fraction=0.2,
        settle=True,
        strict_visibility=True,
    ):
        self.cfg = config or MTCTCConfig()
        self.output_dir = Path(output_dir).resolve()

        self.seed = int(seed)
        self.val_fraction = float(val_fraction)
        self.settle = bool(settle)
        self.strict_visibility = bool(strict_visibility)

        if not 0.0 < self.val_fraction < 1.0:
            raise ValueError("val_fraction must be between 0 and 1.")

        self.image_dirs = {
            "train": self.output_dir / "images" / "train",
            "val": self.output_dir / "images" / "val",
        }

        self.label_dirs = {
            "train": self.output_dir / "labels" / "train",
            "val": self.output_dir / "labels" / "val",
        }

        for directory in (
            *self.image_dirs.values(),
            *self.label_dirs.values(),
        ):
            directory.mkdir(parents=True, exist_ok=True)

        self.expected_geom_type = int(mujoco.mjtObj.mjOBJ_GEOM)

    def _render_rgb(self, env):
        env.renderer.disable_segmentation_rendering()
        env.renderer.update_scene(env.data, camera="overview")
        return env.renderer.render().copy()

    def _render_segmentation(self, env):
        env.renderer.enable_segmentation_rendering()

        try:
            env.renderer.update_scene(env.data, camera="overview")
            return env.renderer.render().copy()
        finally:
            env.renderer.disable_segmentation_rendering()

    @staticmethod
    def _mask_to_polygon(mask, epsilon=1.0):
        """Convert a binary instance mask into a YOLO polygon."""

        contours, _ = cv2.findContours(
            mask.astype(np.uint8),
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE,
        )

        if not contours:
            return None

        # Use the largest external contour.
        contour = max(contours, key=cv2.contourArea)

        if cv2.contourArea(contour) < 3:
            return None

        perimeter = cv2.arcLength(contour, True)
        approx = cv2.approxPolyDP(
            contour,
            epsilon * perimeter / 100.0,
            True,
        )

        points = approx.reshape(-1, 2)

        if len(points) < 3:
            points = contour.reshape(-1, 2)

        if len(points) < 3:
            return None

        return points

    def _make_yolo_label(self, class_id, polygon):
        """Format one instance in YOLO segmentation format."""

        height = self.cfg.image_height
        width = self.cfg.image_width

        values = [str(class_id)]

        for x, y in polygon:
            x_norm = np.clip(float(x) / width, 0.0, 1.0)
            y_norm = np.clip(float(y) / height, 0.0, 1.0)

            values.append(f"{x_norm:.6f}")
            values.append(f"{y_norm:.6f}")

        return " ".join(values)

    def _extract_instances(self, env, segmentation):
        """Extract one mask per cube using its MuJoCo geom ID."""

        if segmentation.ndim != 3 or segmentation.shape[2] != 2:
            raise ValueError(
                "Expected MuJoCo segmentation image with shape (H, W, 2), "
                f"got {segmentation.shape}"
            )

        geom_ids = segmentation[:, :, 0]
        object_types = segmentation[:, :, 1]

        labels = []
        visible_instances = 0

        for meta in env.scene_ids["cubes"]:
            geom_id = int(meta["geom"])
            color = meta["color"]

            if color not in CLASS_IDS:
                raise ValueError(f"Unknown cube color: {color}")

            mask = (
                (geom_ids == geom_id)
                & (object_types == self.expected_geom_type)
            )

            pixel_count = int(np.count_nonzero(mask))

            if pixel_count == 0:
                message = (
                    f"Cube {meta['name']} is not visible in the camera."
                )

                if self.strict_visibility:
                    raise RuntimeError(message)

                print("WARNING:", message)
                continue

            polygon = self._mask_to_polygon(mask)

            if polygon is None:
                message = f"Could not create polygon for {meta['name']}."

                if self.strict_visibility:
                    raise RuntimeError(message)

                print("WARNING:", message)
                continue

            label = self._make_yolo_label(
                CLASS_IDS[color],
                polygon,
            )

            labels.append(label)
            visible_instances += 1

        return labels, visible_instances

    def _save_sample(self, env, sample_index, split):
        rgb = self._render_rgb(env)
        segmentation = self._render_segmentation(env)

        expected_shape = (
            self.cfg.image_height,
            self.cfg.image_width,
            3,
        )

        if rgb.shape != expected_shape:
            raise ValueError(
                f"Unexpected RGB shape: {rgb.shape}, "
                f"expected {expected_shape}"
            )

        labels, visible_count = self._extract_instances(
            env,
            segmentation,
        )

        expected_count = len(env.scene_ids["cubes"])

        if self.strict_visibility and visible_count != expected_count:
            raise RuntimeError(
                f"Expected {expected_count} visible cubes, "
                f"got {visible_count}."
            )

        filename = f"mtctc_{sample_index:06d}"

        image_path = self.image_dirs[split] / f"{filename}.jpg"
        label_path = self.label_dirs[split] / f"{filename}.txt"

        # MuJoCo returns RGB; OpenCV writes BGR.
        success = cv2.imwrite(
            str(image_path),
            cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR),
            [cv2.IMWRITE_JPEG_QUALITY, 95],
        )

        if not success:
            raise IOError(f"Could not save image: {image_path}")

        label_path.write_text(
            "\n".join(labels) + "\n",
            encoding="utf-8",
        )

        return visible_count

    def _write_yaml(self):
        """Create the Ultralytics dataset configuration."""

        root = self.output_dir.as_posix()

        yaml_text = (
            f"path: {root}\n"
            "train: images/train\n"
            "val: images/val\n"
            "names:\n"
            "  0: red_cube\n"
            "  1: green_cube\n"
            "  2: blue_cube\n"
        )

        yaml_path = self.output_dir / "data.yaml"
        yaml_path.write_text(yaml_text, encoding="utf-8")

        return yaml_path

    def generate(self, num_images=100):
        """Generate a reproducible train/validation dataset."""

        num_images = int(num_images)

        if num_images < 2:
            raise ValueError("Generate at least two images.")

        indices = list(range(num_images))

        random.Random(self.seed).shuffle(indices)

        val_count = max(
            1,
            round(num_images * self.val_fraction),
        )

        val_indices = set(indices[:val_count])

        print("\nMTCTC YOLO DATASET GENERATION")
        print("=" * 55)
        print("Output:", self.output_dir)
        print("Images:", num_images)
        print("Train:", num_images - val_count)
        print("Validation:", val_count)
        print()

        env = MTCTCEnv(cfg=self.cfg, render=False)

        total_instances = 0

        try:
            for index in range(num_images):
                sample_seed = self.seed + index

                env.reset(seed=sample_seed)

                if self.settle:
                    for _ in range(self.cfg.settle_steps):
                        mujoco.mj_step(env.model, env.data)

                split = "val" if index in val_indices else "train"

                visible = self._save_sample(
                    env,
                    index,
                    split,
                )

                total_instances += visible

                if (index + 1) % 10 == 0 or index == 0:
                    print(
                        f"[{index + 1:5d}/{num_images}] "
                        f"split={split:5s} "
                        f"visible={visible}"
                    )

        finally:
            env.close()

        yaml_path = self._write_yaml()

        print("\nGENERATION COMPLETE")
        print("=" * 55)
        print("Total images:", num_images)
        print("Total instance labels:", total_instances)
        print("Average instances/image:", total_instances / num_images)
        print("Dataset YAML:", yaml_path)

        return yaml_path
