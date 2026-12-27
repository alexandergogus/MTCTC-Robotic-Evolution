"""YOLO segmentation perception for MTCTC (RGB input only)."""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
from ultralytics import YOLO

from .camera_geometry import CameraGeometry
from .grasp_geometry import image_mask_orientation


class YOLOPerception:
    def __init__(
        self,
        model_path: str,
        width: int = 640,
        height: int = 360,
        camera_xyz: Tuple[float, float, float] = (0.50, 0.0, 1.85),
        fovy_deg: float = 43.0,
        table_z: float = 0.30,
        cube_half: float = 0.025,
        table_centers: Sequence[Tuple[float, float]] = (
            (0.50, -0.31), (0.50, 0.00), (0.50, 0.31)
        ),
        table_half_size: Tuple[float, float] = (0.27, 0.135),
        confidence: float = 0.25,
        device: Any = 0,
    ) -> None:
        self.model = YOLO(model_path)
        self.width = int(width)
        self.height = int(height)
        self.table_centers = np.asarray(table_centers, dtype=float)
        self.table_half_size = np.asarray(table_half_size, dtype=float)
        self.confidence = float(confidence)
        self.device = device
        self.object_z = float(table_z) + float(cube_half)
        self.geometry = CameraGeometry(
            width=self.width,
            height=self.height,
            camera_xyz=camera_xyz,
            fovy_deg=fovy_deg,
            object_z=self.object_z,
        )
        self.names = getattr(self.model, "names", {})

    def _inside_table_workspace(self, position: np.ndarray) -> bool:
        xy = np.asarray(position, dtype=float)[:2]
        for center in self.table_centers:
            if np.all(np.abs(xy - center) <= self.table_half_size):
                return True
        return False

    @staticmethod
    def _class_name(names: Any, class_id: int) -> str:
        if isinstance(names, dict):
            return str(names.get(class_id, class_id)).lower()
        if isinstance(names, (list, tuple)) and 0 <= class_id < len(names):
            return str(names[class_id]).lower()
        return str(class_id).lower()

    @staticmethod
    def _mask_to_image(mask_data: np.ndarray, width: int, height: int) -> np.ndarray:
        mask = np.asarray(mask_data)
        if mask.ndim != 2:
            raise ValueError(f"Expected a 2-D instance mask, got shape {mask.shape}")
        if mask.shape != (height, width):
            mask = cv2.resize(
                mask.astype(np.float32), (width, height), interpolation=cv2.INTER_NEAREST
            )
        return mask > 0.5

    def detect(self, rgb: np.ndarray) -> List[Dict[str, Any]]:
        """Return RGB-derived detections; never reads simulator state."""
        image = np.asarray(rgb)
        if image.ndim != 3 or image.shape[2] != 3:
            raise ValueError(f"Expected HxWx3 RGB image, got {image.shape}")
        if image.shape[:2] != (self.height, self.width):
            raise ValueError(
                f"Expected image {(self.height, self.width)}, got {image.shape[:2]}"
            )

        bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
        results = self.model.predict(
            source=bgr,
            imgsz=1280,
            conf=0.05,
            device=self.device,
            retina_masks=True,
            verbose=False,
        )
        detections: List[Dict[str, Any]] = []
        if not results:
            return detections

        result = results[0]
        print("\n=== YOLO RAW DETECTIONS ===")

        if result.boxes is not None:
            for i, box in enumerate(result.boxes):
                cls_id = int(box.cls[0].item())
                confidence = float(box.conf[0].item())
                xyxy = box.xyxy[0].cpu().numpy().tolist()

                print(
                    f"Detection {i}: "
                    f"class={self.model.names[cls_id]}, "
                    f"confidence={confidence:.4f}, "
                    f"bbox={xyxy}"
                )

        print(
            "[YOLO DEBUG]",
            "raw_boxes=", 0 if result.boxes is None else len(result.boxes),
            "raw_masks=", 0 if result.masks is None else len(result.masks),
        )
        if result.masks is None or result.boxes is None:
            return detections

        masks = result.masks.data.detach().cpu().numpy()
        classes = result.boxes.cls.detach().cpu().numpy().astype(int)
        confidences = result.boxes.conf.detach().cpu().numpy()
        names = getattr(result, "names", self.names)

        count = min(len(masks), len(classes), len(confidences))

        MIN_MASK_AREA = 60

        rejected_low_confidence = 0
        rejected_small_mask = 0

        for index in range(count):
            confidence = float(confidences[index])

            # The inference threshold is deliberately low so that we can
            # inspect candidate detections, but only accept sufficiently
            # confident objects into the robot's perception output.
            if confidence < self.confidence:
                rejected_low_confidence += 1
                continue

            binary = self._mask_to_image(masks[index], self.width, self.height)
            ys, xs = np.nonzero(binary)

            pixel_area = len(xs)

            if pixel_area < MIN_MASK_AREA:
                rejected_small_mask += 1
                continue

            u = float(xs.mean())
            v = float(ys.mean())
            position = self.geometry.pixel_to_world(u, v)
            if not self._inside_table_workspace(position):
                continue

            class_name = self._class_name(names, int(classes[index]))
            if class_name not in ("red_cube", "green_cube", "blue_cube"):
                continue
            color = class_name.removesuffix("_cube")

            yaw, orientation_confidence = image_mask_orientation(binary)
            x0, x1 = int(xs.min()), int(xs.max())
            y0, y1 = int(ys.min()), int(ys.max())
            detections.append({
                "color": color,
                "position": np.asarray(position, dtype=float).tolist(),
                "centroid_uv": [float(u), float(v)],
                "pixel_area": int(len(xs)),
                "bbox": [x0, y0, x1 - x0 + 1, y1 - y0 + 1],
                "confidence": float(confidences[index]),
                "yaw": float(yaw) if yaw is not None else 0.0,
                "yaw_valid": yaw is not None,
                "orientation_confidence": float(orientation_confidence),
            })
        print(
            "[YOLO DEBUG]",
            "accepted_detections=", len(detections),
            "rejected_low_confidence=", rejected_low_confidence,
            "rejected_small_mask=", rejected_small_mask,
        )
        return detections
