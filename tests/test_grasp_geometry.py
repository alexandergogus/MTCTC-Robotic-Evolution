import unittest

import cv2
import numpy as np

from mtctc.grasp_geometry import image_mask_orientation, image_mask_yaw


class TestImageMaskYaw(unittest.TestCase):
    def make_rotated_rectangle(self, angle_deg, size=(72, 28)):
        mask = np.zeros((160, 160), dtype=np.uint8)
        rect = ((80, 80), size, angle_deg)
        points = cv2.boxPoints(rect).astype(np.int32)
        cv2.fillConvexPoly(mask, points, 1)
        return mask

    def test_rotated_rectangle_returns_finite_axis(self):
        mask = self.make_rotated_rectangle(30)
        yaw = image_mask_yaw(mask)
        self.assertIsNotNone(yaw)
        self.assertTrue(np.isfinite(yaw))
        # OpenCV angle is in image coordinates; world Y is inverted.
        expected = np.deg2rad(-30)
        error = abs((yaw - expected + np.pi / 2) % np.pi - np.pi / 2)
        self.assertLess(error, np.deg2rad(5))

    def test_nearly_square_mask_marks_yaw_unobservable(self):
        mask = np.zeros((100, 100), dtype=np.uint8)
        cv2.rectangle(mask, (30, 30), (69, 69), 1, -1)
        yaw, confidence = image_mask_orientation(mask)
        self.assertIsNone(yaw)
        self.assertEqual(confidence, 0.0)

    def test_tiny_mask_returns_none(self):
        mask = np.zeros((20, 20), dtype=np.uint8)
        mask[5:8, 5:8] = 1
        self.assertIsNone(image_mask_yaw(mask))


if __name__ == "__main__":
    unittest.main()
