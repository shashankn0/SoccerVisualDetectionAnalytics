import unittest

import cv2
import numpy as np

from homography import bbox_anchor, estimate_homography, transform_points


class HomographyTests(unittest.TestCase):
    def test_rejects_singular_fit_when_three_target_points_share_a_line(self):
        image = [[0, 0], [2, 0], [2, 2], [0, 2]]
        pitch = [[1, 0], [2, 0], [3, 0], [1, 1]]
        with self.assertRaises(ValueError):
            estimate_homography(image, pitch)

    def test_recovers_known_projection(self):
        expected = np.array([[0.2, 0.03, 4.0], [-0.01, 0.15, 2.0], [0.0002, 0.0001, 1.0]])
        image_points = np.array([[0, 0], [1000, 0], [1000, 600], [0, 600], [500, 300]], dtype=float)
        pitch_points = cv2.perspectiveTransform(image_points.reshape(-1, 1, 2), expected).reshape(-1, 2)
        actual, metrics = estimate_homography(image_points, pitch_points)
        projected = transform_points(actual, image_points)
        self.assertTrue(np.allclose(projected, pitch_points, atol=1e-5))
        self.assertLess(metrics["rmse_m"], 1e-5)

    def test_uses_player_feet_and_ball_center(self):
        self.assertEqual(bbox_anchor([10, 20, 30, 80], "player"), (20.0, 80.0))
        self.assertEqual(bbox_anchor([10, 20, 30, 40], "ball"), (20.0, 30.0))

    def test_rejects_collinear_points(self):
        points = [[0, 0], [1, 0], [2, 0], [3, 0]]
        with self.assertRaises(ValueError):
            estimate_homography(points, points)


if __name__ == "__main__":
    unittest.main()
