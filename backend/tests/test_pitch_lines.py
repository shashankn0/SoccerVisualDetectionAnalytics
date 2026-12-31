import unittest
from unittest.mock import patch

import cv2
import numpy as np

import vision
from homography import camera_motion, small_gray, transform_points
from pitch_lines import LINES, snap_to_lines

PLAYERS = np.array([[-45, -10], [-40, 12], [-30, 0], [-20, -15], [-25, 18]], float)


def camera():
    """Pitch-to-image view of the left penalty area"""
    pitch = np.array([[-52.5, -34], [-10, -34], [-10, 34], [-52.5, 34]], np.float32)
    image = np.array([[420, 180], [1500, 200], [1850, 1000], [60, 960]], np.float32)
    return cv2.getPerspectiveTransform(pitch, image).astype(float)


def draw(to_image, lines=LINES):
    frame = np.full((1080, 1920, 3), (60, 120, 50), np.uint8)
    for line in lines:
        points = transform_points(to_image, line[line[:, 0] < 0] if len(line) else line)
        if len(points) > 1:
            cv2.polylines(frame, [np.round(points).astype(np.int32)], False, (235, 235, 235), 4, cv2.LINE_AA)
    return frame


def shifted(to_image, x, y):
    """Image-to-pitch fit that is wrong by a few pixels"""
    return np.linalg.inv(np.array([[1, 0, x], [0, 1, y], [0, 0, 1.0]]) @ to_image)


class SnapToLinesTests(unittest.TestCase):
    def error(self, matrix):
        feet = transform_points(camera(), PLAYERS)
        return np.linalg.norm(transform_points(matrix, feet) - PLAYERS, axis=1).max()

    def test_recovers_a_known_camera(self):
        start = shifted(camera(), 4, -3)
        fixed = snap_to_lines(start, draw(camera()))
        self.assertGreater(self.error(start), 0.15)
        self.assertLess(self.error(fixed), 0.1)

    def test_keeps_the_fit_without_paint(self):
        start = shifted(camera(), 4, -3)
        self.assertIs(snap_to_lines(start, draw(camera(), [])), start)

    def test_keeps_the_fit_with_too_few_lines(self):
        start = shifted(camera(), 4, -3)
        self.assertIs(snap_to_lines(start, draw(camera(), LINES[3:4])), start)

    def test_keeps_the_fit_when_the_refit_moves_too_far(self):
        start = shifted(camera(), 6, -5)
        with patch("pitch_lines.MAX_SHIFT", 2):
            self.assertIs(snap_to_lines(start, draw(camera())), start)


class CameraMotionTests(unittest.TestCase):
    def test_held_fit_follows_the_camera(self):
        texture = np.random.default_rng(0).integers(0, 255, (270, 480, 3), np.uint8)
        frame = cv2.resize(texture, (1920, 1080), interpolation=cv2.INTER_CUBIC)
        pan = np.array([[1, 0, 9], [0, 1, -4], [0, 0, 1.0]])
        motion = camera_motion(small_gray(frame), small_gray(cv2.warpPerspective(frame, pan, (1920, 1080))))
        point = np.array([900.0, 500.0])
        np.testing.assert_allclose(transform_points(motion, point), point + [9, -4], atol=0.3)

        tracker, start = vision.PitchTracker(hold=2), np.linalg.inv(camera())
        tracker.update(start)
        for steps in (1, 2):
            held, state = tracker.update(None, pan)
            self.assertEqual(state, "held")
            np.testing.assert_allclose(
                transform_points(held, point + np.multiply([9, -4], steps)), transform_points(start, point), atol=1e-6
            )

    def test_unrelated_frames_have_no_motion(self):
        noise = np.random.default_rng(1).integers(0, 255, (2, 135, 240), np.uint8)
        before, after = (cv2.resize(n, (960, 540), interpolation=cv2.INTER_CUBIC) for n in noise)
        self.assertIsNone(camera_motion(before, after))

    def test_blank_frames_have_no_motion(self):
        blank = np.zeros((540, 960), np.uint8)
        self.assertIsNone(camera_motion(blank, blank))


if __name__ == "__main__":
    unittest.main()
