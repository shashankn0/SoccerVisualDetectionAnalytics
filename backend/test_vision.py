import unittest
from unittest.mock import MagicMock, patch

import numpy as np

import vision
from eval import evaluate
from eval.gsr_pitch_labels import pose_label
from eval.pitch_reference import reference_fit
from eval.pitch_variants import weighted_ransac


class EvaluationTests(unittest.TestCase):
    def test_installed_bytetrack_preserves_ids_and_handles_empty_frames(self):
        tracker = vision.make_tracker()
        people = vision.sv.Detections(xyxy=np.array([[10., 15., 40., 75.]]),
                                      class_id=np.array([vision.PLAYER]), confidence=np.array([0.9]))
        first = vision.track_people(tracker, people, (1080, 1920))
        second = vision.track_people(tracker, people, (1080, 1920))
        self.assertEqual(len(first), 1)
        self.assertEqual(first.tracker_id.tolist(), second.tracker_id.tolist())
        self.assertEqual(second.class_id.tolist(), [vision.PLAYER])
        empty = vision.track_people(tracker, vision.sv.Detections.empty(), (1080, 1920))
        self.assertEqual(empty.tracker_id.tolist(), [])

    def test_residual_features_use_frame_size_and_mask_unobserved_positions(self):
        from eval.pitch_residuals import features
        points = np.array([[[40, 10], [75, 40]], [[80, 20], [30, 10]]])
        scores = np.array([[0.9, 0.3], [0.9, 0.5]])
        sizes = np.array([[[80, 40]], [[160, 80]]])
        expected = [[0.5, 0.25, 0.9, 0, 0, 0.3], [0.5, 0.25, 0.9, 0, 0, 0.5]]
        np.testing.assert_allclose(features(points, scores, sizes), expected)

    def test_inverse_camera_projection_uses_the_pitch_plane(self):
        from pnl_calibration import ground_inverse
        p = np.array([[12., 1., 500., 700.], [1., 7., 35., 200.], [.001, .003, 1., 1.]])
        world = np.array([[-30., 5.], [45., -12.]])
        pixels = vision.transform_points(p[:, [0, 1, 3]], world)
        np.testing.assert_allclose(vision.transform_points(ground_inverse(p), pixels), world)
        self.assertIsNone(ground_inverse(np.zeros((3, 4))))

    def test_pretrained_arc_points_lie_on_the_penalty_circle(self):
        for spot, arc in [(8, [10, 11]), (21, [18, 19])]:
            delta = vision.PRETRAINED_PITCH_M[arc] - vision.PRETRAINED_PITCH_M[spot]
            np.testing.assert_allclose(np.linalg.norm(delta, axis=1), [9.15, 9.15])

    def test_weighted_homography_rejects_a_low_confidence_outlier(self):
        xy = np.array([[0, 0], [0, 90], [120, 90], [120, 0], [60, 60], [30, 15]], dtype=float)
        pitch = xy * 0.1
        pitch[-1] = [90, 80]
        h = weighted_ransac(xy, pitch, [1, 1, 1, 1, 1, 0.51])
        np.testing.assert_allclose(vision.transform_points(h, xy[:-1]), pitch[:-1], atol=1e-5)

    def test_pitch_reference_reserves_people_and_writes_indexed_visible_labels(self):
        raw = np.array([[-15, -10], [-2, 5], [11, 16], [15, -7], [3, -6],
                        [-12, 11], [0, 0], [12, 3], [8, 14], [-5, -9]], dtype=float)
        feet = raw * 10 + [200, 200]
        h, fit, held = reference_fit(feet, raw, 3)
        self.assertFalse(set(fit) & set(held))
        np.testing.assert_allclose(vision.transform_points(h, feet[held]), raw[held], atol=1e-5)
        annotations = []
        for tid, ((x, y), (px, py)) in enumerate(zip(feet, raw)):
            pitch = {"x_bottom_middle": px, "y_bottom_middle": py}
            annotations.append({"track_id": tid, "category_id": 1, "bbox_pitch": pitch, "bbox_pitch_raw": pitch,
                                "bbox_image": {"x_center": x, "y": y - 10, "h": 10}})
        label = np.fromstring(pose_label(annotations, (400, 400), 3), sep=" ")[5:].reshape(32, 3)
        self.assertEqual(label[0].tolist(), [0, 0, 0])
        np.testing.assert_allclose(label[14], [0.5, (200-91.5)/400, 2])

    def test_pitch_square_input_restores_broadcast_pixel_coordinates(self):
        import torch
        model = MagicMock()
        kp = MagicMock()
        kp.__len__.return_value = 1
        kp.xy = torch.tensor([[[160., 480.]]])
        kp.conf = torch.tensor([[0.75]])
        model.predict.return_value[0].keypoints = kp
        xy, scores = vision.detect_keypoints({"pitch": model, "device": "cpu"}, np.zeros((108, 192, 3), np.uint8))
        self.assertEqual(model.predict.call_args.args[0].shape, (640, 640, 3))
        np.testing.assert_allclose(xy, [[48, 81]])
        np.testing.assert_allclose(scores, [0.75])

    def test_each_track_has_one_vote_regardless_of_length_or_cluster_order(self):
        tracks = np.array([10, 10, 10, 10, 11])
        gt = np.array([0, 0, 0, 0, 1])
        pred = np.array([0, 0, 0, 1, 0])
        for clusters in (pred, 1 - pred):
            self.assertEqual(evaluate.team_counts(clusters, gt, tracks), (3, 5, 1, 2))

    def test_ball_matches_any_label_and_separates_estimates(self):
        def ball(x):
            return {"category_id": 4, "bbox_image": {"x_center": x, "y_center": 0}}

        frames = [(None, [ball(100), ball(0)]), (None, []), (None, [ball(10)])]
        candidates = [[(0, 0, 0.9)], [], [(10, 0, 0.9)]]
        with patch.object(evaluate, "ball_for", return_value=(frames, candidates)):
            scores = evaluate.eval_ball(["fixture"], "valid", {})
        self.assertEqual(scores["frames_with_ball_label"], 2)
        self.assertEqual(scores["raw"], {"precision": 1.0, "recall": 1.0})
        self.assertEqual(scores["tracked"], {"precision": 0.667, "recall": 1.0})
        self.assertEqual(scores["detected_positions"]["correct"], 2)
        self.assertEqual(scores["estimated_positions"], {"precision": 0.0, "count": 1, "correct": 0})


class BallTrackingTests(unittest.TestCase):
    def test_multiclass_ball_centres_excludes_people(self):
        candidates = vision.ball_centres([[0, 0, 20, 40], [80, 10, 90, 20]], [.9, .6], [vision.PLAYER, vision.BALL])
        self.assertEqual(candidates, [(85., 15., .6)])
        self.assertEqual(vision.ball_centres([], [], []), [])

    def test_fills_short_gap_and_marks_it_estimated(self):
        cands = [[(100, 100, 0.9)], [], [], [(130, 100, 0.8)]]
        out = vision.track_ball(cands)
        self.assertEqual(out[0], (100, 100, False))
        self.assertTrue(out[1][2] and out[2][2])
        self.assertAlmostEqual(out[1][0], 110)
        self.assertEqual(out[3], (130, 100, False))

    def test_rejects_jump_and_leaves_long_gap_empty(self):
        cands = [[(100, 100, 0.9)], [(900, 900, 0.9)]] + [[]] * 15 + [[(120, 100, 0.9)]]
        out = vision.track_ball(cands, max_gap=10)
        self.assertIsNone(out[1])  # 800 px in one frame is not the ball
        self.assertTrue(all(o is None for o in out[1:-1]))


    def test_leaves_a_stationary_false_ball_for_a_stronger_one(self):
        fake = (500, 500, 0.4)  # e.g. a spare ball by the touchline, detected every frame
        cands = [[fake]] + [[fake, (100 + 5 * i, 100, 0.9)] for i in range(1, 12)]
        out = vision.track_ball(cands)
        self.assertEqual(out[0][:2], (500, 500))
        self.assertEqual(out[11][:2], (155, 100))  # switched to the confident, moving ball


class GoalkeeperTests(unittest.TestCase):
    GK, P = vision.GOALKEEPER, vision.PLAYER

    def test_stays_unassigned_when_one_team_is_visible(self):
        xy = np.array([[10.0, 5.0], [12.0, 6.0], [50.0, 0.0]])
        team = vision.assign_goalkeepers(xy, np.array([0, 0, -1]), np.array([self.P, self.P, self.GK]))
        self.assertEqual(team[2], -1)

    def test_joins_the_nearer_team(self):
        xy = np.array([[-30.0, 0.0], [30.0, 0.0], [45.0, 2.0]])
        team = vision.assign_goalkeepers(xy, np.array([0, 1, -1]), np.array([self.P, self.P, self.GK]))
        self.assertEqual(team[2], 1)


class PitchTrackerTests(unittest.TestCase):
    def test_holds_then_drops(self):
        t, H = vision.PitchTracker(hold=2), np.eye(3)
        self.assertEqual(t.update(H)[1], "measured")
        self.assertEqual(t.update(None)[1], "held")
        self.assertEqual(t.update(None)[1], "held")
        self.assertEqual(t.update(None), (None, "none"))

    def test_too_few_keypoints_gives_none(self):
        self.assertIsNone(vision.pitch_homography(np.zeros((32, 2)), np.zeros(32)))


if __name__ == "__main__":
    unittest.main()
