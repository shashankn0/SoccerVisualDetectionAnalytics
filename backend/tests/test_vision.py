import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np

import vision
from eval import evaluate


class EvaluationTests(unittest.TestCase):
    def test_installed_bytetrack_preserves_ids_and_handles_empty_frames(self):
        tracker = vision.make_tracker()
        people = vision.sv.Detections(
            xyxy=np.array([[10.0, 15.0, 40.0, 75.0]]), class_id=np.array([vision.PLAYER]), confidence=np.array([0.9])
        )
        first = vision.track_people(tracker, people, (1080, 1920))
        second = vision.track_people(tracker, people, (1080, 1920))
        self.assertEqual(len(first), 1)
        self.assertEqual(first.tracker_id.tolist(), second.tracker_id.tolist())
        self.assertEqual(second.class_id.tolist(), [vision.PLAYER])
        empty = vision.track_people(tracker, vision.sv.Detections.empty(), (1080, 1920))
        self.assertEqual(empty.tracker_id.tolist(), [])

    def test_inverse_camera_projection_uses_the_pitch_plane(self):
        from pnl_calibration import ground_inverse

        p = np.array([[12.0, 1.0, 500.0, 700.0], [1.0, 7.0, 35.0, 200.0], [0.001, 0.003, 1.0, 1.0]])
        world = np.array([[-30.0, 5.0], [45.0, -12.0]])
        pixels = vision.transform_points(p[:, [0, 1, 3]], world)
        np.testing.assert_allclose(vision.transform_points(ground_inverse(p), pixels), world)
        self.assertIsNone(ground_inverse(np.zeros((3, 4))))

    def test_pretrained_arc_points_lie_on_the_penalty_circle(self):
        for spot, arc in [(8, [10, 11]), (21, [18, 19])]:
            delta = vision.PITCH_M[arc] - vision.PITCH_M[spot]
            np.testing.assert_allclose(np.linalg.norm(delta, axis=1), [9.15, 9.15])

    def test_pitch_square_input_restores_broadcast_pixel_coordinates(self):
        import torch

        model = MagicMock()
        kp = MagicMock()
        kp.__len__.return_value = 1
        kp.xy = torch.tensor([[[160.0, 480.0]]])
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
        candidates = vision.ball_centres([[0, 0, 20, 40], [80, 10, 90, 20]], [0.9, 0.6], [vision.PLAYER, vision.BALL])
        self.assertEqual(candidates, [(85.0, 15.0, 0.6)])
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
        fake = (500, 500, 0.4)  # A spare ball by the touchline may appear in every frame
        cands = [[fake]] + [[fake, (100 + 5 * i, 100, 0.9)] for i in range(1, 12)]
        out = vision.track_ball(cands)
        self.assertIsNone(out[0])  # Stationary clutter should not start a track
        self.assertEqual(out[11][:2], (155, 100))  # Prefer the confident moving ball

    def test_distant_reacquisition_never_draws_a_path_between_balls(self):
        near = [[(700 + 10 * i, 550, 0.85)] for i in range(5)]
        far = [[(1450 + 8 * i, 435, 0.9)] for i in range(5)]
        out = vision.track_ball(near + [[]] * 3 + far)
        self.assertEqual(out[4], (740, 550, False))
        self.assertEqual(out[5:8], [None] * 3)
        self.assertEqual(out[8], (1450, 435, False))

    def test_disagreement_ignores_spurious_dedicated_ball(self):
        player = [[(100 + 7 * i, 50, 0.18)] for i in range(15)]
        dedicated = [[(800, 150, 0.95)] for _ in player]
        out = vision.track_ball(vision.fuse_ball_sources(dedicated, player))
        self.assertEqual(out, [(100 + 7 * i, 50, False) for i in range(15)])

    def test_short_weak_path_is_suppressed(self):
        clutter = [[(500 + 3 * i, 100, 0.25)] for i in range(8)]
        self.assertEqual(vision.track_ball(clutter), [None] * len(clutter))

    def test_duplicate_detections_do_not_supply_temporal_support(self):
        self.assertEqual(vision.track_ball([[(10, 30, 0.4)] * 8, [(20, 30, 0.4)] * 8]), [None, None])


class TrackLabelTests(unittest.TestCase):
    def test_hard_cut_resets_tracker_without_reusing_ids(self):
        tracker = vision.ShotTracker()
        det = vision.sv.Detections(
            xyxy=np.array([[10.0, 15.0, 40.0, 75.0]]), class_id=np.array([vision.PLAYER]), confidence=np.array([0.9])
        )
        frame = np.full((96, 128, 3), 40, dtype=np.uint8)
        first, first_cut = tracker.update(det, frame)
        same_shot, same_cut = tracker.update(det, frame + 5)
        new_shot, cut = tracker.update(det, frame + 32)
        settled, settled_cut = tracker.update(det, frame + 37)
        self.assertFalse(first_cut or same_cut or settled_cut)
        self.assertTrue(cut)
        self.assertEqual(len(first), 1)
        self.assertEqual(first.tracker_id.tolist(), same_shot.tracker_id.tolist())
        self.assertNotEqual(first.tracker_id.tolist(), new_shot.tracker_id.tolist())
        self.assertEqual(len(new_shot), 1)
        self.assertEqual(new_shot.tracker_id.tolist(), settled.tracker_id.tolist())

    def test_track_labels_stay_fixed_and_conflicting_team_abstains(self):
        frames = []
        for i in range(5):
            det = vision.sv.Detections(
                xyxy=np.tile([10.0, 15.0, 40.0, 75.0], (5, 1)),
                tracker_id=np.arange(1, 6),
                class_id=np.array(
                    [
                        vision.PLAYER,
                        vision.PLAYER,
                        vision.GOALKEEPER,
                        vision.PLAYER if i == 0 else vision.REFEREE,
                        vision.REFEREE if i < 3 else vision.PLAYER,
                    ]
                ),
            )
            frames.append((det, np.array([0, i % 2, -1, 1 if i == 0 else -1, -1]), None, "none"))

        for det, team, _, _ in vision.stabilize_track_labels(frames):
            self.assertEqual(
                det.class_id.tolist(), [vision.PLAYER, vision.PLAYER, vision.GOALKEEPER, vision.REFEREE, vision.UNKNOWN]
            )
            self.assertEqual(team.tolist(), [0, -1, -1, -1, -1])

    def test_repeated_referee_evidence_keeps_ambiguous_track_out_of_teams(self):
        frames = []
        for i in range(15):
            role = vision.REFEREE if i % 5 == 0 else vision.PLAYER
            det = vision.sv.Detections(
                xyxy=np.array([[10.0, 15.0, 40.0, 75.0]]), tracker_id=np.array([1]), class_id=np.array([role])
            )
            frames.append((det, np.array([-1 if role == vision.REFEREE else 0]), None, "none"))
        for det, team, _, _ in vision.stabilize_track_labels(frames):
            self.assertEqual(det.class_id.tolist(), [vision.UNKNOWN])
            self.assertEqual(team.tolist(), [-1])


class ShirtColourTests(unittest.TestCase):
    def test_hsv_teams_on_three_saved_validation_frames(self):
        seq, split = "SNGS-021", "valid"
        if not (evaluate.GSR / split / seq / "Labels-GameState.json").is_file():
            self.skipTest("requires the local SNGS-021 validation clip")
        frames = evaluate.load_seq(split, seq)

        def labelled_crops(index):
            path, annotations = frames[index]
            image = vision.cv2.imread(str(path))
            self.assertIsNotNone(image, str(path))
            return [
                (vision.sv.crop_image(image, evaluate.xyxy(a)).copy(), a["attributes"]["team"] == "right")
                for a in annotations
                if a["category_id"] == 1 and a["attributes"]["team"] in ("left", "right")
            ]

        fit_crops = [crop for i in range(vision.HSV_FIT_FRAMES) for crop, _ in labelled_crops(i)]
        predict = vision.fit_hsv_teams(fit_crops)
        offset = None
        for index in (100, 350, 600):
            with self.subTest(frame=frames[index][0].name):
                crops, labels = zip(*labelled_crops(index), strict=True)
                expected = np.asarray(labels, dtype=int)
                actual = predict(crops)
                if offset is None:
                    offset = int(np.sum(actual == 1 - expected) > np.sum(actual == expected))
                self.assertEqual(set(expected), {0, 1})
                self.assertEqual(set(actual) & {0, 1}, {0, 1})
                self.assertGreaterEqual(np.mean(actual == (expected ^ offset)), 0.75)

    def test_hsv_teams_reject_grass_and_distinct_kits(self):
        def shirt(bgr):
            return np.full((20, 20, 3), bgr, dtype=np.uint8)

        white, dark, grass, purple = map(shirt, [(240, 240, 240), (25, 25, 25), (0, 140, 0), (210, 0, 140)])
        predict = vision.fit_hsv_teams([white, dark, grass])
        a, b, c, d = predict([white, dark, grass, purple])
        self.assertEqual({a, b}, {0, 1})
        self.assertEqual((c, d), (-1, -1))


class PitchTrackerTests(unittest.TestCase):
    def test_holds_then_drops(self):
        t, H = vision.PitchTracker(hold=2), np.eye(3)
        self.assertEqual(t.update(H)[1], "measured")
        self.assertEqual(t.update(None)[1], "held")
        self.assertEqual(t.update(None)[1], "held")
        self.assertEqual(t.update(None), (None, "none"))

    def test_too_few_keypoints_gives_none(self):
        self.assertIsNone(vision.pitch_homography(np.zeros((32, 2)), np.zeros(32)))

    def test_team_method_defaults_agree_and_are_hsv(self):
        import ast
        import inspect
        from pathlib import Path

        tree = ast.parse(Path(vision.__file__).read_text(encoding="utf-8"))
        cli_default = next(
            kw.value.value
            for node in ast.walk(tree)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "add_argument"
            and node.args
            and isinstance(node.args[0], ast.Constant)
            and node.args[0].value == "--team-method"
            for kw in node.keywords
            if kw.arg == "default"
        )
        defaults = {
            inspect.signature(vision.run_video).parameters["team_method"].default,
            inspect.signature(vision._render).parameters["team_method"].default,
            cli_default,
        }
        self.assertEqual(defaults, {"hsv"})

    def test_fetch_gsr_rejects_oversized_zip_member_before_read(self):
        import tempfile
        from pathlib import Path
        from unittest.mock import MagicMock

        from eval import fetch_gsr

        zf = MagicMock()
        member = MagicMock(filename="SNGS-001/Labels-GameState.json", file_size=fetch_gsr.MAX_MEMBER_BYTES + 1)
        with tempfile.TemporaryDirectory() as root:
            with self.assertRaises(ValueError):
                fetch_gsr.write_member(zf, member, Path(root) / "Labels-GameState.json")
        zf.read.assert_not_called()

    def test_load_seq_rejects_non_bare_file_name(self):
        import json
        import tempfile
        from pathlib import Path

        with tempfile.TemporaryDirectory() as root:
            seq_dir = Path(root) / "valid" / "SNGS-TEST"
            seq_dir.mkdir(parents=True)
            for bad_name in ("../secret.jpg", "sub/000001.jpg", "..\\evil.jpg"):
                payload = {
                    "images": [{"image_id": 1, "file_name": bad_name, "is_labeled": True}],
                    "annotations": [],
                }
                (seq_dir / "Labels-GameState.json").write_text(json.dumps(payload), encoding="utf-8")
                with patch.object(evaluate, "GSR", Path(root)):
                    with self.assertRaises(ValueError):
                        evaluate.load_seq("valid", "SNGS-TEST")

    def test_render_rejects_a_short_second_read(self):
        nobody = np.array([], dtype=int)
        people = vision.sv.Detections(xyxy=np.empty((0, 4)), class_id=nobody, tracker_id=nobody)
        meta = (people, nobody, None, "none")
        info = vision.sv.VideoInfo(width=16, height=16, fps=25)
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(vision.sv.VideoInfo, "from_video_path", return_value=info),
            patch.object(vision.sv, "get_video_frames_generator", return_value=iter([np.zeros((16, 16, 3), np.uint8)])),
            patch.object(vision, "draw_pitch", return_value=np.zeros((70, 105, 3), np.uint8)),
            patch.object(vision.cv2, "VideoWriter"),
            self.assertRaisesRegex(ValueError, "longer than"),
        ):
            vision._render("clip.mp4", Path(tmp) / "out.mp4", [meta, meta], [None, None])

    def test_run_video_replaces_earlier_results_only_on_success(self):
        frames = [np.zeros((16, 16, 3), dtype=np.uint8) for _ in range(3)]
        empty = vision.sv.Detections.empty()

        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(vision, "load_models", return_value={"device": "cpu"}),
            patch.object(vision.pnl_calibration, "available", return_value=False),
            patch.object(vision.sv, "get_video_frames_generator", side_effect=lambda *_a, **_kw: iter(frames)),
            patch.object(vision, "fit_hsv_teams"),
            patch.object(vision, "people_and_ball", return_value=(empty, [])),
            patch.object(vision, "detect_people", return_value=empty),
            patch.object(vision, "detect_keypoints", return_value=(np.zeros((32, 2)), np.zeros(32))),
            patch.object(vision, "ball_candidates", return_value=[]),
            patch.object(vision, "_render") as render,
        ):
            clip = Path(tmp) / "clip.mp4"
            results = [Path(tmp) / "clip_phase2.mp4", Path(tmp) / "clip_positions.csv"]
            for path in results:
                path.write_text("earlier")

            with self.assertRaises(vision.VideoLimitError):
                vision.run_video(clip, out_dir=tmp, max_frames=2)
            render.side_effect = RuntimeError("render boom")
            with self.assertRaises(RuntimeError):
                vision.run_video(clip, out_dir=tmp)
            with patch.object(vision.sv, "get_video_frames_generator", side_effect=lambda *_a, **_kw: iter([])):
                with self.assertRaisesRegex(ValueError, "no readable frames"):
                    vision.run_video(clip, out_dir=tmp)
            self.assertEqual([p.read_text() for p in results], ["earlier", "earlier"])

            render.side_effect = lambda _video, out, *_a, **_kw: out.write_text("new")
            replace = Path.replace

            def locked_csv(self, target):
                if Path(target).suffix == ".csv":
                    raise PermissionError("open in Excel")
                return replace(self, target)

            with patch.object(Path, "replace", locked_csv), self.assertRaises(PermissionError):
                vision.run_video(clip, out_dir=tmp)
            self.assertEqual([p.read_text() for p in results], ["earlier", "earlier"])

            vision.run_video(clip, out_dir=tmp)
            self.assertEqual(results[0].read_text(), "new")
            self.assertTrue(results[1].read_text().startswith("frame,"))
            self.assertEqual(sorted(Path(tmp).iterdir()), results)


if __name__ == "__main__":
    unittest.main()
