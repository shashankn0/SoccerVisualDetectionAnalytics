import unittest
from unittest.mock import MagicMock

import numpy as np

import small_ball
import vision


class TiledBallTests(unittest.TestCase):
    def test_tile_offsets_and_overlap_ownership(self):
        model = MagicMock()
        left, right = MagicMock(), MagicMock()
        left.boxes.data.cpu.return_value.numpy.return_value = np.array(
            [[10, 10, 16, 16, 0.8, 0], [78, 20, 82, 24, 0.9, 0], [4, 3, 14, 15, 0.9, 2]]
        )
        right.boxes.data.cpu.return_value.numpy.return_value = np.array(
            [[8, 20, 12, 24, 0.85, 0], [1, 10, 5, 14, 0.5, 0]]
        )
        model.predict.return_value = [left, right]
        result = small_ball.tiled_ball_candidates({"players": model, "device": "cpu"}, np.zeros((90, 160, 3), np.uint8))
        self.assertEqual(result, [(13, 13, 0.8), (80, 22, 0.85)])

    def test_tiles_extend_both_ends_and_mark_interpolation(self):
        track = [None, None, (20, 50, False), (25, 50, False), (30, 50, False), None, None]
        tiles = [[(10, 50, 0.5)], [], [], [], [], [], [(40, 50, 0.5)]]
        out = small_ball.extend_ball_track(track, tiles)
        self.assertEqual(out[:2], [(10, 50, False), (15, 50, True)])
        self.assertEqual(out[-2:], [(35, 50, True), (40, 50, False)])
        self.assertEqual(out[2:5], track[2:5])

    def test_distant_tile_cannot_start_or_join_a_track(self):
        track = [(20, 50, False)] * 3 + [None] * 3
        tiles = [[(900, 900, 0.99)]] * len(track)
        self.assertEqual(small_ball.extend_ball_track(track, tiles), track)
        self.assertEqual(small_ball.extend_ball_track([None] * 6, tiles), [None] * 6)

    def test_static_filter_requires_measured_cameras_and_no_nearby_player(self):
        track = [(100, 50, False)] * 3
        empty = vision.sv.Detections.empty()
        measured = (empty, None, np.eye(3), "measured")
        held = (empty, None, np.eye(3), "held")
        self.assertEqual(small_ball.reject_static_ball_paths(track, [measured] * 3), [None] * 3)
        self.assertEqual(small_ball.reject_static_ball_paths(track, [measured, held, measured]), track)
        nearby = vision.sv.Detections(xyxy=np.array([[97.0, 40.0, 105.0, 51.0]]))
        meta = [(nearby, None, np.eye(3), "measured")] * 3
        self.assertEqual(small_ball.reject_static_ball_paths(track, meta), track)

    def test_bridge_must_respect_next_position(self):
        track = [(10, 10, False)] * 3 + [None] + [(800, 700, False)] * 3
        tiles = [[], [], [], [(11, 10, 0.95)], [], [], []]
        self.assertIsNone(small_ball.extend_ball_track(track, tiles)[3])


class SmallBallTests(unittest.TestCase):
    def test_channels_preserve_batch_and_color(self):
        frames = small_ball.torch.zeros(5, 32, 32, 3)
        frames[:, :, :, 1] = 255
        for color in (False, True):
            batch = small_ball.features(frames, color)
            self.assertEqual(small_ball.network(color).eval()(batch).shape, (5, 1))
            if color:
                self.assertEqual(batch[0, 1, 0, 0], 1)

    def test_empty_and_edge_crops(self):
        frame = np.zeros((128, 256, 3), np.uint8)
        self.assertEqual(len(small_ball.proposals(frame)), 0)
        self.assertEqual(small_ball.crops(frame, [(0, 0), (255, 127)]).shape, (2, 32, 32, 3))

    def test_extension_respects_motion_and_preserves_reports(self):
        track = [(0, 1, False), (8, 1, False), None, None]
        hits = [[], [], [(16, 1, 0.9)], [(450, 1, 0.99)]]
        empty = [[]] * 4
        self.assertEqual(small_ball.recover_small_ball(track, hits, empty, empty), track[:2] + [(16, 1, False), None])
        self.assertEqual(track[2], None)

    def test_independent_confirmation_required(self):
        hits = [[(i * 9, 1, 0.9)] for i in range(4)]
        empty = [[]] * 4
        self.assertEqual(small_ball.recover_small_ball([None] * 4, hits, empty, empty), [None] * 4)
        self.assertTrue(all(small_ball.recover_small_ball([None] * 4, hits, hits, empty)))
        static = [hits[0]] * 4
        self.assertEqual(small_ball.recover_small_ball([None] * 4, static, static, empty), [None] * 4)


if __name__ == "__main__":
    unittest.main()
