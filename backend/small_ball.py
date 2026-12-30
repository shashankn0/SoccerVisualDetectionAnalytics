"""Experiment: find the ball in more frames of 1080p video

--tiled-ball runs the detector on two zoomed-in halves of the frame
--small-ball-weights adds a small network trained with python -m eval.train_small_ball
"""

import math
from pathlib import Path

import cv2
import numpy as np
import supervision as sv
import torch
from torch import nn

from homography import transform_points
from vision import BALL, BALL_CONF, BALL_MAX_GAP, BALL_MAX_JUMP


def proposals(frame):
    """Find small bright spots that could be the ball"""
    half = cv2.resize(frame, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(half, cv2.COLOR_BGR2GRAY)
    diff = cv2.subtract(cv2.blur(gray, (5, 5)), cv2.blur(gray, (17, 17)))
    y, x = np.where((diff >= 10) & (diff == cv2.dilate(diff, np.ones((9, 9), np.uint8))))
    # Limit peaks per band so the crowd cannot take every slot
    ids = []
    for band in range(6):
        idx = np.flatnonzero(y * 6 // gray.shape[0] == band)
        ids.extend(idx[np.argsort(-diff[y[idx], x[idx]].astype(int))[:48]])
    return np.column_stack((x[ids], y[ids])) * 2 + 1


def crops(frame, points):
    padded = cv2.copyMakeBorder(frame, 24, 24, 24, 24, cv2.BORDER_REPLICATE)
    return np.asarray(
        [cv2.resize(padded[y : y + 48, x : x + 48], (32, 32), interpolation=cv2.INTER_AREA) for x, y in points],
        dtype=np.uint8,
    )


def features(batch, color):
    b, g, r = batch.float().permute(3, 0, 1, 2) / 255
    light = 0.114 * b + 0.587 * g + 0.299 * r
    layers = [light - 0.5]
    if color:
        layers.extend([g - (r + b) / 2, r - b])
    return torch.stack(layers, dim=1)


def network(color):
    layers = []
    channels = 3 if color else 1
    for width in (12, 24, 32, 48):
        layers.extend(
            [nn.Conv2d(channels, width, 3, padding=1, bias=False), nn.BatchNorm2d(width), nn.ReLU(), nn.MaxPool2d(2)]
        )
        channels = width
    return nn.Sequential(*layers, nn.Flatten(), nn.Linear(48 * 2 * 2, 1))


class SmallBall:
    def __init__(self, weights, device):
        self.device = device
        checkpoint = torch.load(Path(weights), map_location="cpu", weights_only=True)
        self.color = checkpoint["color"]
        self.threshold = checkpoint["threshold"]
        self.model = network(self.color)
        self.model.load_state_dict(checkpoint["state"])
        self.model.to(device).eval()

    @torch.inference_mode()
    def __call__(self, frame):
        points = proposals(frame)
        if not len(points):
            return []
        batch = torch.as_tensor(crops(frame, points), device=self.device)
        scores = self.model(features(batch, self.color)).sigmoid().flatten().cpu().numpy()
        return [
            (int(points[i, 0]), int(points[i, 1]), float(scores[i]))
            for i in np.argsort(-scores)[:3]
            if scores[i] >= self.threshold
        ]


def tiled_ball_candidates(models, frame):
    """Detect the ball in two overlapping halves of the frame"""
    width = frame.shape[1]
    overlap = max(1, width // 16)
    split = width // 2
    offsets = (0, max(0, split - overlap))
    tiles = [frame[:, left : left + width - offsets[1]] for left in offsets]
    results = models["players"].predict(
        tiles, imgsz=1280, conf=BALL_CONF, classes=None, verbose=False, device=models["device"]
    )
    candidates = []
    for side, (left, result) in enumerate(zip(offsets, results, strict=True)):
        for x1, y1, x2, y2, score, cls in result.boxes.data.cpu().numpy():
            x = left + (x1 + x2) / 2
            if cls == BALL and (x >= split) == bool(side):
                candidates.append((float(x), float((y1 + y2) / 2), float(score)))
    return candidates


def reject_static_ball_paths(track, frames_meta):
    """Drop paths that stay at one spot on the pitch with no player nearby"""
    result = track.copy()
    start = 0
    for end in range(len(track) + 1):
        if end < len(track) and track[end] is not None:
            continue
        measured = []
        for i in range(start, end):
            det, _, matrix, state = frames_meta[i]
            if state != "measured" or track[i][2] or matrix is None:
                continue
            # A held camera can make a fixed mark look like it moved
            point = transform_points(matrix, track[i][:2])
            if len(det):
                feet = det.get_anchors_coordinates(sv.Position.BOTTOM_CENTER)
                if np.any(np.linalg.norm(transform_points(matrix, feet) - point, axis=1) < 6):
                    break
            measured.append(point)
        else:
            # shortcut: Also drops a real ball left alone at a restart, handle restarts before making this the default
            if len(measured) >= 3 and np.linalg.norm(np.ptp(measured, axis=0)) < 2:
                result[start:end] = [None] * (end - start)
        start = end + 1
    return result


def extend_ball_track(track, tiles, max_jump=BALL_MAX_JUMP, max_gap=BALL_MAX_GAP):
    """Add tile detections that continue an existing path"""
    result = track.copy()
    for direction in (1, -1):
        indices = range(len(track)) if direction == 1 else reversed(range(len(track)))
        for i in indices:
            if result[i] is not None or not tiles[i]:
                continue
            for gap in range(1, min(4, max_gap + 1) + 1):
                anchor = i - direction * gap
                earlier = anchor - 2 * direction
                if not 0 <= earlier < len(result):
                    break
                if result[anchor] is None:
                    continue
                if result[earlier] is None or result[anchor - direction] is None:
                    break
                x, y = result[anchor][:2]
                vx, vy = (x - result[earlier][0]) / 2, (y - result[earlier][1]) / 2
                expected = (x + gap * vx, y + gap * vy)
                best = min(tiles[i], key=lambda b: math.dist(expected, b[:2]))
                delta = math.dist(best[:2], (x, y))
                speed_limit = max_jump if gap == 1 else min(max_jump, 24)
                if math.dist(expected, best[:2]) > 8 + 4 * gap or delta > speed_limit * gap:
                    break
                next_i = i + direction
                if 0 <= next_i < len(result) and result[next_i] is not None:
                    if math.dist(best[:2], result[next_i][:2]) > max_jump:
                        break
                result[i] = (*best[:2], False)
                for t in range(1, gap):
                    fraction = t / gap
                    result[anchor + direction * t] = (x + (best[0] - x) * fraction, y + (best[1] - y) * fraction, True)
                break
    return result


def recover_small_ball(track, patches, dedicated, player, max_jump=BALL_MAX_JUMP):
    """Fill empty frames where the small network agrees with nearby motion"""
    if not len(track) == len(patches) == len(dedicated) == len(player):
        raise ValueError("Ball streams must have the same length")
    result = track.copy()
    for i, hits in enumerate(patches):
        if track[i] is not None:
            continue
        for x, y, _ in sorted(hits, key=lambda hit: -hit[2]):
            point = (x, y)
            if any(
                result[j] and math.dist(result[j][:2], point) > max_jump for j in (i - 1, i + 1) if 0 <= j < len(track)
            ):
                continue
            confirmed = any(math.dist(point, p[:2]) <= 8 for p in dedicated[i] + player[i])
            neighbours = []
            for j in range(max(0, i - 4), min(len(track), i + 5)):
                if i == j:
                    continue
                if track[j] is not None:
                    neighbours.append((j - i, *track[j][:2], not track[j][2]))
                else:
                    neighbours.extend((j - i, u, v, False) for u, v, _ in patches[j])
            for dt, u, v, _ in neighbours:
                dx, dy = (u - x) / dt, (v - y) / dt
                if math.hypot(dx, dy) > max_jump:
                    continue
                votes = {t: anchor for t, a, b, anchor in neighbours if math.hypot(x + t * dx - a, y + t * dy - b) <= 6}
                if sum(votes.values()) >= 2 or (confirmed and len(votes) >= 3 and math.hypot(dx, dy) >= 3):
                    result[i] = (x, y, False)
                    break
            if result[i] is not None:
                break
    return result
