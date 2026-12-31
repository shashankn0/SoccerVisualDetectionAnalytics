"""Line up a camera fit with the white lines painted on the pitch"""

import cv2
import numpy as np

from homography import transform_points

# Chosen on the SoccerNet-GSR validation and training clips
# shortcut: pixel limits assume 1080p video, scale them by frame width if other sizes matter
REACHES = (8, 6)  # Pixels searched on each side of a line, one pass per value
PAINT_LEVEL = 28
MIN_POINTS = 120
MIN_LINES = 3
MIN_AGREEMENT = 0.5
MAX_SHIFT = 12  # A larger move usually means a neighbouring line
PRIOR = 0.2  # Pull towards the original fit where no line is visible
KERNEL = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13))


def _segment(start, end):
    return np.linspace(start, end, int(np.hypot(*np.subtract(end, start)) / 0.5) + 1)


def _arc(x, start, end):
    angles = np.linspace(start, end, int((end - start) * 9.15 / 0.4))
    return np.c_[x + 9.15 * np.cos(angles), 9.15 * np.sin(angles)]


def _markings():
    lines = [_segment((x, -34), (x, 34)) for x in (-52.5, 0, 52.5)]
    lines += [_segment((-52.5, y), (52.5, y)) for y in (-34, 34)]
    lines.append(_arc(0, 0, 2 * np.pi))
    half = np.arccos(5.5 / 9.15)
    for side in (-1, 1):
        for depth, y in ((36, 20.16), (47, 9.16)):
            corners = [(side * 52.5, -y), (side * depth, -y), (side * depth, y), (side * 52.5, y)]
            lines += [_segment(a, b) for a, b in zip(corners, corners[1:])]
        lines.append(_arc(41.5, np.pi - half, np.pi + half) * [side, 1])
    return lines


LINES = _markings()
POINTS = np.concatenate(LINES)
TANGENTS = np.concatenate([np.gradient(line, axis=0) for line in LINES])
TANGENTS /= np.linalg.norm(TANGENTS, axis=1, keepdims=True)
LINE_IDS = np.repeat(np.arange(len(LINES)), [len(line) for line in LINES])
GRID = np.array([[x, y] for x in np.linspace(-52.5, 52.5, 22) for y in np.linspace(-34, 34, 15)])


def paint_map(frame):
    """Brightness of thin pale marks, zero elsewhere"""
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    paint = cv2.GaussianBlur(cv2.morphologyEx(hsv[..., 2], cv2.MORPH_TOPHAT, KERNEL), (3, 3), 0)
    paint[hsv[..., 1] > 150] = 0
    return paint


def _find_paint(to_image, paint, reach):
    """Look across each projected line and return pitch points, paint points, directions and line ids"""
    height, width = paint.shape
    depth = POINTS @ to_image[2, :2] + to_image[2, 2]
    image = transform_points(to_image, POINTS)
    along = transform_points(to_image, POINTS + 0.05 * TANGENTS) - image
    length = np.linalg.norm(along, axis=1)
    margin = reach + 4
    inside = ((image > margin) & (image < [width - margin, height - margin])).all(axis=1)
    # Points behind the camera can still project into the frame
    keep = np.flatnonzero(inside & (depth * np.sign(np.median(depth)) > 1e-9) & (length > 1e-6))
    across = np.c_[-along[keep, 1], along[keep, 0]] / length[keep, None]
    offsets = np.arange(-reach, reach + 1)
    x, y = np.moveaxis((image[keep, None] + offsets[:, None] * across[:, None]).round().astype(int), 2, 0)
    levels = paint[y, x].astype(float)
    peak = levels.max(axis=1)
    found = peak > PAINT_LEVEL
    keep, across, levels = keep[found], across[found], levels[found]
    levels[levels <= 0.6 * peak[found, None]] = 0
    centre = levels @ offsets / levels.sum(axis=1)
    return POINTS[keep], image[keep] + centre[:, None] * across, across, LINE_IDS[keep]


def _project(points, matrix):
    """Projected points and their derivatives by the first eight matrix entries"""
    homogeneous = np.c_[points, np.ones(len(points))]
    projected = homogeneous @ matrix.T
    scale = 1 / projected[:, 2:]
    xy = projected[:, :2] * scale
    jacobian = np.zeros((len(points), 2, 8))
    jacobian[:, 0, 0:3] = jacobian[:, 1, 3:6] = homogeneous * scale
    jacobian[:, :, 6:8] = -xy[:, :, None] * (points * scale)[:, None]
    return xy, jacobian


def _refit(to_image, pitch, image, across, width):
    """Move each line only sideways: paint says nothing about position along a line"""
    # Similar number ranges on both sides keep the solve stable
    scale_image = np.array([[2 / width, 0, -1], [0, 2 / width, -0.5], [0, 0, 1]])
    scale_pitch = np.diag([1 / 30, 1 / 30, 1])
    matrix = scale_image @ to_image @ np.linalg.inv(scale_pitch)
    matrix /= matrix[2, 2]
    pitch, target = pitch / 30, transform_points(scale_image, image)
    grid = GRID / 30
    anchors, _ = _project(grid, matrix)
    visible = (np.abs(anchors) < [1, 0.57]).all(axis=1)
    grid, anchors = grid[visible], anchors[visible]
    for _ in range(4):
        xy, jacobian = _project(pitch, matrix)
        residual = ((target - xy) * across).sum(axis=1)
        rows = np.einsum("ni,nij->nj", across, jacobian)
        # Points more than about 2 px off count for less: shirts and boots are pale too
        weights = 1 / (1 + (residual * width / 4) ** 2)
        normal, gradient = (rows * weights[:, None]).T @ rows, (rows * weights[:, None]).T @ residual
        if len(grid):
            xy, jacobian = _project(grid, matrix)
            jacobian = jacobian.reshape(-1, 8)
            strength = PRIOR * weights.sum() / len(grid)
            normal += strength * jacobian.T @ jacobian
            gradient += strength * jacobian.T @ (anchors - xy).ravel()
        matrix = matrix + np.append(np.linalg.solve(normal, gradient), 0).reshape(3, 3)
    return np.linalg.inv(scale_image) @ matrix @ scale_pitch


def snap_to_lines(matrix, frame):
    """Refine an image-to-pitch homography, or return it unchanged when the paint is not convincing"""
    paint = paint_map(frame)
    height, width = paint.shape
    try:
        original = refined = np.linalg.inv(matrix)
        for reach in REACHES:
            pitch, image, across, ids = _find_paint(refined, paint, reach)
            if len(pitch) < MIN_POINTS or len(np.unique(ids)) < MIN_LINES:
                return matrix
            fit, agree = cv2.findHomography(pitch, image, cv2.RANSAC, 4)
            if fit is None or agree.mean() < MIN_AGREEMENT:
                return matrix
            refined = _refit(refined, pitch, image, across, width)
        result = np.linalg.inv(refined)
    except np.linalg.LinAlgError:
        return matrix
    before, after = transform_points(original, GRID), transform_points(refined, GRID)
    visible = ((before > 0) & (before < [width, height])).all(axis=1)
    moved = np.linalg.norm(after - before, axis=1)[visible]
    if not np.isfinite(result).all() or not len(moved) or not moved.max() <= MAX_SHIFT:
        return matrix
    return result
