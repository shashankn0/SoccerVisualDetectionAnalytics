"""Validated image-to-pitch homography utilities."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np


PITCH_LENGTH = 105.0
PITCH_WIDTH = 68.0


def estimate_homography(image_points, pitch_points, ransac_threshold=2.0):
    """Fit an image-to-pitch homography and return it with error metrics."""
    source = np.asarray(image_points, dtype=np.float64)
    target = np.asarray(pitch_points, dtype=np.float64)
    if source.shape != target.shape or source.ndim != 2 or source.shape[1] != 2:
        raise ValueError("image_points and pitch_points must be matching Nx2 arrays")
    if len(source) < 4:
        raise ValueError("at least four point correspondences are required")
    if np.linalg.matrix_rank(source - source.mean(axis=0)) < 2:
        raise ValueError("image points must not be collinear")
    if np.linalg.matrix_rank(target - target.mean(axis=0)) < 2:
        raise ValueError("pitch points must not be collinear")

    method = cv2.RANSAC if len(source) > 4 else 0
    matrix, mask = cv2.findHomography(source, target, method, ransac_threshold)
    if matrix is None or not np.isfinite(matrix).all() or np.linalg.matrix_rank(matrix) < 3:
        raise ValueError("OpenCV could not estimate a valid homography")

    projected = transform_points(matrix, source)
    errors = np.linalg.norm(projected - target, axis=1)
    inliers = np.ones(len(source), dtype=bool) if mask is None else mask.ravel().astype(bool)
    metrics = {
        "points": len(source),
        "inliers": int(inliers.sum()),
        "rmse_m": float(np.sqrt(np.mean(errors**2))),
        "inlier_rmse_m": float(np.sqrt(np.mean(errors[inliers] ** 2))),
        "max_error_m": float(errors.max()),
        "errors_m": errors.tolist(),
    }
    return matrix, metrics


def transform_points(matrix, points):
    """Project one or more image points into pitch coordinates in meters."""
    points = np.asarray(points, dtype=np.float64)
    single = points.ndim == 1
    points = np.atleast_2d(points)
    if points.shape[1] != 2:
        raise ValueError("points must be an Nx2 array")
    projected = cv2.perspectiveTransform(points.reshape(-1, 1, 2), matrix).reshape(-1, 2)
    return projected[0] if single else projected


def bbox_anchor(bbox, class_name):
    """Return the image point touching the pitch for a detected object."""
    x1, y1, x2, y2 = map(float, bbox)
    if class_name.rstrip("s") == "ball":
        return ((x1 + x2) / 2, (y1 + y2) / 2)
    return ((x1 + x2) / 2, y2)


def load_calibration(path):
    """Load a calibration JSON file and fit its homography."""
    path = Path(path)
    data = json.loads(path.read_text(encoding="utf-8"))
    correspondences = data.get("correspondences", [])
    if len(correspondences) < 4:
        raise ValueError(f"{path} must contain at least four correspondences")
    image_points = [item["image"] for item in correspondences]
    pitch_points = [item["pitch"] for item in correspondences]
    matrix, metrics = estimate_homography(
        image_points,
        pitch_points,
        float(data.get("ransac_threshold_m", 2.0)),
    )
    return matrix, metrics, data
