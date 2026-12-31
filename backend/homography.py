"""Validated image-to-pitch homography utilities"""

from __future__ import annotations

import cv2
import numpy as np


def estimate_homography(image_points, pitch_points, ransac_threshold=2.0):
    """Fit an image-to-pitch homography and return error metrics"""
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
    """Project image points into pitch coordinates in metres"""
    points = np.asarray(points, dtype=np.float64)
    single = points.ndim == 1
    points = np.atleast_2d(points)
    if points.shape[1] != 2:
        raise ValueError("points must be an Nx2 array")
    projected = cv2.perspectiveTransform(points.reshape(-1, 1, 2), matrix).reshape(-1, 2)
    return projected[0] if single else projected


def small_gray(frame):
    return cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)


def camera_motion(before, after):
    """Homography from one small_gray frame to the next, in full-size pixels, or None"""
    points = cv2.goodFeaturesToTrack(before, 500, 0.01, 10)
    if points is None:
        return None
    moved, status, _ = cv2.calcOpticalFlowPyrLK(before, after, points, None)
    good = status.ravel() == 1
    if good.sum() < 20:
        return None
    # Pixel centres shift by half a pixel when the size doubles
    matrix, agree = cv2.findHomography(points[good] * 2 + 0.5, moved[good] * 2 + 0.5, cv2.RANSAC, 2)
    # Unrelated frames, such as a missed cut, still give a matrix but few points agree with it
    if matrix is None or agree.mean() < 0.4 or np.linalg.matrix_rank(matrix) < 3:
        return None
    return matrix
