"""Single-change pitch experiments on the three validation clips. Run from backend with -m."""
import json

import cv2
import numpy as np

from eval import evaluate
from homography import transform_points
import vision


def weighted_ransac(image, pitch, confidence):
    """Sample by confidence, rank by weighted inlier support at the baseline 1 m threshold."""
    rng = np.random.default_rng(42)
    weights = np.asarray(confidence, dtype=float)
    weights = weights / weights.sum()
    best_score, best = (0.0, -np.inf), None
    for _ in range(1 if len(image) == 4 else 48):
        idx = rng.choice(len(image), 4, replace=False, p=weights)
        h = cv2.getPerspectiveTransform(image[idx].astype(np.float32), pitch[idx].astype(np.float32))
        if not np.isfinite(h).all() or np.linalg.matrix_rank(h) < 3:
            continue
        residuals = np.linalg.norm(transform_points(h, image) - pitch, axis=1)
        keep = residuals <= 1.0
        score = (weights[keep].sum(), -weights[keep] @ residuals[keep])
        if keep.sum() >= 4 and score > best_score:
            best_score, best = score, keep
    if best is None:
        return None
    h, _ = cv2.findHomography(image[best], pitch[best], 0)
    return h if h is not None and np.isfinite(h).all() and np.linalg.matrix_rank(h) == 3 else None


def estimator(variant):
    previous_xy = previous_conf = None

    def estimate(xy, scores, conf):
        nonlocal previous_xy, previous_conf
        keep = scores > conf
        if variant == "smooth":
            filtered = xy.copy()
            if previous_xy is not None:
                shared = keep & (previous_conf > conf)
                stable = shared & (np.linalg.norm(previous_xy - xy, axis=1) < 50)
                filtered[stable] = (xy[stable] + previous_xy[stable]) / 2
            previous_xy, previous_conf = filtered, scores
            xy = filtered
        if keep.sum() < 4:
            return None
        if variant == "confidence_weighted":
            return weighted_ransac(xy[keep], vision.PITCH_M[keep], scores[keep])
        if variant == "confidence_order":
            idx = np.flatnonzero(keep)
            idx = idx[np.argsort(-scores[idx], kind="stable")]
            if np.linalg.matrix_rank(vision.PITCH_M[idx] - vision.PITCH_M[idx].mean(axis=0)) < 2:
                return None
            h, _ = cv2.findHomography(xy[idx], vision.PITCH_M[idx], cv2.USAC_PROSAC, 1.0)
            if h is None or not np.isfinite(h).all() or np.linalg.matrix_rank(h) < 3:
                return None
        else:
            h = vision.pitch_homography(xy, scores, conf, template=vision.PITCH_M)
        if h is None:
            return None
        if variant == "six_inliers":
            errors = np.linalg.norm(transform_points(h, xy[keep]) - vision.PITCH_M[keep], axis=1)
            if (errors <= 1).sum() < 6:
                return None
        if variant == "corner_gate":
            # Validation clips are 1920x1080. Allow one pitch length/width beyond each touchline.
            corners = transform_points(h, [[0, 0], [1919, 0], [1919, 1079], [0, 1079]])
            if np.any(np.abs(corners) > [157.5, 102]):
                return None
        return h

    return estimate


def main():
    models = vision.load_models()
    # Read labels and predictions once per sequence for all ablations.
    data = {seq: evaluate.keypoints_for("valid", seq, models, square=False) for seq in evaluate.VALID}
    results = {}
    for variant in ("baseline", "confidence_order", "confidence_weighted", "six_inliers", "corner_gate", "smooth"):
        results[variant] = evaluate.eval_pitch(
            evaluate.VALID, "valid", models, make_estimator=lambda: estimator(variant),
            frame_provider=lambda split, seq, models: data[seq])
        print(variant, results[variant], flush=True)
    results["square"] = evaluate.eval_pitch(
        evaluate.VALID, "valid", models,
        make_estimator=lambda: estimator("baseline"),
        frame_provider=lambda split, seq, models: evaluate.keypoints_for(split, seq, models, square=True))
    results["square_arc_geometry"] = evaluate.eval_pitch(evaluate.VALID, "valid", models)
    print("square", results["square"], flush=True)
    (vision.ROOT / "analysis/pitch_variants_valid.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
