"""Check pitch labels and pretrained landmarks on validation. Run: python -m eval.pitch_reference"""
from collections import Counter, defaultdict
import json

import numpy as np
from PIL import Image

from eval import evaluate
from homography import estimate_homography, transform_points
import vision


def correspondences(annotations):
    feet, raw, scored = [], [], []
    for a in sorted(annotations, key=lambda a: a.get("track_id", -1)):
        if a["category_id"] not in evaluate.PEOPLE or not a.get("bbox_pitch_raw") or not a.get("bbox_pitch"):
            continue
        b = a["bbox_image"]
        points = [[b["x_center"], b["y"] + b["h"]]]
        for field in ("bbox_pitch_raw", "bbox_pitch"):
            points.append([a[field]["x_bottom_middle"], a[field]["y_bottom_middle"]])
        if np.isfinite(np.asarray(points, dtype=float)).all():
            feet.append(points[0])
            raw.append(points[1])
            scored.append(points[2])
    return tuple(np.asarray(x, dtype=float).reshape(-1, 2) for x in (feet, raw, scored))


def reference_fit(feet, raw, seed):
    """Reserve at least two people per frame. Only the fit subset enters RANSAC."""
    if len(feet) < 8:
        raise ValueError("fewer than eight paired people")
    order = np.random.default_rng(seed).permutation(len(feet))
    held, fit = np.split(order, [max(2, len(feet) // 4)])
    h, metrics = estimate_homography(feet[fit], raw[fit], ransac_threshold=0.5)
    if metrics["inliers"] < 5 or np.linalg.matrix_rank(h) < 3:
        raise ValueError("insufficient reference support")
    return h, fit, held


def visible_landmarks(h, width, height, pitch_anchor, template=vision.PITCH_M):
    """Use the camera-facing half-plane (same depth sign as an observed player)."""
    inv = np.linalg.inv(h)
    homogeneous = np.column_stack((template, np.ones(len(template)))) @ inv.T
    depth = homogeneous[:, 2]
    front = depth * (inv[2] @ np.r_[pitch_anchor, 1.0]) > 0
    pixels = np.full((len(depth), 2), np.nan)
    pixels[front] = homogeneous[front, :2] / depth[front, None]
    x, y = pixels.T
    return pixels, front & (x >= 0) & (x < width) & (y >= 0) & (y < height)


def summarize(values):
    return {key: {"count": len(v), "median": round(float(np.median(v)), 4),
                  "p90": round(float(np.percentile(v, 90)), 4)} for key, v in values.items() if len(v)}


def main():
    pooled, clips = defaultdict(list), {}
    models = vision.load_models()
    for seq in evaluate.VALID:
        frames, predictions = evaluate.keypoints_for("valid", seq, models, square=False)
        values, skipped = defaultdict(list), Counter()
        fitted = accepted = 0
        for i, ((path, anns), (xy, conf)) in enumerate(zip(frames, predictions, strict=True)):
            feet, raw, scored = correspondences(anns)
            values["raw_to_scored_m"].extend(np.linalg.norm(raw - scored, axis=1))
            try:
                h, fit, held = reference_fit(feet, raw, i)
            except ValueError as exc:
                skipped[str(exc)] += 1
                continue
            fitted += 1
            projected = transform_points(h, feet)
            errors = np.linalg.norm(projected - raw, axis=1)
            values["fit_raw_m"].extend(errors[fit])
            values["held_raw_m"].extend(errors[held])
            values["held_scored_m"].extend(np.linalg.norm(projected[held] - scored[held], axis=1))
            if np.median(errors[held]) >= 0.5:
                continue
            accepted += 1
            with Image.open(path) as im:
                target, visible = visible_landmarks(h, *im.size, raw[fit[0]])
            use = visible & (conf > vision.KP_CONF)
            values["visible_keypoint_error_px"].extend(np.linalg.norm(target[use] - xy[use], axis=1))
        clips[seq] = {"frames": len(frames), "fitted": fitted, "held_median_under_0.5m": accepted,
                      "skipped": dict(skipped), **summarize(values)}
        for key, v in values.items():
            pooled[key].extend(v)
    result = {"split": "valid", "keypoint_input": "original_aspect_baseline", "clips": clips, "pooled": summarize(pooled)}
    (vision.ROOT / "analysis/pitch_reference_valid.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
