"""Fit image-landmark offsets on training matches and score them on validation."""
import json
from collections import Counter

import cv2
import numpy as np
from PIL import Image
from sklearn.ensemble import ExtraTreesRegressor

import vision
from eval import evaluate
from eval.gsr_pitch_labels import reference_landmarks


def features(xy, scores, size):
    normalized = xy / size
    observed = np.where((scores > vision.KP_CONF)[..., None], normalized, 0)
    return np.concatenate((observed, scores[..., None]), axis=-1).reshape(len(xy), -1)


def game_id(path):
    return json.loads(path.read_bytes())["info"]["game_id"]


def training_rows(models, path):
    frames = [(p, a) for p, a in evaluate.load_seq("train", path.parent.name) if (int(p.stem) - 1) % 10 == 0]
    targets, predictions, sizes = [], [], []
    for p, anns in frames:
        with Image.open(p) as image:
            size = image.size
        try:
            points, visible = reference_landmarks(anns, size, int(p.stem) - 1, vision.PRETRAINED_PITCH_M)
        except ValueError:
            continue
        xy, scores = vision.detect_keypoints(models, cv2.imread(str(p)))
        points[~(visible & (scores > vision.KP_CONF))] = np.nan
        targets.append((points - xy) / size)
        predictions.append((xy, scores))
        sizes.append(size)
    return predictions, targets, sizes


def main():
    models = vision.load_models()
    valid_games = {game_id(evaluate.GSR / "valid" / seq / "Labels-GameState.json") for seq in evaluate.VALID}
    train_games, skipped, train_xy, train_conf, sizes, targets = Counter(), [], [], [], [], []
    for path in sorted((evaluate.GSR / "train").glob("*/Labels-GameState.json")):
        game = game_id(path)
        if game in valid_games:
            skipped.append(path.parent.name)
            continue
        key = f"pitch_residual_arc_v1_{path.parent.name}_{path.stat().st_mtime_ns}"
        pred, offsets, dims = evaluate.cached(key, lambda: training_rows(models, path),
                                              vision.ROOT / "models/football-pitch-detection.pt")
        train_games[game] += 1
        train_xy.extend(xy for xy, _ in pred)
        train_conf.extend(conf for _, conf in pred)
        sizes.extend(dims)
        targets.extend(offsets)
        print(path.parent.name, len(pred), flush=True)
    if not targets:
        raise ValueError("No eligible training matches with reference labels")
    x = features(np.asarray(train_xy), np.asarray(train_conf), np.asarray(sizes)[:, None, :])
    targets = np.asarray(targets)
    trees, medians, counts = {}, {}, {}
    for idx, offsets in enumerate(targets.transpose(1, 0, 2)):
        use = np.isfinite(offsets).all(axis=1)
        counts[idx] = int(use.sum())
        if counts[idx] >= 40:
            medians[idx] = np.median(offsets[use], axis=0)
            trees[idx] = ExtraTreesRegressor(n_estimators=32, min_samples_leaf=8, random_state=42,
                                             n_jobs=3).fit(x[use], offsets[use])

    result = {"split": "valid", "train_clips_by_game": dict(train_games), "validation_games": sorted(valid_games),
              "excluded_same_game_clips": skipped, "train_frames": len(x), "train_counts_by_landmark": counts}
    runs = {name: {} for name in ("baseline", "median_offsets", "tree_offsets")}
    for seq in evaluate.VALID:
        frames, pred = evaluate.keypoints_for("valid", seq, models)
        dims = []
        for p, _ in frames:
            with Image.open(p) as image:
                dims.append(image.size)
        dims = np.asarray(dims)[:, None, :]
        xy, conf = map(np.asarray, zip(*pred))
        x = features(xy, conf, dims)
        for name, clips in runs.items():
            adjusted = xy.copy()
            for idx, tree in trees.items():
                if name == "median_offsets":
                    adjusted[:, idx] += medians[idx] * dims[:, 0]
                elif name == "tree_offsets":
                    adjusted[:, idx] += tree.predict(x) * dims[:, 0]
            matrices = [vision.pitch_homography(points, scores) for points, scores in zip(adjusted, conf, strict=True)]
            clips[seq] = frames, matrices
    for name, clips in runs.items():
        result[name] = {"pooled": evaluate.score_pitch(clips.values(), vision.HOLD_FRAMES),
                        "clips": {s: evaluate.score_pitch([data], vision.HOLD_FRAMES) for s, data in clips.items()}}
        print(name, result[name]["pooled"], flush=True)
    (vision.ROOT / "analysis/pitch_residuals_valid.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
