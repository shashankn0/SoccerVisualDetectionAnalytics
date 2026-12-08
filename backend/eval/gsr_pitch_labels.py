"""Build local YOLO-pose labels from SoccerNet people. Run: python -m eval.gsr_pitch_labels"""
import json
import os
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image

from eval import evaluate
from eval.pitch_reference import correspondences, reference_fit, visible_landmarks
from homography import estimate_homography, transform_points
import vision

OUT = vision.ROOT / "datasets/gsr-pitch-pose"


def reference_landmarks(annotations, size, seed, template):
    feet, raw, _ = correspondences(annotations)
    h, _, held = reference_fit(feet, raw, seed)
    errors = np.linalg.norm(transform_points(h, feet[held]) - raw[held], axis=1)
    if np.median(errors) >= 0.5:
        raise ValueError("held-out reference error")
    h, _ = estimate_homography(feet, raw, ransac_threshold=0.5)
    if np.linalg.matrix_rank(h) < 3:
        raise ValueError("singular full reference")
    points, visible = visible_landmarks(h, *size, np.median(raw, axis=0), template)
    if visible.sum() < 4 or np.linalg.matrix_rank(template[visible] - template[visible].mean(0)) < 2:
        raise ValueError("insufficient visible landmark geometry")
    return points, visible


def pose_label(annotations, size, seed):
    points, visible = reference_landmarks(annotations, size, seed, vision.PITCH_M)
    target = np.zeros((len(points), 3))
    target[visible, :2] = points[visible] / size
    target[visible, 2] = 2
    # One pitch per frame; each visible point keeps its fixed template ID.
    return "0 0.5 0.5 1 1 " + " ".join(f"{v:.7g}" for v in target.ravel())


def main():
    if OUT.exists():
        print(f"Using existing {OUT}; see conversion.json for the original counts.")
        return
    train = sorted(p.parent.name for p in (evaluate.GSR / "train").glob("*/Labels-GameState.json"))
    if not train or set(train).intersection(evaluate.VALID):
        raise ValueError("Expected distinct nonempty training and validation sequences")
    summary = {}
    # Publish the manifest with the image/label pairs only after both splits finish.
    with TemporaryDirectory(dir=OUT.parent) as tmp:
        stage = Path(tmp) / "dataset"
        for split, sequences in (("train", train), ("valid", evaluate.VALID)):
            counts = Counter()
            images, labels = stage / "images" / split, stage / "labels" / split
            images.mkdir(parents=True)
            labels.mkdir(parents=True)
            for seq in sequences:
                for p, anns in evaluate.load_seq(split, seq):
                    frame = int(p.stem) - 1
                    if frame % 10:
                        continue
                    with Image.open(p) as image:
                        size = image.size
                    counts["sampled"] += 1
                    try:
                        line = pose_label(anns, size, frame)
                    except ValueError as exc:
                        counts[f"skipped: {exc}"] += 1
                        continue
                    name = f"{seq}_{p.stem}"
                    os.link(p, images / f"{name}.jpg")
                    (labels / f"{name}.txt").write_text(line + "\n")
                    counts["accepted"] += 1
            if not counts["accepted"]:
                raise ValueError(f"No accepted {split} images")
            summary[split] = dict(counts)
            print(split, counts, flush=True)
        (stage / "data.yaml").write_text(f"path: {OUT.as_posix()}\ntrain: images/train\nval: images/valid\n"
                                          "names: [pitch]\nkpt_shape: [32, 3]\n")
        (stage / "conversion.json").write_text(json.dumps(summary, indent=2) + "\n")
        stage.rename(OUT)


if __name__ == "__main__":
    main()
