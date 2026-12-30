"""Train the small ball network on SoccerNet-GSR training clips"""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from sklearn.metrics import average_precision_score, precision_recall_curve

from small_ball import crops, features, network, proposals


def samples(folders, holdout):
    rng = np.random.default_rng(42)
    patches, labels, frames = [], [], 0
    for folder in folders:
        data = json.loads((folder / "Labels-GameState.json").read_text())
        balls = {}
        for a in data["annotations"]:
            if a["category_id"] == 4:
                b = a["bbox_image"]
                balls.setdefault(a["image_id"], []).append((b["x_center"], b["y_center"]))
        files = {
            im["file_name"]: balls[im["image_id"]]
            for im in data["images"]
            if im["image_id"] in balls and im["is_labeled"]
        }
        for path in sorted((folder / "img1").glob("*.jpg"))[::3]:
            if path.name not in files:
                continue
            frame = cv2.imread(str(path))
            gt = np.asarray(files[path.name])
            pts = proposals(frame)
            dist = np.linalg.norm(pts[:, None] - gt, axis=2).min(axis=1)
            if holdout:
                positive, negative = pts[dist <= 8], pts[dist > 8]
            else:
                # Skip near misses when picking negatives
                positive = np.vstack((pts[dist <= 6][:2], gt.astype(int) + rng.integers(-3, 4, gt.shape)))
                negative = rng.permutation(pts[dist > 20])[:48]
            if not len(positive) + len(negative):
                continue
            patches.append(crops(frame, np.vstack((positive, negative))))
            labels.extend([1] * len(positive) + [0] * len(negative))
            frames += 1
    print("frames, positive patches, total patches", frames, sum(labels), len(labels), flush=True)
    return np.concatenate(patches), np.array(labels, dtype=np.float32)


def split(root):
    folders = sorted((root / "train").glob("SNGS-*"))
    return folders, folders[::5]


def prepare(root, output):
    folders, held = split(root)
    for name, group in [("fit", [f for f in folders if f not in held]), ("holdout", held)]:
        x, y = samples(group, name == "holdout")
        np.savez(output / (name + ".npz"), x=x, y=y)


def fit(output, color, device):
    torch.manual_seed(42)
    train, held = [np.load(output / (name + ".npz")) for name in ("fit", "holdout")]
    x = torch.from_numpy(train["x"])
    y = torch.from_numpy(train["y"])
    check, truth = torch.from_numpy(held["x"]), held["y"]
    model = network(color).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=0.002)
    loss = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor(8.0, device=device))
    best, epoch_best = -1, 0
    for epoch in range(1, 11):
        model.train()
        for ids in torch.randperm(len(y)).split(256):
            batch = features(x[ids].to(device), color)
            if torch.rand(()) < 0.5:
                batch = batch.flip(-1)
            pred = model(batch).flatten()
            opt.zero_grad()
            loss(pred, y[ids].to(device)).backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            scores = torch.cat(
                [model(features(b.to(device), color)).flatten().sigmoid().cpu() for b in check.split(512)]
            ).numpy()
        ap = average_precision_score(truth, scores)
        print("color", color, "epoch", epoch, "holdout AP", round(ap, 4), flush=True)
        if ap > best + 0.001:
            best, epoch_best = ap, epoch
            precision, recall, thresholds = precision_recall_curve(truth, scores)
            # Favor precision before checking motion
            f = 1.25 * precision * recall / (0.25 * precision + recall + 1e-9)
            i = int(f[:-1].argmax())
            checkpoint = dict(
                state={k: t.detach().cpu().clone() for k, t in model.state_dict().items()},
                color=color,
                threshold=float(thresholds[i]),
                epoch=epoch,
                ap=float(ap),
                precision=float(precision[i]),
                recall=float(recall[i]),
            )
        elif epoch - epoch_best >= 2:
            break
    return checkpoint


def train(output):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    models = [fit(output, color, device) for color in (False, True)]
    for model in models:
        print({k: v for k, v in model.items() if k != "state"})
    torch.save(max(models, key=lambda m: m["ap"]), output / "small_ball.pt")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("datasets/sn-gsr"))
    parser.add_argument("--output", type=Path, default=Path("runs/small-ball"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    prepare(args.root, args.output)
    train(args.output)
