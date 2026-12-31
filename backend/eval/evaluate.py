"""Evaluate SoccerNet-GSR detections, roles, teams, and pitch mapping
Choose settings on valid, report on test
"""

from __future__ import annotations

import argparse
import json
import pickle
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import vision  # noqa: E402
from homography import camera_motion, small_gray, transform_points  # noqa: E402

GSR = ROOT / "datasets" / "sn-gsr"
CACHE = GSR / "cache"
VALID = ["SNGS-021", "SNGS-031", "SNGS-041"]
TEST = ["SNGS-116", "SNGS-121", "SNGS-126", "SNGS-131", "SNGS-136", "SNGS-141"]
PEOPLE = {1, 2, 3}  # Player, goalkeeper, referee
ROLE = {1: "player", 2: "goalkeeper", 3: "referee"}


def load_seq(split, seq):
    with (GSR / split / seq / "Labels-GameState.json").open() as labels:
        d = json.load(labels)
    anns = defaultdict(list)
    for a in d["annotations"]:
        if a["supercategory"] == "object":
            anns[a["image_id"]].append(a)
    imgs = []
    for im in d["images"]:
        if not im["is_labeled"]:
            continue
        fn = im["file_name"]
        if Path(fn).name != fn or "/" in fn or "\\" in fn or fn in ("", ".", ".."):
            raise ValueError(f"Invalid image file_name in {seq}: {fn!r}")
        imgs.append((fn, im["image_id"]))
    imgs.sort()
    return [(GSR / split / seq / "img1" / fn, anns[iid]) for fn, iid in imgs]


def xyxy(a):
    b = a["bbox_image"]
    return np.array([b["x"], b["y"], b["x"] + b["w"], b["y"] + b["h"]], float)


def cached(name, fn, weights):
    """Cache by weights mtime: retrained models never reuse old predictions"""
    CACHE.mkdir(parents=True, exist_ok=True)
    path = CACHE / f"{name}_{Path(weights).stem}_{int(Path(weights).stat().st_mtime)}.pkl"
    if path.exists():
        return pickle.loads(path.read_bytes())
    value = fn()
    path.write_bytes(pickle.dumps(value))
    return value


def iou(a, b):
    x1, y1 = np.maximum(a[:2], b[:, :2]).T
    x2, y2 = np.minimum(a[2:], b[:, 2:]).T
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1]) - inter)


def match(preds, gts, ball=False):
    """Match predictions by score and return hit flags with the ground-truth count"""
    order = sorted(range(len(preds)), key=lambda k: -preds[k][1])
    used, hits = np.zeros(len(gts), bool), []
    G = np.array(gts) if len(gts) else np.zeros((0, 4))
    for k in order:
        p = preds[k][0]
        if not len(G):
            hits.append((preds[k][1], False, -1))
            continue
        if ball:  # Ball boxes are about 12 px; match by centre distance
            score = -np.hypot((G[:, 0] + G[:, 2] - p[0] - p[2]) / 2, (G[:, 1] + G[:, 3] - p[1] - p[3]) / 2)
            ok = score >= -15
        else:
            score = iou(p, G)
            ok = score >= 0.5
        score = np.where(used | ~ok, -np.inf, score)
        j = int(np.argmax(score))
        hit = np.isfinite(score[j])
        if hit:
            used[j] = True
        hits.append((preds[k][1], bool(hit), j if hit else -1))
    return hits


def ap_pr(hits, n_gt, conf=0.3):
    hits = sorted(hits, key=lambda h: -h[0])
    tp = np.cumsum([h[1] for h in hits])
    fp = np.cumsum([not h[1] for h in hits])
    rec = tp / max(n_gt, 1)
    prec = tp / np.maximum(tp + fp, 1)
    mprec = np.maximum.accumulate(prec[::-1])[::-1] if len(prec) else prec
    ap = float(np.sum(np.diff(np.concatenate([[0], rec])) * mprec)) if len(rec) else 0.0
    at = [h for h in hits if h[0] >= conf]
    tp_c = sum(h[1] for h in at)
    return {
        "AP50": round(ap, 3),
        "precision": round(tp_c / max(len(at), 1), 3),
        "recall": round(tp_c / max(n_gt, 1), 3),
    }


DETECTORS = {
    # Each entry maps weights, image size, classes, and optional roles
    "stock_yolov8s_640": ("yolov8s.pt", 640, {0: "people", 32: "ball"}, None),
    "sports_player_v9": (
        "models/football-player-detection.pt",
        1280,
        {1: "people", 2: "people", 3: "people", 0: "ball"},
        {1: "goalkeeper", 2: "player", 3: "referee"},
    ),
    "sports_ball_v2": ("models/football-ball-detection.pt", 1280, {0: "ball"}, None),
}


def detection_predictions(frames, model, name, weights, imgsz, split, seq, stride):
    def run():
        out = []
        for path, _ in frames:
            r = model.predict(str(path), imgsz=imgsz, conf=0.05, verbose=False)[0]
            out.append((r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy(), r.boxes.cls.cpu().numpy().astype(int)))
        return out

    return cached(f"det_{name}_{split}_{seq}_s{stride}", run, ROOT / weights)


def eval_detection(seqs, split, stride):
    from ultralytics import YOLO

    results = {}
    for name, (weights, imgsz, cmap, roles) in DETECTORS.items():
        model = YOLO(str(ROOT / weights))
        hits, n_gt, role_ok, role_n = {"people": [], "ball": []}, {"people": 0, "ball": 0}, 0, 0
        for seq in seqs:
            frames = load_seq(split, seq)[::stride]

            preds = detection_predictions(frames, model, name, weights, imgsz, split, seq, stride)
            for (path, anns), (boxes, conf, cls) in zip(frames, preds):
                for kind in ("people", "ball"):
                    if kind not in cmap.values():
                        continue
                    gt = [
                        a
                        for a in anns
                        if (a["category_id"] in PEOPLE) == (kind == "people") and a["category_id"] in PEOPLE | {4}
                    ]
                    sel = [k for k in range(len(boxes)) if cmap.get(int(cls[k])) == kind]
                    h = match([(boxes[k], conf[k]) for k in sel], [xyxy(a) for a in gt], ball=kind == "ball")
                    n_gt[kind] += len(gt)
                    hits[kind] += h
                    if roles and kind == "people":
                        order = sorted(sel, key=lambda k: -conf[k])
                        for k, (_, hit, j) in zip(order, h):
                            if hit and conf[k] >= 0.3:
                                role_n += 1
                                role_ok += roles.get(int(cls[k])) == ROLE[gt[j]["category_id"]]
        results[name] = {k: ap_pr(hits[k], n_gt[k]) | {"gt": n_gt[k]} for k in hits if n_gt[k] and k in cmap.values()}
        if "ball" in results[name]:
            ball_scores = results[name]["ball"]
            ball_scores["AP_15px"] = ball_scores.pop("AP50")
        if roles:
            results[name]["role_accuracy"] = round(role_ok / max(role_n, 1), 3)
        print(name, results[name], flush=True)
    return results


def keypoints_for(split, seq, models):
    frames = load_seq(split, seq)
    return frames, cached(
        f"kp_square_{split}_{seq}",
        lambda: [vision.detect_keypoints(models, cv2.imread(str(p))) for p, _ in frames],
        vision.ROOT / "models/football-pitch-detection.pt",
    )


def read(path):
    image = cv2.imread(str(path))
    if image is None:
        raise ValueError(f"Unreadable frame: {path}")
    return image


def camera_motions(frames):
    motions, previous = [None], None
    for path, _ in frames:
        gray = small_gray(read(path))
        if previous is not None:
            motions.append(camera_motion(previous, gray))
        previous = gray
    return motions


def motions_for(split, seq, frames):
    # Raise the version when camera_motion or small_gray changes
    return cached(
        f"motion_v2_{split}_{seq}", lambda: camera_motions(frames), ROOT / "models/football-pitch-detection.pt"
    )


def eval_pitch(seqs, split, models, conf=vision.KP_CONF, hold=vision.HOLD_FRAMES):
    def sequences():
        for seq in seqs:
            frames, kps = keypoints_for(split, seq, models)
            matrices = [vision.pitch_homography(kxy, kconf, conf) for kxy, kconf in kps]
            yield frames, matrices, motions_for(split, seq, frames)

    return score_pitch(sequences(), hold)


def score_pitch(sequences, hold):
    errs, mapped, n_frames, by_state = [], 0, 0, defaultdict(list)
    for frames, matrices, motions in sequences:
        tracker = vision.PitchTracker(hold)
        for (_, anns), matrix, motion in zip(frames, matrices, motions, strict=True):
            H, state = tracker.update(matrix, motion)
            n_frames += 1
            if H is None:
                continue
            mapped += 1
            people = [a for a in anns if a["category_id"] in PEOPLE and a.get("bbox_pitch")]
            if not people:
                continue
            feet = np.array(
                [[a["bbox_image"]["x_center"], a["bbox_image"]["y"] + a["bbox_image"]["h"]] for a in people]
            )
            gt = np.array([[a["bbox_pitch"]["x_bottom_middle"], a["bbox_pitch"]["y_bottom_middle"]] for a in people])
            pred = transform_points(H, feet)
            e = np.linalg.norm(pred - gt, axis=1)
            errs += e.tolist()
            by_state[state] += e.tolist()
    e = np.array(errs)

    def summary(a):
        return (
            {
                "median_m": round(float(np.median(a)), 2),
                "p90_m": round(float(np.percentile(a, 90)), 2),
                "within_1m": round(float((a < 1).mean()), 3),
                "within_2m": round(float((a < 2).mean()), 3),
                "n": len(a),
            }
            if len(a)
            else {}
        )

    return {
        "frames_mapped": round(mapped / n_frames, 3),
        "frames": n_frames,
        **summary(e),
        "by_state": {k: summary(np.array(v)) for k, v in by_state.items()},
    }


def team_counts(pred, gt, tracks):
    """Resolve arbitrary cluster order at both detection and track levels"""
    winners, labels = [], []
    for track in np.unique(tracks):
        mask = tracks == track
        if not np.all(gt[mask] == gt[mask][0]):
            raise ValueError(f"Inconsistent team labels on track {track}")
        votes = pred[mask & (pred >= 0)]
        winners.append(int(np.bincount(votes).argmax()) if len(votes) else -1)
        labels.append(int(gt[mask][0]))

    def accuracy(values, expected):
        return max(int(np.count_nonzero(values == expected)), int(np.count_nonzero(values == 1 - expected)))

    return accuracy(pred, gt), len(gt), accuracy(np.array(winners), np.array(labels)), len(labels)


def eval_teams(seqs, split, stride=5):
    from sports.common.team import TeamClassifier

    siglip = TeamClassifier(device="cuda")
    siglip.reducer.set_params(random_state=42)
    siglip.cluster_model.set_params(random_state=42)
    pooled = {name: np.zeros(5, dtype=int) for name in ("hsv", "siglip")}
    clips = {}

    def metrics(counts):
        correct, n, tracks_correct, tracks, unassigned = map(int, counts)
        return {
            "per_detection": correct / n,
            "per_track_majority": tracks_correct / tracks,
            "correct": correct,
            "n": n,
            "tracks_correct": tracks_correct,
            "tracks": tracks,
            "unassigned": unassigned,
        }

    for seq in seqs:
        fit_crops, score_crops, gt, tracks = [], [], [], []
        score_frames = 0
        for i, (path, anns) in enumerate(load_seq(split, seq)):
            fitting = i < vision.HSV_FIT_FRAMES
            if not fitting and (i - vision.HSV_FIT_FRAMES) % stride:
                continue
            score_frames += not fitting
            frame = cv2.imread(str(path))
            if frame is None:
                raise ValueError(f"Cannot read {path}")
            for a in anns:
                if a["category_id"] != 1:
                    continue
                team = a["attributes"].get("team")
                if team not in ("left", "right"):
                    continue
                crop = vision.sv.crop_image(frame, xyxy(a)).copy()
                if crop.size == 0:
                    raise ValueError(f"Empty labelled player box in {path}")
                if fitting:
                    fit_crops.append(crop)
                else:
                    score_crops.append(crop)
                    gt.append(team == "right")
                    tracks.append(a["track_id"])
        gt, tracks = np.asarray(gt), np.asarray(tracks)
        predict_hsv = vision.fit_hsv_teams(fit_crops)
        siglip.fit(fit_crops)
        clips[seq] = {"fit_crops": len(fit_crops), "score_frames": score_frames}
        for name, predict in (("hsv", predict_hsv), ("siglip", siglip.predict)):
            pred = np.asarray(predict(score_crops))
            counts = (*team_counts(pred, gt, tracks), np.count_nonzero(pred == -1))
            pooled[name] += counts
            clips[seq][name] = metrics(counts)
        print(seq, clips[seq], flush=True)
    return {
        "fit_frames_per_clip": vision.HSV_FIT_FRAMES,
        "score_stride": stride,
        "clips": clips,
        "pooled": {name: metrics(counts) for name, counts in pooled.items()},
    }


def ball_sources(split, seq, models):
    frames = load_seq(split, seq)
    dedicated = cached(
        f"ball_{split}_{seq}",
        lambda: [vision.ball_candidates(models, cv2.imread(str(p)), conf=0.1) for p, _ in frames],
        vision.ROOT / "models/football-ball-detection.pt",
    )
    weights, imgsz, _, _ = DETECTORS["sports_player_v9"]
    detections = detection_predictions(frames, models["players"], "sports_player_v9", weights, imgsz, split, seq, 1)
    return frames, dedicated, [vision.ball_centres(*det) for det in detections]


def ball_for(split, seq, models):
    frames, dedicated, player = ball_sources(split, seq, models)
    return frames, vision.fuse_ball_sources(dedicated, player)


def eval_ball(seqs, split, models, conf=vision.BALL_CONF, max_jump=vision.BALL_MAX_JUMP, max_gap=vision.BALL_MAX_GAP):
    return score_ball((ball_for(split, seq, models) for seq in seqs), conf, max_jump, max_gap)


def score_ball(sequences, conf, max_jump, max_gap):
    stats = defaultdict(int)
    for frames, cands in sequences:
        cands = [[c for c in fc if c[2] >= conf] for fc in cands]
        raw = [(max(c, key=lambda t: t[2])[:2] + (False,)) if c else None for c in cands]
        tracked = vision.track_ball(cands, max_jump, max_gap)
        for (_, anns), r, t in zip(frames, raw, tracked, strict=True):
            g = [a for a in anns if a["category_id"] == 4]
            stats["gt"] += bool(g)
            for name, p in (("raw", r), ("tracked", t)):
                if p is None:
                    continue
                ok = any(
                    np.hypot(p[0] - a["bbox_image"]["x_center"], p[1] - a["bbox_image"]["y_center"]) <= 15 for a in g
                )
                stats[f"{name}_reported"] += 1
                stats[f"{name}_correct"] += ok
                if name == "tracked":
                    source = "estimated" if p[2] else "detected"
                    stats[f"{source}_reported"] += 1
                    stats[f"{source}_correct"] += ok
    res = {
        name: {
            "recall": round(stats[f"{name}_correct"] / max(stats["gt"], 1), 3),
            "precision": round(stats[f"{name}_correct"] / max(stats[f"{name}_reported"], 1), 3),
        }
        for name in ("raw", "tracked")
    }
    for source in ("detected", "estimated"):
        count = stats[f"{source}_reported"]
        correct = stats[f"{source}_correct"]
        res[f"{source}_positions"] = {
            "count": count,
            "correct": correct,
            "precision": round(correct / count, 3) if count else None,
        }
    res["frames_with_ball_label"] = stats["gt"]
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--parts",
        nargs="*",
        default=["detection", "pitch", "teams", "ball"],
        choices=["detection", "pitch", "teams", "ball"],
    )
    ap.add_argument("--split", default="test", choices=["valid", "test"])
    args = ap.parse_args()
    seqs = TEST if args.split == "test" else VALID
    out_path = ROOT / "analysis" / f"phase2_metrics_{args.split}.json"
    out = json.loads(out_path.read_text()) if out_path.exists() else {}
    if {"detection", "pitch", "ball"}.intersection(args.parts):
        models = vision.load_models()
    if "detection" in args.parts:
        out["detection"] = {**out.get("detection", {}), **eval_detection(seqs, args.split, 5)}
    if "pitch" in args.parts:
        pitch = {
            "no_hold": eval_pitch(seqs, args.split, models, hold=0),
            "hold_0.5s": eval_pitch(seqs, args.split, models),
        }
        out["pitch_yolo"] = pitch
        if vision.pnl_calibration.available():
            from eval.pnl_pitch import benchmark

            result = benchmark(args.split, seqs, vision.pnl_calibration.STRIDE)
            pitch = {k: result[k] for k in ("no_hold", "hold_0.5s")}
            out["pitch_steps"] = {"all": result["steps"], **{s: c["steps"] for s, c in result["clips"].items()}}
            out["pitch_method"] = {
                "name": "PnLCalib",
                "stride": result["stride"],
                "revision": result["revision"],
                "weight_sha256": result["weight_sha256"],
            }
        else:
            out["pitch_method"] = {"name": "YOLO", "stride": 1}
        out["pitch"] = pitch
        print("pitch", pitch, flush=True)
    if "teams" in args.parts:
        out["teams"] = eval_teams(seqs, args.split)
        print("teams", out["teams"]["pooled"], flush=True)
    if "ball" in args.parts:
        out["ball"] = eval_ball(seqs, args.split, models)
        print("ball", out["ball"], flush=True)
    out_path.write_text(json.dumps(out, indent=1))
    print("wrote", out_path)


if __name__ == "__main__":
    main()
