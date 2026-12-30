"""Score the two installed player trackers with python -m eval.tracking"""

import argparse
import json
from importlib.metadata import version

import cv2
import numpy as np
from PIL import Image

import vision
from eval import evaluate


def sequence_data(frames, predictions, method):
    cut_safe = method == "botsort_cut_safe"
    tracker = vision.ShotTracker() if cut_safe else vision.make_tracker(method)
    gt_map, pred_map = {}, {}
    data = {"gt_ids": [], "tracker_ids": [], "similarity_scores": [], "num_timesteps": len(frames)}
    cuts = []
    with Image.open(frames[0][0]) as image:
        shape = image.height, image.width
    for (path, anns), (boxes, scores, classes) in zip(frames, predictions, strict=True):
        keep = (scores >= 0.3) & (classes != vision.BALL)
        people = vision.sv.Detections(xyxy=boxes[keep], confidence=scores[keep], class_id=classes[keep])
        people = people.with_nms(threshold=0.5, class_agnostic=True)
        frame = cv2.imread(str(path)) if method != "bytetrack" else None
        if method != "bytetrack" and frame is None:
            raise ValueError(f"Unreadable frame: {path}")
        if cut_safe:
            tracks, cut = tracker.update(people, frame)
            if cut:
                cuts.append(len(data["gt_ids"]))
        else:
            tracks = vision.track_people(tracker, people, shape, frame)
        labels = [a for a in anns if a["category_id"] in evaluate.PEOPLE]
        gt_ids = [gt_map.setdefault(a["track_id"], len(gt_map)) for a in labels]
        pred_ids = [pred_map.setdefault(int(i), len(pred_map)) for i in tracks.tracker_id]
        if len(set(gt_ids)) != len(gt_ids) or len(set(pred_ids)) != len(pred_ids):
            raise ValueError(f"Repeated identity in {path}")
        data["gt_ids"].append(np.asarray(gt_ids, dtype=int))
        data["tracker_ids"].append(np.asarray(pred_ids, dtype=int))
        matrix = np.empty((len(labels), len(tracks)))
        for i, a in enumerate(labels):
            matrix[i] = evaluate.iou(evaluate.xyxy(a), tracks.xyxy)
        data["similarity_scores"].append(matrix)
    data.update(
        num_gt_ids=len(gt_map),
        num_tracker_ids=len(pred_map),
        num_gt_dets=sum(map(len, data["gt_ids"])),
        num_tracker_dets=sum(map(len, data["tracker_ids"])),
    )
    return data, cuts


def main():
    from trackeval.metrics import CLEAR, HOTA, Identity

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", default="valid", choices=["valid", "test"])
    split = parser.parse_args().split
    seqs = evaluate.TEST if split == "test" else evaluate.VALID

    metrics = (("HOTA", HOTA()), ("IDF1", Identity({"PRINT_CONFIG": False})), ("IDSW", CLEAR({"PRINT_CONFIG": False})))
    weights, imgsz, _, _ = evaluate.DETECTORS["sports_player_v9"]
    model = vision.load_models()["players"]
    sequences = {}
    for seq in seqs:
        frames = evaluate.load_seq(split, seq)
        detections = evaluate.detection_predictions(frames, model, "sports_player_v9", weights, imgsz, split, seq, 1)
        sequences[seq] = frames, detections
    out = {
        "split": split,
        "trackeval_version": version("trackeval"),
        "frames": sum(len(f) for f, _ in sequences.values()),
    }
    for method in ("bytetrack", "botsort", "botsort_cut_safe"):
        rows = {seq: {} for seq in sequences}
        combined = {name: {} for name, _ in metrics}
        for seq, (frames, predictions) in sequences.items():
            data, cuts = sequence_data(frames, predictions, method)
            rows[seq].update(gt_positions=data["num_gt_dets"], tracked_positions=data["num_tracker_dets"])
            if method == "botsort_cut_safe":
                rows[seq]["hard_cut_frames"] = cuts
            for name, metric in metrics:
                score = metric.eval_sequence(data)
                combined[name][seq] = score
                rows[seq][name] = int(score[name]) if name == "IDSW" else round(float(np.mean(score[name])), 4)
        pooled = {}
        for name, metric in metrics:
            value = metric.combine_sequences(combined[name])[name]
            pooled[name] = int(value) if name == "IDSW" else round(float(np.mean(value)), 4)
        out[method] = {"clips": rows, "pooled": pooled}
        print(method, pooled, flush=True)
    (vision.ROOT / f"analysis/tracking_{split}.json").write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    main()
