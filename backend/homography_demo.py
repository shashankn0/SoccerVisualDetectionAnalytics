"""Render one calibrated broadcast frame beside a metric bird's-eye pitch."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import cv2
import numpy as np

from homography import PITCH_LENGTH, PITCH_WIDTH, bbox_anchor, load_calibration, transform_points


CLASS_NAMES = {0: "ball", 1: "goalkeeper", 2: "player", 3: "referee"}
COLORS = {"ball": (255, 255, 255), "goalkeeper": (255, 160, 0), "player": (255, 80, 80), "referee": (0, 255, 255)}


def read_frame(video_path, frame_number):
    capture = cv2.VideoCapture(str(video_path))
    capture.set(cv2.CAP_PROP_POS_FRAMES, frame_number)
    ok, frame = capture.read()
    capture.release()
    if not ok:
        raise ValueError(f"could not read frame {frame_number} from {video_path}")
    return frame


def read_detections(csv_path, frame_number):
    detections = []
    with open(csv_path, newline="", encoding="utf-8") as source:
        for row in csv.DictReader(source):
            if int(row["frame"]) != frame_number:
                continue
            class_id = int(row["class_id"])
            detections.append(
                {
                    "class_id": class_id,
                    "class_name": CLASS_NAMES.get(class_id, f"class_{class_id}"),
                    "confidence": float(row["confidence"]),
                    "bbox": [float(row[key]) for key in ("x1", "y1", "x2", "y2")],
                }
            )
    return detections


def pitch_canvas(width=960, height=620):
    image = np.full((height, width, 3), (45, 120, 45), dtype=np.uint8)
    margin = 45

    def point(x, y):
        return (
            int(margin + x / PITCH_LENGTH * (width - 2 * margin)),
            int(margin + y / PITCH_WIDTH * (height - 2 * margin)),
        )

    cv2.rectangle(image, point(0, 0), point(PITCH_LENGTH, PITCH_WIDTH), (255, 255, 255), 2)
    cv2.line(image, point(PITCH_LENGTH / 2, 0), point(PITCH_LENGTH / 2, PITCH_WIDTH), (255, 255, 255), 2)
    center = point(PITCH_LENGTH / 2, PITCH_WIDTH / 2)
    radius = int(9.15 / PITCH_LENGTH * (width - 2 * margin))
    cv2.circle(image, center, radius, (255, 255, 255), 2)
    for x, direction in ((0, 1), (PITCH_LENGTH, -1)):
        x2 = x + direction * 16.5
        cv2.rectangle(image, point(min(x, x2), 13.84), point(max(x, x2), 54.16), (255, 255, 255), 2)
        x2 = x + direction * 5.5
        cv2.rectangle(image, point(min(x, x2), 24.84), point(max(x, x2), 43.16), (255, 255, 255), 2)
    return image, point


def render(video_path, detections_path, calibration_path, output_path, coordinates_path):
    matrix, metrics, calibration = load_calibration(calibration_path)
    frame_number = int(calibration["frame"])
    frame = read_frame(video_path, frame_number)
    expected_size = calibration.get("image_size")
    if expected_size and expected_size != [frame.shape[1], frame.shape[0]]:
        raise ValueError(f"calibration is for {expected_size}, video frame is {[frame.shape[1], frame.shape[0]]}")

    annotated = frame.copy()
    pitch, pitch_point = pitch_canvas()
    detections = read_detections(detections_path, frame_number)
    if not detections:
        raise ValueError(f"no detections found for frame {frame_number} in {detections_path}")
    rows = []
    for index, detection in enumerate(detections):
        anchor = bbox_anchor(detection["bbox"], detection["class_name"])
        x_m, y_m = transform_points(matrix, anchor)
        in_bounds = 0 <= x_m <= PITCH_LENGTH and 0 <= y_m <= PITCH_WIDTH
        color = COLORS.get(detection["class_name"], (180, 180, 180))
        x1, y1, x2, y2 = map(int, detection["bbox"])
        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
        cv2.circle(annotated, tuple(map(int, anchor)), 5, color, -1)
        cv2.putText(annotated, f"{x_m:.1f}, {y_m:.1f}m", (x1, y2 + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
        if in_bounds:
            cv2.circle(pitch, pitch_point(x_m, y_m), 8 if detection["class_name"] != "ball" else 5, color, -1)
        rows.append(
            {
                "frame": frame_number,
                "detection_id": index,
                "class_id": detection["class_id"],
                "class_name": detection["class_name"],
                "confidence": detection["confidence"],
                "image_x": anchor[0],
                "image_y": anchor[1],
                "pitch_x_m": x_m,
                "pitch_y_m": y_m,
                "in_pitch_bounds": in_bounds,
            }
        )

    for item, error in zip(calibration["correspondences"], metrics["errors_m"]):
        point = tuple(map(int, item["image"]))
        cv2.circle(annotated, point, 7, (0, 255, 0), -1)
        cv2.putText(annotated, f"{item['label']} ({error:.2f}m)", (point[0] + 8, point[1] - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 0), 1)

    cv2.putText(pitch, f"Calibration RMSE: {metrics['rmse_m']:.2f}m | inliers: {metrics['inliers']}/{metrics['points']}", (35, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
    resized = cv2.resize(annotated, (960, 540))
    cv2.putText(resized, "Broadcast frame: boxes + ground-contact anchors", (20, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 3)
    cv2.putText(resized, "Broadcast frame: boxes + ground-contact anchors", (20, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 1)
    pitch = cv2.resize(pitch, (960, 540))
    combined = cv2.hconcat([resized, pitch])
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output_path), combined)

    Path(coordinates_path).parent.mkdir(parents=True, exist_ok=True)
    with open(coordinates_path, "w", newline="", encoding="utf-8") as destination:
        writer = csv.DictWriter(destination, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    return metrics, rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", default="uploads/videoplaybacktest.mp4")
    parser.add_argument("--detections", default="detection_results.csv")
    parser.add_argument("--calibration", default="calibrations/videoplaybacktest_frame_0000.json")
    parser.add_argument("--output", default="analysis/homography_frame_0000.jpg")
    parser.add_argument("--coordinates", default="analysis/homography_frame_0000.csv")
    args = parser.parse_args()
    metrics, rows = render(args.video, args.detections, args.calibration, args.output, args.coordinates)
    print(f"projected {len(rows)} detections; RMSE={metrics['rmse_m']:.2f}m; inliers={metrics['inliers']}/{metrics['points']}")
    print(f"wrote {args.output} and {args.coordinates}")


if __name__ == "__main__":
    main()
