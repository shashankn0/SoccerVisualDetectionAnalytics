"""Phase 2 vision pipeline.

Soccer-trained YOLOv8x detection (ball / goalkeeper / player / referee), ByteTrack IDs,
SigLIP + UMAP + KMeans team split, PnLCalib pitch registration with a YOLO landmark
fallback, ball tracking with gap filling, and radar + Voronoi views.

    python vision.py uploads/videoplaybacktest.mp4

Writes processed_videos/<name>_phase2.mp4 (broadcast + radar + Voronoi) and
processed_videos/<name>_positions.csv. Estimated values are marked, never mixed in silently:
pitch_state is measured / held / none, and ball rows carry estimated=1 when gap-filled.
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pnl_calibration
import supervision as sv
from sports.annotators.soccer import draw_pitch, draw_pitch_voronoi_diagram, draw_points_on_pitch
from sports.configs.soccer import SoccerPitchConfiguration
from ultralytics import YOLO
from ultralytics.engine.results import Boxes
from ultralytics.trackers.byte_tracker import BYTETracker
from ultralytics.trackers.bot_sort import BOTSORT
from ultralytics.utils.checks import check_yaml
import yaml

from homography import estimate_homography, transform_points

ROOT = Path(__file__).resolve().parent
# FIFA markings (cm). The sports package default uses a 41 x 20.15 m penalty box; real dimensions
# cut the median mapping error on SoccerNet-GSR valid from 10.3 m to 8.6 m.
CONFIG = SoccerPitchConfiguration(width=6800, length=10500, penalty_box_width=4032, penalty_box_length=1650,
                                  goal_box_width=1832, goal_box_length=550, centre_circle_radius=915,
                                  penalty_spot_distance=1100)
# keypoint template in centred metres (x along the length, y across), the SoccerNet-GSR convention
PITCH_M = np.array(CONFIG.vertices, dtype=float) / 100.0 - [52.5, 34.0]
# The pretrained detector labels the intersections of the penalty arc and penalty area.
# The v1 pose training labels were generated from the original 32 points above.
PRETRAINED_PITCH_M = PITCH_M.copy()
arc_offset = np.sqrt(CONFIG.centre_circle_radius**2 - (CONFIG.penalty_box_length - CONFIG.penalty_spot_distance)**2) / 100
PRETRAINED_PITCH_M[[10, 11, 18, 19], 1] = [-arc_offset, arc_offset, -arc_offset, arc_offset]
BALL, GOALKEEPER, PLAYER, REFEREE = 0, 1, 2, 3

# Chosen on SoccerNet-GSR valid sequences (eval/evaluate.py), reported on test sequences.
KP_CONF = 0.5        # keep keypoints above this confidence
HOLD_FRAMES = 12     # reuse the last measured homography for up to 0.5 s at 25 fps
BALL_CONF = 0.3
BALL_MAX_JUMP = 40   # px per frame a ball candidate may move from the last accepted one
BALL_MAX_GAP = 10    # fill gaps of up to 10 frames (0.4 s) by linear interpolation


def load_models(device=0):
    return {
        "players": YOLO(str(ROOT / "models/football-player-detection.pt")),
        "ball": YOLO(str(ROOT / "models/football-ball-detection.pt")),
        "pitch": YOLO(str(ROOT / "models/football-pitch-detection.pt")),
        "device": device,
    }


def pitch_homography(kp_xy, kp_conf, conf=KP_CONF, *, template=PRETRAINED_PITCH_M):
    """Image-to-pitch homography from detected keypoints, or None if too few are reliable."""
    keep = np.asarray(kp_conf) > conf
    if keep.sum() < 4:
        return None
    try:
        matrix, _ = estimate_homography(np.asarray(kp_xy)[keep], template[keep], ransac_threshold=1.0)
    except ValueError:
        return None
    return matrix


class PitchTracker:
    """Per-frame homography; holds the last measured one for a short time, marked 'held'."""

    def __init__(self, hold=HOLD_FRAMES):
        self.hold, self.last, self.age = hold, None, 0

    def update(self, matrix):
        if matrix is not None:
            self.last, self.age = matrix, 0
            return matrix, "measured"
        self.age += 1
        if self.last is not None and self.age <= self.hold:
            return self.last, "held"
        return None, "none"


def detect_keypoints(models, frame, *, square=True):
    source = cv2.resize(frame, (640, 640)) if square else frame
    r = models["pitch"].predict(source, imgsz=640, conf=0.3, verbose=False, device=models["device"])[0]
    if r.keypoints is None or len(r.keypoints) == 0:
        return np.zeros((32, 2)), np.zeros(32)
    xy = r.keypoints.xy[0].cpu().numpy()
    if square:
        xy = xy * np.array([frame.shape[1], frame.shape[0]]) / 640
    return xy, r.keypoints.conf[0].cpu().numpy()


def ball_centres(boxes, scores, classes):
    return [((x1 + x2) / 2, (y1 + y2) / 2, float(score))
            for (x1, y1, x2, y2), score, cls in zip(boxes, scores, classes, strict=True) if cls == BALL]


def ball_candidates(models, frame, conf=BALL_CONF):
    r = models["ball"].predict(frame, imgsz=1280, conf=conf, verbose=False, device=models["device"])[0]
    det = sv.Detections.from_ultralytics(r)
    return ball_centres(det.xyxy, det.confidence, det.class_id)


def track_ball(cands, max_jump=BALL_MAX_JUMP, max_gap=BALL_MAX_GAP):
    """cands: per frame, a list of (x, y, conf). Returns per frame (x, y, estimated) or None."""
    out, last, last_i, weaker = [None] * len(cands), None, None, 0
    for i, frame_cands in enumerate(cands):
        if last_i is not None and i - last_i > 25:  # lost for a second: re-acquire from scratch
            last = None
        if not frame_cands:
            continue
        strongest = max(frame_cands, key=lambda c: c[2])
        if last is None:
            best = strongest
        else:
            near = [c for c in frame_cands if np.hypot(c[0] - last[0], c[1] - last[1]) <= max_jump * (i - last_i)]
            # a clearly more confident candidate elsewhere for 5 frames running means we follow the wrong object
            weaker = weaker + 1 if not near or strongest[2] > max(c[2] for c in near) + 0.2 else 0
            if weaker >= 5:
                best, weaker = strongest, 0
            elif near:
                best = max(near, key=lambda c: c[2])
            else:
                continue
        out[i], last, last_i = (best[0], best[1], False), best, i
    known = [i for i, o in enumerate(out) if o]
    for a, b in zip(known, known[1:]):
        if 1 < b - a <= max_gap + 1:
            for k in range(a + 1, b):
                t = (k - a) / (b - a)
                out[k] = (out[a][0] + t * (out[b][0] - out[a][0]), out[a][1] + t * (out[b][1] - out[a][1]), True)
    return out


def people_and_ball(models, frame):
    r = models["players"].predict(frame, imgsz=1280, conf=0.3, verbose=False, device=models["device"])[0]
    det = sv.Detections.from_ultralytics(r)
    people = det[det.class_id != BALL].with_nms(threshold=0.5, class_agnostic=True)
    return people, ball_centres(det.xyxy, det.confidence, det.class_id)


def detect_people(models, frame):
    return people_and_ball(models, frame)[0]


def make_tracker(method="bytetrack"):
    tracker_class = {"bytetrack": BYTETracker, "botsort": BOTSORT}[method]
    config = yaml.safe_load(Path(check_yaml(f"{method}.yaml")).read_text(encoding="utf-8"))
    return tracker_class(SimpleNamespace(**config))


def track_people(tracker, people, shape, frame=None):
    boxes = Boxes(np.column_stack((people.xyxy, people.confidence, people.class_id)), shape)
    tracks = tracker.update(boxes, img=frame).reshape(-1, 8)
    return sv.Detections(xyxy=tracks[:, :4], tracker_id=tracks[:, 4].astype(int),
                         confidence=tracks[:, 5], class_id=tracks[:, 6].astype(int))


def assign_goalkeepers(xy_m, team, class_id):
    """Each goalkeeper joins the team whose visible players' centre is nearer on the pitch.
    Needs players of both teams on screen; otherwise goalkeepers stay unassigned (-1)."""
    team = team.copy()
    if not ((team == 0).any() and (team == 1).any()):
        return team
    centres = [xy_m[team == t].mean(axis=0) for t in (0, 1)]  # fixed before any goalkeeper is added
    for k in np.where(class_id == GOALKEEPER)[0]:
        team[k] = int(np.argmin([np.linalg.norm(xy_m[k] - c) for c in centres]))
    return team


def fit_teams(models, video, stride=25):
    from sports.common.team import TeamClassifier
    crops = []
    for frame in sv.get_video_frames_generator(video, stride=stride):
        det = detect_people(models, frame)
        crops += [sv.crop_image(frame, xyxy) for xyxy in det[det.class_id == PLAYER].xyxy]
    teams = TeamClassifier(device="cuda" if models["device"] != "cpu" else "cpu")
    teams.reducer.set_params(random_state=42)
    teams.cluster_model.set_params(random_state=42)
    teams.fit(crops)
    return teams


def run_video(video, out_dir=ROOT / "processed_videos"):
    video, out_dir = Path(video), Path(out_dir)
    out_dir.mkdir(exist_ok=True)
    models = load_models()
    calibrate = pnl_calibration.load_calibrator() if pnl_calibration.available() else None
    method = f"PnLCalib every {pnl_calibration.STRIDE} frames" if calibrate else "YOLO landmarks every frame"
    print(f"Pitch mapping: {method}", flush=True)
    teams = fit_teams(models, str(video))
    tracker, pitch = make_tracker(), PitchTracker()
    rows, ball_cands, frames_meta = [], [], []

    for i, frame in enumerate(sv.get_video_frames_generator(str(video))):
        people, player_model_balls = people_and_ball(models, frame)
        det = track_people(tracker, people, frame.shape[:2])
        team = np.full(len(det), -1)
        players = det.class_id == PLAYER
        if players.any():
            team[players] = teams.predict([sv.crop_image(frame, b) for b in det.xyxy[players]])
        if calibrate is None:
            measurement = pitch_homography(*detect_keypoints(models, frame))
        elif i % pnl_calibration.STRIDE == 0:
            measurement, _ = calibrate(frame)
        else:
            measurement = None
        matrix, state = pitch.update(measurement)
        feet = det.get_anchors_coordinates(sv.Position.BOTTOM_CENTER)
        xy_m = transform_points(matrix, feet) if matrix is not None and len(feet) else np.full((len(det), 2), np.nan)
        if matrix is not None:
            team = assign_goalkeepers(xy_m, team, det.class_id)
        for k in range(len(det)):
            role = {GOALKEEPER: "goalkeeper", PLAYER: "player", REFEREE: "referee"}[int(det.class_id[k])]
            rows.append([i, int(det.tracker_id[k]), role, int(team[k]), *np.round(feet[k], 1),
                         *np.round(xy_m[k], 2), state, 0])
        ball_cands.append(ball_candidates(models, frame) + player_model_balls)
        frames_meta.append((det, team, matrix, state))

    ball = track_ball(ball_cands)
    for i, b in enumerate(ball):
        matrix, state = frames_meta[i][2], frames_meta[i][3]
        if b is None:
            continue
        xy = transform_points(matrix, b[:2]) if matrix is not None else (np.nan, np.nan)
        rows.append([i, -1, "ball", -1, round(b[0], 1), round(b[1], 1), *np.round(xy, 2), state, int(b[2])])

    csv_path = out_dir / f"{video.stem}_positions.csv"
    with open(csv_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["frame", "track_id", "role", "team", "x_img", "y_img", "x_m", "y_m", "pitch_state", "estimated"])
        w.writerows(sorted(rows))
    _render(video, out_dir / f"{video.stem}_phase2.mp4", frames_meta, ball)
    return csv_path


TEAM_COLORS = [sv.Color.from_hex("#00BFFF"), sv.Color.from_hex("#FF1493")]


def _render(video, out_path, frames_meta, ball):
    info = sv.VideoInfo.from_video_path(str(video))
    ellipse = sv.EllipseAnnotator(color=sv.ColorPalette([*TEAM_COLORS, sv.Color.from_hex("#FFD700")]), thickness=2)
    label = sv.LabelAnnotator(color=sv.ColorPalette([*TEAM_COLORS, sv.Color.from_hex("#FFD700")]),
                              text_color=sv.Color.BLACK, text_position=sv.Position.BOTTOM_CENTER)
    W = 1280
    writer = None
    for i, frame in enumerate(sv.get_video_frames_generator(str(video))):
        det, team, matrix, state = frames_meta[i]
        color_idx = np.where(team >= 0, team, 2)  # referees (no team) in yellow
        top = ellipse.annotate(frame.copy(), det, custom_color_lookup=color_idx)
        top = label.annotate(top, det, labels=[f"#{t}" for t in det.tracker_id], custom_color_lookup=color_idx)
        b = ball[i]
        if b is not None:  # filled triangle = detected, hollow circle = estimated (gap-filled)
            c = (int(b[0]), int(b[1]))
            if b[2]:
                cv2.circle(top, c, 10, (255, 255, 255), 2)
            else:
                cv2.drawMarker(top, c, (255, 255, 255), cv2.MARKER_TRIANGLE_DOWN, 22, 3)
        cv2.putText(top, f"pitch mapping: {state}", (24, 48), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (255, 255, 255), 3)
        top = cv2.resize(top, (W, int(W * info.height / info.width)))
        radar, voronoi = draw_pitch(CONFIG), draw_pitch(CONFIG)
        if matrix is not None:
            feet = det.get_anchors_coordinates(sv.Position.BOTTOM_CENTER)
            xy_cm = (transform_points(matrix, feet) + [52.5, 34.0]) * 100 if len(feet) else np.empty((0, 2))
            for t in (0, 1):
                pts = xy_cm[team == t]
                if len(pts):
                    radar = draw_points_on_pitch(CONFIG, pts, face_color=TEAM_COLORS[t], pitch=radar)
            if (team == 0).any() and (team == 1).any():
                voronoi = draw_pitch_voronoi_diagram(CONFIG, xy_cm[team == 0], xy_cm[team == 1],
                                                     team_1_color=TEAM_COLORS[0], team_2_color=TEAM_COLORS[1],
                                                     pitch=voronoi)
            if b is not None:
                bxy = (transform_points(matrix, b[:2]) + [52.5, 34.0]) * 100
                radar = draw_points_on_pitch(CONFIG, bxy[None], face_color=sv.Color.WHITE, radius=8, pitch=radar)
        panels = [cv2.resize(p, (W // 2, int(W // 2 * p.shape[0] / p.shape[1]))) for p in (radar, voronoi)]
        cv2.putText(panels[1], "visible players only", (12, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        out = np.vstack([top, np.hstack(panels)])
        if writer is None:
            writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), info.fps, out.shape[1::-1])
        writer.write(out)
    writer.release()


if __name__ == "__main__":
    print(run_video(sys.argv[1] if len(sys.argv) > 1 else ROOT / "uploads/videoplaybacktest.mp4"))
