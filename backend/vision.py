"""Run the vision pipeline: python vision.py <video>
Writes <name>_phase2.mp4 and <name>_positions.csv to processed_videos/ by default
pitch_state is measured, held or none; estimated=1 marks gap-filled ball rows"""

from __future__ import annotations

import argparse
import csv
import math
import tempfile
from collections import Counter, defaultdict
from itertools import islice
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import supervision as sv
import yaml
from sports.annotators.soccer import draw_pitch, draw_pitch_voronoi_diagram, draw_points_on_pitch
from sports.configs.soccer import SoccerPitchConfiguration
from ultralytics import YOLO
from ultralytics.engine.results import Boxes
from ultralytics.trackers.bot_sort import BOTSORT
from ultralytics.trackers.byte_tracker import BYTETracker
from ultralytics.utils.checks import check_yaml

import pnl_calibration
from homography import estimate_homography, transform_points

ROOT = Path(__file__).resolve().parent
# FIFA markings in cm; real penalty-box dimensions cut valid-set median error from 10.3 m to 8.6 m
CONFIG = SoccerPitchConfiguration(
    width=6800,
    length=10500,
    penalty_box_width=4032,
    penalty_box_length=1650,
    goal_box_width=1832,
    goal_box_length=550,
    centre_circle_radius=915,
    penalty_spot_distance=1100,
)
# Template in centred metres, with x along the length and y across per SoccerNet-GSR
PITCH_M = np.array(CONFIG.vertices, dtype=float) / 100.0 - [52.5, 34.0]
# The pitch model labels where the penalty arc meets the penalty area
arc_offset = (
    np.sqrt(CONFIG.centre_circle_radius**2 - (CONFIG.penalty_box_length - CONFIG.penalty_spot_distance) ** 2) / 100
)
PITCH_M[[10, 11, 18, 19], 1] = [-arc_offset, arc_offset, -arc_offset, arc_offset]
BALL, GOALKEEPER, PLAYER, REFEREE = 0, 1, 2, 3
UNKNOWN = -1
ROLE_NAMES = {GOALKEEPER: "goalkeeper", PLAYER: "player", REFEREE: "referee", UNKNOWN: "unknown"}

# Chosen on SoccerNet-GSR validation sequences and reported on test sequences
KP_CONF = 0.5  # Confidence cutoff
HOLD_FRAMES = 12  # Reuse the last homography for up to 0.5 s at 25 fps
BALL_CONF = 0.1
BALL_MAX_JUMP = 40  # Pixels per frame
BALL_MAX_GAP = 10  # Interpolate gaps up to 0.4 s
HSV_FIT_FRAMES = 100
SHOT_CUT_DIFF = 24  # Mean BGR difference on a 96 x 54 thumbnail
MIN_TRACK_VOTES = 3


class VideoLimitError(ValueError):
    """Raised when a video exceeds max_frames during decoding"""


def load_models(device=0):
    return {
        "players": YOLO(str(ROOT / "models/football-player-detection.pt")),
        "ball": YOLO(str(ROOT / "models/football-ball-detection.pt")),
        "pitch": YOLO(str(ROOT / "models/football-pitch-detection.pt")),
        "device": device,
    }


def pitch_homography(kp_xy, kp_conf, conf=KP_CONF):
    """Fit an image-to-pitch homography when enough keypoints are reliable"""
    keep = np.asarray(kp_conf) > conf
    if keep.sum() < 4:
        return None
    try:
        matrix, _ = estimate_homography(np.asarray(kp_xy)[keep], PITCH_M[keep], ransac_threshold=1.0)
    except ValueError:
        return None
    return matrix


class PitchTracker:
    """Hold the last measured homography briefly and mark it as held"""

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


def detect_keypoints(models, frame):
    source = cv2.resize(frame, (640, 640))
    r = models["pitch"].predict(source, imgsz=640, conf=0.3, verbose=False, device=models["device"])[0]
    if r.keypoints is None or len(r.keypoints) == 0:
        return np.zeros((32, 2)), np.zeros(32)
    xy = r.keypoints.xy[0].cpu().numpy() * np.array([frame.shape[1], frame.shape[0]]) / 640
    return xy, r.keypoints.conf[0].cpu().numpy()


def ball_centres(boxes, scores, classes):
    return [
        ((x1 + x2) / 2, (y1 + y2) / 2, float(score))
        for (x1, y1, x2, y2), score, cls in zip(boxes, scores, classes, strict=True)
        if cls == BALL
    ]


def ball_candidates(models, frame, conf=BALL_CONF):
    r = models["ball"].predict(frame, imgsz=1280, conf=conf, verbose=False, device=models["device"])[0]
    det = sv.Detections.from_ultralytics(r)
    return ball_centres(det.xyxy, det.confidence, det.class_id)


def fuse_ball_sources(dedicated, player):
    """Trust the dedicated detector near frames where both models agree"""
    pairs = list(zip(dedicated, player, strict=True))
    agreed = [
        any(math.dist(a[:2], b[:2]) <= 15 for a in first for b in second if b[2] >= BALL_CONF)
        for first, second in pairs
    ]
    combined = []
    for i, (first, second) in enumerate(pairs):
        confirmed = sum(agreed[max(0, i - 12) : i + 13]) >= 4
        candidates = first + second if confirmed else second
        threshold = 0.2 if confirmed else BALL_CONF
        combined.append([tuple(map(float, c)) for c in candidates if c[2] >= threshold])
    return combined


def track_ball(cands, max_jump=BALL_MAX_JUMP, max_gap=BALL_MAX_GAP):
    """Confirm a ball trajectory before drawing detections or filling short gaps"""
    out = [None] * len(cands)
    last = None
    for i, frame in enumerate(cands):
        best_score = 0
        # Vote once per neighbouring frame when both detectors see the same ball
        for x, y, conf in frame:
            support = []
            for j in range(max(0, i - 6), min(len(cands), i + 7)):
                if j == i:
                    continue
                dt = j - i
                for u, v, weight in cands[j]:
                    vx, vy = (u - x) / dt, (v - y) / dt
                    if math.hypot(vx, vy) <= max_jump:
                        support.append((dt, vx, vy, weight))
            for _, vx, vy, weight in support:
                votes = {}
                for t, dx, dy, score in support:
                    if math.hypot(dx - vx, dy - vy) * abs(t) <= 8 + abs(t):
                        votes[t] = max(votes.get(t, 0), score)
                # Strong pairs survive brief occlusions; weak hits need a longer path
                if len(votes) < 4 and min(conf, weight) < 0.7:
                    continue
                if math.hypot(vx, vy) < 1.2 and max(conf, weight) < 0.6:
                    continue
                strength = conf + sum(votes.values()) + 0.2 * len(votes)
                if last is not None and i - last <= max_gap + 1:
                    dist = math.dist((x, y), out[last][:2])
                    if dist <= max_jump * (i - last):
                        strength += 1
                    elif i == last + 1:
                        continue
                if strength > best_score:
                    best_score = strength
                    out[i] = (x, y, False)
        if out[i] is None:
            continue
        if last is not None:
            gap = i - last
            x, y = out[last][:2]
            dx, dy = (out[i][0] - x) / gap, (out[i][1] - y) / gap
            # Reacquisition can start a new track; never bridge a distant switch
            if 1 < gap <= max_gap + 1 and math.hypot(dx, dy) <= min(24, max_jump):
                for t in range(1, gap):
                    out[last + t] = (x + t * dx, y + t * dy, True)
        last = i

    # Short motion can come from a shirt or pitch marking
    # Keep short paths only when a direct detection is also confident
    start = 0
    for end in range(len(out) + 1):
        if end < len(out) and out[end] is not None:
            continue
        if 0 < end - start < 12:
            strong = any(
                conf >= 0.7 and (x, y) == out[j][:2]
                for j in range(start, end)
                if not out[j][2]
                for x, y, conf in cands[j]
            )
            if not strong:
                out[start:end] = [None] * (end - start)
        start = end + 1
    return out


def people_and_ball(models, frame):
    r = models["players"].predict(frame, imgsz=1280, conf=BALL_CONF, verbose=False, device=models["device"])[0]
    det = sv.Detections.from_ultralytics(r)
    people = det[(det.class_id != BALL) & (det.confidence >= 0.3)].with_nms(threshold=0.5, class_agnostic=True)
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
    return sv.Detections(
        xyxy=tracks[:, :4],
        tracker_id=tracks[:, 4].astype(int),
        confidence=tracks[:, 5],
        class_id=tracks[:, 6].astype(int),
    )


class ShotTracker:
    """Keep track IDs unique when the tracker resets between shots"""

    def __init__(self, method="botsort"):
        self.tracker = make_tracker(method)
        self.previous = None
        self.offset = self.last_id = 0

    def update(self, people, frame):
        thumbnail = cv2.resize(frame, (96, 54), interpolation=cv2.INTER_AREA)
        # shortcut: Resets on visual cuts; add shot detection and appearance matching for cross-shot ReID
        cut = self.previous is not None and cv2.absdiff(thumbnail, self.previous).mean() >= SHOT_CUT_DIFF
        if cut:
            self.tracker.reset()
            self.offset = self.last_id
        self.previous = thumbnail
        det = track_people(self.tracker, people, frame.shape[:2], frame)
        det.tracker_id += self.offset
        if len(det):
            self.last_id = max(self.last_id, int(det.tracker_id.max()))
        return det, cut


def stabilize_track_labels(frames_meta):
    """Freeze shot-local role and team labels when evidence is consistent"""
    roles, teams = defaultdict(Counter), defaultdict(Counter)
    for det, team, _, _ in frames_meta:
        for track, role, observed_team in zip(det.tracker_id, det.class_id, team, strict=True):
            roles[track][role] += 1
            if role == PLAYER and observed_team >= 0:
                teams[track][observed_team] += 1

    stable_roles, stable_teams = {}, {}
    for track, votes in roles.items():
        role, count = votes.most_common(1)[0]
        referee_conflict = role == PLAYER and votes[REFEREE] >= MIN_TRACK_VOTES
        if not referee_conflict and count >= MIN_TRACK_VOTES and count / votes.total() >= 0.8:
            stable_roles[track] = role
        team_votes = teams[track]
        # A track must not count for both teams; keeper kit is separate evidence
        if stable_roles.get(track) == PLAYER and len(team_votes) == 1 and team_votes.total() >= MIN_TRACK_VOTES:
            stable_teams[track] = team_votes.most_common(1)[0][0]

    for det, _, matrix, state in frames_meta:
        det.class_id = np.array([stable_roles.get(track, UNKNOWN) for track in det.tracker_id], dtype=int)
        team = np.array([stable_teams.get(track, UNKNOWN) for track in det.tracker_id], dtype=int)
        yield det, team, matrix, state


def fit_hsv_teams(crops):
    """Fit two outfield kit colours and return a predictor that uses -1 for unassigned"""
    from sklearn.cluster import KMeans

    def features(crop):
        h, w = crop.shape[:2]
        torso = crop[h * 15 // 100 : max(1, h // 2), w // 5 : w - w // 5]
        if torso.size == 0:
            return None
        hsv = cv2.cvtColor(torso, cv2.COLOR_BGR2HSV)
        grass = cv2.inRange(hsv, (35, 55, 0), (90, 255, 255))
        pixels = hsv[grass == 0].astype(np.float32)
        if not len(pixels):
            return None
        hue = pixels[:, 0] * (np.pi / 90)
        sat, value = pixels[:, 1:].T / 255
        # Circular hue keeps both ends of OpenCV's red range close
        return np.median(np.column_stack((sat * np.cos(hue), sat * np.sin(hue), value)), axis=0)

    samples = [f for crop in crops if (f := features(crop)) is not None]
    centres = (
        KMeans(n_clusters=2, n_init=10, random_state=42).fit(samples).cluster_centers_
        if len(samples) >= 2 and len(np.unique(samples, axis=0)) >= 2
        else None
    )
    # shortcut: Reject distant kits by colour; let the detector separate referees from keepers
    max_distance = max(0.16, 0.75 * np.linalg.norm(centres[0] - centres[1])) if centres is not None else 0

    def predict(crops):
        teams = np.full(len(crops), -1, dtype=int)
        if centres is not None:
            for i, crop in enumerate(crops):
                feature = features(crop)
                if feature is not None:
                    distances = np.linalg.norm(centres - feature, axis=1)
                    team = int(np.argmin(distances))
                    if distances[team] <= max_distance:
                        teams[i] = team
        return teams

    return predict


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


def run_video(
    video,
    out_dir=ROOT / "processed_videos",
    *,
    team_method="hsv",
    tracker_method="botsort",
    max_frames=None,
    tiled_ball=False,
    small_ball_weights=None,
):
    video, out_dir = Path(video), Path(out_dir)
    out_dir.mkdir(exist_ok=True)
    models = load_models()
    calibrate = pnl_calibration.load_calibrator() if pnl_calibration.available() else None
    method = f"PnLCalib every {pnl_calibration.STRIDE} frames" if calibrate else "YOLO landmarks every frame"
    print(f"Pitch mapping: {method}", flush=True)
    if team_method == "hsv":
        crops = []
        for frame in islice(sv.get_video_frames_generator(str(video)), HSV_FIT_FRAMES):
            det = detect_people(models, frame)
            crops.extend(sv.crop_image(frame, b).copy() for b in det[det.class_id == PLAYER].xyxy)
        predict_teams = fit_hsv_teams(crops)
    elif team_method == "siglip":
        predict_teams = fit_teams(models, str(video)).predict
    else:
        raise ValueError(f"Unknown team method: {team_method}")
    print(f"Player tracking: {tracker_method}; team classification: {team_method}", flush=True)
    tracker, pitch = ShotTracker(tracker_method), PitchTracker()
    rows, dedicated_balls, player_balls, frames_meta = [], [], [], []
    cuts = []
    tile_balls, patch_balls = [], []
    if tiled_ball or small_ball_weights:
        import small_ball

        detector = small_ball.SmallBall(small_ball_weights, models["device"]) if small_ball_weights else None

    for i, frame in enumerate(sv.get_video_frames_generator(str(video))):
        if max_frames is not None and i >= max_frames:
            raise VideoLimitError(f"video exceeds {max_frames} frames")
        people, player_model_balls = people_and_ball(models, frame)
        det, cut = tracker.update(people, frame)
        if cut:
            cuts.append(i)
            pitch = PitchTracker()
        team = np.full(len(det), -1)
        players = det.class_id == PLAYER
        if players.any():
            team[players] = predict_teams([sv.crop_image(frame, b) for b in det.xyxy[players]])
        if calibrate is None:
            measurement = pitch_homography(*detect_keypoints(models, frame))
        elif cut or i % pnl_calibration.STRIDE == 0:
            measurement, _ = calibrate(frame)
        else:
            measurement = None
        matrix, state = pitch.update(measurement)
        dedicated_balls.append(ball_candidates(models, frame))
        player_balls.append(player_model_balls)
        if tiled_ball:
            tile_balls.append(small_ball.tiled_ball_candidates(models, frame) if i % 2 == 0 else [])
        if small_ball_weights:
            patch_balls.append(detector(frame))
        frames_meta.append((det, team, matrix, state))

    if not frames_meta:
        raise ValueError(f"no readable frames in {video}")
    print(f"Detected hard cuts at frames: {cuts}", flush=True)
    frames_meta = list(stabilize_track_labels(frames_meta))
    for i, (det, team, matrix, state) in enumerate(frames_meta):
        feet = det.get_anchors_coordinates(sv.Position.BOTTOM_CENTER)
        xy_m = transform_points(matrix, feet) if matrix is not None and len(feet) else np.full((len(det), 2), np.nan)
        for k in range(len(det)):
            role = ROLE_NAMES[det.class_id[k]]
            rows.append(
                [i, int(det.tracker_id[k]), role, int(team[k]), *np.round(feet[k], 1), *np.round(xy_m[k], 2), state, 0]
            )

    ball = []
    for start, end in zip([0, *cuts], [*cuts, len(frames_meta)], strict=True):
        candidates = fuse_ball_sources(dedicated_balls[start:end], player_balls[start:end])
        path = found = track_ball(candidates)
        if tiled_ball or small_ball_weights:
            path = small_ball.reject_static_ball_paths(path, frames_meta[start:end])
        if small_ball_weights:
            # Only use the small network where the main tracker found nothing
            patches = [[] if old else hits for old, hits in zip(found, patch_balls[start:end], strict=True)]
            path = small_ball.recover_small_ball(path, patches, dedicated_balls[start:end], player_balls[start:end])
        if tiled_ball:
            path = small_ball.extend_ball_track(path, tile_balls[start:end])
        ball.extend(path)
    for i, b in enumerate(ball):
        matrix, state = frames_meta[i][2], frames_meta[i][3]
        if b is None:
            continue
        xy = transform_points(matrix, b[:2]) if matrix is not None else (np.nan, np.nan)
        rows.append([i, -1, "ball", -1, round(b[0], 1), round(b[1], 1), *np.round(xy, 2), state, int(b[2])])

    csv_path = out_dir / f"{video.stem}_positions.csv"
    video_path = out_dir / f"{video.stem}_phase2.mp4"
    # Replace earlier results only once both new files are complete
    with tempfile.TemporaryDirectory(dir=out_dir) as tmp:
        new_csv, new_video = Path(tmp) / csv_path.name, Path(tmp) / video_path.name
        with open(new_csv, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(
                ["frame", "track_id", "role", "team", "x_img", "y_img", "x_m", "y_m", "pitch_state", "estimated"]
            )
            w.writerows(sorted(rows))
        _render(video, new_video, frames_meta, ball, team_method=team_method)
        # Put the old video back if the CSV is locked, for example open in Excel
        old_video = Path(tmp) / "previous.mp4"
        if video_path.exists():
            video_path.replace(old_video)
        try:
            new_csv.replace(csv_path)
            new_video.replace(video_path)
        except OSError:
            if old_video.exists():
                old_video.replace(video_path)
            raise
    return csv_path


TEAM_COLORS = [sv.Color.from_hex("#00BFFF"), sv.Color.from_hex("#FF1493")]


def _render(video, out_path, frames_meta, ball, *, team_method="hsv"):
    info = sv.VideoInfo.from_video_path(str(video))
    colors = sv.ColorPalette([*TEAM_COLORS, sv.Color.from_hex("#FFD700"), sv.Color.from_hex("#C0C0C0")])
    ellipse = sv.EllipseAnnotator(color=colors, thickness=2)
    label = sv.LabelAnnotator(color=colors, text_color=sv.Color.BLACK, text_position=sv.Position.BOTTOM_CENTER)
    boxes = sv.BoxAnnotator(color=colors, thickness=2)
    box_labels = sv.LabelAnnotator(color=colors, text_color=sv.Color.BLACK)
    roles = {GOALKEEPER: "GK ", REFEREE: "REF ", PLAYER: "", UNKNOWN: "? "}
    W = 1280
    writer = None
    try:
        # strict: a second read that stops early must not pass as a finished video
        frames = zip(sv.get_video_frames_generator(str(video)), frames_meta, strict=True)
        for i, (frame, (det, team, matrix, state)) in enumerate(frames):
            color_idx = np.where(team >= 0, team, np.where(det.class_id == REFEREE, 2, 3))
            labels = [f"{roles[c]}#{t}" for c, t in zip(det.class_id, det.tracker_id, strict=True)]
            if team_method == "hsv":
                top = boxes.annotate(frame.copy(), det, custom_color_lookup=color_idx)
                top = box_labels.annotate(top, det, labels=labels, custom_color_lookup=color_idx)
            else:
                top = ellipse.annotate(frame.copy(), det, custom_color_lookup=color_idx)
                top = label.annotate(top, det, labels=labels, custom_color_lookup=color_idx)
            b = ball[i]
            if b is not None:  # Filled triangle = detected; hollow circle = estimated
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
                    voronoi = draw_pitch_voronoi_diagram(
                        CONFIG,
                        xy_cm[team == 0],
                        xy_cm[team == 1],
                        team_1_color=TEAM_COLORS[0],
                        team_2_color=TEAM_COLORS[1],
                        pitch=voronoi,
                    )
                if b is not None:
                    bxy = (transform_points(matrix, b[:2]) + [52.5, 34.0]) * 100
                    radar = draw_points_on_pitch(CONFIG, bxy[None], face_color=sv.Color.WHITE, radius=8, pitch=radar)
            panels = [cv2.resize(p, (W // 2, int(W // 2 * p.shape[0] / p.shape[1]))) for p in (radar, voronoi)]
            cv2.putText(panels[1], "visible players only", (12, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
            out = np.vstack([top, np.hstack(panels)])
            if writer is None:
                writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), info.fps, out.shape[1::-1])
                if not writer.isOpened():
                    raise RuntimeError(f"could not create {out_path}")
            writer.write(out)
    finally:
        if writer is not None:
            writer.release()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("--team-method", choices=("siglip", "hsv"), default="hsv")
    parser.add_argument("--tracker", choices=("botsort", "bytetrack"), default="botsort")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "processed_videos")
    parser.add_argument("--tiled-ball", action="store_true", help="also look for the ball in two zoomed-in halves")
    parser.add_argument("--small-ball-weights", type=Path, help="checkpoint from eval.train_small_ball")
    args = parser.parse_args()
    print(
        run_video(
            args.video,
            args.out_dir,
            team_method=args.team_method,
            tracker_method=args.tracker,
            tiled_ball=args.tiled_ball,
            small_ball_weights=args.small_ball_weights,
        )
    )
