# enhanced video detection system with comprehensive object detection and tracking
import cv2
import numpy as np
from ultralytics import YOLO
import torch
from collections import defaultdict, deque
import math
import os
import gc
from torch.serialization import add_safe_globals
from ultralytics.nn.tasks import DetectionModel
from homography import bbox_anchor, load_calibration, transform_points

# configure safe globals for model loading
add_safe_globals([DetectionModel])

# video and model config
VIDEO_PATH = "uploaded_videos/videoplaybacktest.mp4"
# Using proven public model instead of custom-trained models
# yolov8x.pt auto-downloads on first run, detects 'person' class for all players
MODEL_PATHS = {
    "players": "yolov8x.pt",  # Proven public model - auto-downloads
    "ball": None,  # Will use same model with person detection
    "field": None  # Will use same model with person detection
}
CONFIDENCE_THRESHOLD = 0.25  # Lower threshold for more detections
OUTPUT_DIR = "runs/detect/enhanced_predict"
SKIP_SECONDS = 0


class EnhancedSoccerDetector:
    """comprehensive soccer detection system with tracking and field transformation."""
    
    def __init__(self, calibration_path=None):
        # detection models
        self.models = {}
        self.confidence_threshold = CONFIDENCE_THRESHOLD
        
        # object classes and colors
        self.classes = {
            'player': {'color': (0, 255, 0), 'label': 'Player'},
            'goalkeeper': {'color': (255, 0, 0), 'label': 'Goalkeeper'},
            'referee': {'color': (0, 0, 255), 'label': 'Referee'},
            'ball': {'color': (255, 255, 0), 'label': 'Ball'},
            'field': {'color': (255, 165, 0), 'label': 'Field'},
            'goal': {'color': (128, 0, 128), 'label': 'Goal'}
        }
        
        # tracking system
        self.trackers = {}
        self.next_id = 0
        self.tracks = defaultdict(lambda: {'positions': deque(maxlen=30), 'class': None, 'last_seen': 0})
        
        # field transformation matrices
        self.field_homography = None
        self.field_corners = None
        self.pitch_dimensions = (105, 68)  # standard soccer pitch in meters
        self.calibration_metrics = None
        self.calibration_frame_range = None
        self.current_frame = None

        if calibration_path:
            self.load_pitch_calibration(calibration_path)
        
        # load models
        self.load_models()

    def load_pitch_calibration(self, calibration_path):
        """Load a measured image-to-pitch calibration."""
        matrix, metrics, data = load_calibration(calibration_path)
        self.field_homography = matrix
        self.field_corners = [item["image"] for item in data["correspondences"]]
        self.calibration_metrics = metrics
        self.calibration_frame_range = data.get("valid_frame_range")
        print(f"+ loaded pitch calibration: RMSE {metrics['rmse_m']:.2f}m, {metrics['inliers']}/{metrics['points']} inliers")

    def homography_for_frame(self, frame_num=None):
        if self.field_homography is None:
            return None
        if self.calibration_frame_range and frame_num is not None:
            start, end = self.calibration_frame_range
            if not start <= frame_num <= end:
                return None
        return self.field_homography
    
    def load_models(self):
        """load detection models for different objects."""
        for name, path in MODEL_PATHS.items():
            try:
                if path:
                    # yolov8x.pt will auto-download if not present
                    self.models[name] = YOLO(path)
                    print(f"+ loaded {name} model: {path}")
                else:
                    print(f"- {name} model disabled (using main model)")
            except Exception as e:
                print(f"- failed to load {name} model: {e}")
    
    def detect_objects(self, frame):
        """detect all objects in frame using available models."""
        detections = {
            'players': [],
            'ball': [],
            'field': [],
            'goalkeepers': [],
            'referees': []
        }
        
        # detect players using yolov8x (class 0 = person)
        if 'players' in self.models:
            results = self.models['players'].predict(frame, conf=self.confidence_threshold, verbose=False, classes=[0])[0]
            if results.boxes is not None:
                for box in results.boxes:
                    x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                    conf = box.conf[0].cpu().numpy()
                    cls = int(box.cls[0].cpu().numpy())
                    
                    # determine if goalkeeper based on position
                    obj_class = self.classify_player_role(x1, y1, x2, y2, frame.shape)
                    
                    detections[obj_class].append({
                        'bbox': [int(x1), int(y1), int(x2), int(y2)],
                        'confidence': float(conf),
                        'class_id': cls
                    })
        
        # detect ball
        if 'ball' in self.models:
            results = self.models['ball'].predict(frame, conf=self.confidence_threshold, verbose=False)[0]
            if results.boxes is not None:
                for box in results.boxes:
                    x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                    conf = box.conf[0].cpu().numpy()
                    
                    detections['ball'].append({
                        'bbox': [int(x1), int(y1), int(x2), int(y2)],
                        'confidence': float(conf)
                    })
        
        # detect field lines for homography
        if 'field' in self.models:
            results = self.models['field'].predict(frame, conf=self.confidence_threshold, verbose=False)[0]
            if results.boxes is not None:
                for box in results.boxes:
                    x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                    conf = box.conf[0].cpu().numpy()
                    
                    detections['field'].append({
                        'bbox': [int(x1), int(y1), int(x2), int(y2)],
                        'confidence': float(conf)
                    })
        
        return detections
    
    def classify_player_role(self, x1, y1, x2, y2, frame_shape):
        """classify player as goalkeeper, referee, or regular player based on position."""
        h, w = frame_shape[:2]
        
        # goalkeepers are typically near the goals (top/bottom 20% of frame)
        goal_area_threshold = 0.2
        center_y = (y1 + y2) / 2
        
        if center_y < h * goal_area_threshold or center_y > h * (1 - goal_area_threshold):
            return 'goalkeepers'
        
        return 'players'
    
    def update_tracks(self, detections, frame_num):
        """update object tracks using simple tracking algorithm."""
        current_tracks = {}
        
        for class_name, objects in detections.items():
            if class_name == 'field':  # don't track field lines
                continue
                
            for obj in objects:
                bbox = obj['bbox']
                center = ((bbox[0] + bbox[2]) / 2, (bbox[1] + bbox[3]) / 2)
                
                # find best match from existing tracks
                best_id = None
                best_distance = float('inf')
                
                for track_id, track_data in self.tracks.items():
                    if track_data['class'] != class_name:
                        continue
                    
                    if track_data['positions']:
                        last_pos = track_data['positions'][-1]
                        distance = math.sqrt((center[0] - last_pos[0])**2 + (center[1] - last_pos[1])**2)
                        
                        if distance < best_distance and distance < 100:  # max tracking distance
                            best_distance = distance
                            best_id = track_id
                
                if best_id is None:
                    # create new track
                    best_id = self.next_id
                    self.next_id += 1
                    self.tracks[best_id]['class'] = class_name
                
                # update track
                self.tracks[best_id]['positions'].append(center)
                self.tracks[best_id]['last_seen'] = frame_num
                current_tracks[best_id] = {
                    'bbox': bbox,
                    'center': center,
                    'class': class_name,
                    'confidence': obj.get('confidence', 0.0)
                }
        
        # remove old tracks
        current_frame = frame_num
        old_tracks = [tid for tid, data in self.tracks.items() 
                     if current_frame - data['last_seen'] > 30]
        for tid in old_tracks:
            del self.tracks[tid]
        
        return current_tracks
    
    def detect_field_lines(self, frame):
        """detect field lines and calculate homography matrix."""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        # detect lines using hough transform
        edges = cv2.Canny(gray, 50, 150, apertureSize=3)
        lines = cv2.HoughLinesP(edges, 1, np.pi/180, threshold=100, 
                               minLineLength=100, maxLineGap=10)
        
        if lines is not None:
            # find field corners from line intersections
            corners = self.find_field_corners(lines, frame.shape)
            if len(corners) >= 4:
                self.field_corners = corners[:4]
                self.field_homography = self.calculate_homography(corners[:4], frame.shape)
                return True
        
        return False
    
    def find_field_corners(self, lines, frame_shape):
        """find field corners from detected lines."""
        h, w = frame_shape[:2]
        corners = []
        
        # look for intersections that could be field corners
        for i in range(len(lines)):
            for j in range(i+1, len(lines)):
                x1, y1, x2, y2 = lines[i][0]
                x3, y3, x4, y4 = lines[j][0]
                
                # calculate intersection point
                intersection = self.line_intersection(x1, y1, x2, y2, x3, y3, x4, y4)
                
                if intersection:
                    x, y = intersection
                    # check if intersection is within reasonable bounds
                    if 0 < x < w and 0 < y < h:
                        corners.append((x, y))
        
        # filter and sort corners
        if corners:
            corners = self.filter_corners(corners, frame_shape)
        
        return corners
    
    def line_intersection(self, x1, y1, x2, y2, x3, y3, x4, y4):
        """calculate intersection point of two lines."""
        denom = (x1-x2)*(y3-y4) - (y1-y2)*(x3-x4)
        if abs(denom) < 1e-10:
            return None
        
        t = ((x1-x3)*(y3-y4) - (y1-y3)*(x3-x4)) / denom
        
        if 0 <= t <= 1:
            x = x1 + t*(x2-x1)
            y = y1 + t*(y2-y1)
            return (x, y)
        
        return None
    
    def filter_corners(self, corners, frame_shape):
        """filter and sort field corners."""
        h, w = frame_shape[:2]
        
        # keep only corners that are likely field corners
        filtered = []
        for corner in corners:
            x, y = corner
            # corners should be away from center and towards edges
            center_dist = math.sqrt((x - w/2)**2 + (y - h/2)**2)
            edge_dist = min(x, y, w-x, h-y)
            
            if center_dist > min(w, h) * 0.3 and edge_dist < min(w, h) * 0.2:
                filtered.append(corner)
        
        # sort corners: top-left, top-right, bottom-right, bottom-left
        if len(filtered) >= 4:
            filtered.sort(key=lambda p: (p[1], p[0]))
            top_corners = sorted(filtered[:2], key=lambda p: p[0])
            bottom_corners = sorted(filtered[2:4], key=lambda p: p[0])
            return top_corners + bottom_corners
        
        return filtered
    
    def calculate_homography(self, corners, frame_shape):
        """calculate homography matrix for field transformation."""
        h, w = frame_shape[:2]
        
        # destination points on standard pitch
        pitch_corners = np.array([
            [0, 0],           # top-left
            [self.pitch_dimensions[0], 0],  # top-right
            [self.pitch_dimensions[0], self.pitch_dimensions[1]],  # bottom-right
            [0, self.pitch_dimensions[1]]   # bottom-left
        ], dtype=np.float32)
        
        # source points from image
        src_corners = np.array(corners, dtype=np.float32)
        
        # calculate homography
        h_matrix, _ = cv2.findHomography(src_corners, pitch_corners, cv2.RANSAC, 5.0)
        
        return h_matrix
    
    def transform_to_2d(self, point, frame_num=None):
        """transform image point to 2d pitch coordinates."""
        matrix = self.homography_for_frame(self.current_frame if frame_num is None else frame_num)
        if matrix is None:
            return None
        return tuple(transform_points(matrix, point))
    
    def draw_detections(self, frame, tracks, frame_num):
        """draw all detections and tracking information on frame."""
        output_frame = frame.copy()
        
        # draw field transformation info if available
        if self.homography_for_frame(frame_num) is not None and self.field_corners and len(self.field_corners) >= 4:
            # draw field corners
            for corner in self.field_corners:
                cv2.circle(output_frame, (int(corner[0]), int(corner[1])), 5, (255, 255, 255), -1)
            
        # draw tracked objects
        for track_id, track_data in tracks.items():
            bbox = track_data['bbox']
            class_name = track_data['class']
            confidence = track_data['confidence']
            
            # get color and label for this class
            class_info = self.classes.get(class_name.split('s')[0], 
                                         {'color': (128, 128, 128), 'label': 'Unknown'})
            color = class_info['color']
            label = class_info['label']
            
            # draw bounding box
            cv2.rectangle(output_frame, (bbox[0], bbox[1]), (bbox[2], bbox[3]), color, 2)
            
            # draw label with track id
            label_text = f"{label} #{track_id} ({confidence:.2f})"
            label_size = cv2.getTextSize(label_text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)[0]
            
            # label background
            cv2.rectangle(output_frame, 
                         (bbox[0], bbox[1] - label_size[1] - 10),
                         (bbox[0] + label_size[0], bbox[1]), 
                         color, -1)
            
            # label text
            cv2.putText(output_frame, label_text, 
                       (bbox[0], bbox[1] - 5),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            
            # draw trajectory
            if track_id in self.tracks and len(self.tracks[track_id]['positions']) > 1:
                positions = list(self.tracks[track_id]['positions'])
                for i in range(len(positions) - 1):
                    cv2.line(output_frame, 
                           (int(positions[i][0]), int(positions[i][1])),
                           (int(positions[i+1][0]), int(positions[i+1][1])),
                           color, 1)
            
            # draw 2d position if homography available
            anchor = bbox_anchor(bbox, class_name)
            pos_2d = self.transform_to_2d(anchor, frame_num)
            if pos_2d:
                x_2d, y_2d = pos_2d
                pos_text = f"({x_2d:.1f}m, {y_2d:.1f}m)"
                cv2.putText(output_frame, pos_text,
                           (bbox[0], bbox[3] + 15),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
        
        # add frame info
        info_text = f"frame: {frame_num} | tracks: {len(tracks)} | field: {'calibrated' if self.homography_for_frame(frame_num) is not None else 'not calibrated'}"
        cv2.putText(output_frame, info_text, (10, 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        
        return output_frame
    
    def process_frame(self, frame, frame_num):
        """process single frame with full detection and tracking pipeline."""
        self.current_frame = frame_num
        # detect objects
        detections = self.detect_objects(frame)

        # shortcut: line intersections lack pitch identities; use measured landmarks until a keypoint model is trained.
        
        # update tracks
        tracks = self.update_tracks(detections, frame_num)
        
        # draw results
        output_frame = self.draw_detections(frame, tracks, frame_num)
        
        return output_frame, tracks
    
    def get_spatial_data(self, tracks):
        """extract spatial data from current tracks."""
        spatial_data = []
        
        for track_id, track_data in tracks.items():
            anchor = bbox_anchor(track_data['bbox'], track_data['class'])
            pos_2d = self.transform_to_2d(anchor)
            
            spatial_data.append({
                'track_id': track_id,
                'class': track_data['class'],
                'position_2d': pos_2d,
                'position_image': anchor,
                'confidence': track_data['confidence']
            })
        
        return spatial_data


def process_video(video_path, output_dir, calibration_path=None):
    """process video with enhanced detection and tracking."""
    # create output directory
    os.makedirs(output_dir, exist_ok=True)
    
    # initialize detector
    detector = EnhancedSoccerDetector(calibration_path)
    
    # open video
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError(f"could not open video: {video_path}")
    
    # get video properties
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    # setup video writer
    output_path = os.path.join(output_dir, f"enhanced_{os.path.basename(video_path)}")
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
    
    print(f"\nprocessing video: {os.path.basename(video_path)}")
    print(f"resolution: {width}x{height}, fps: {fps}, frames: {total_frames}")
    print(f"output: {output_path}\n")
    
    frame_count = 0
    all_spatial_data = []
    
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            # process frame with enhanced detection
            output_frame, tracks = detector.process_frame(frame, frame_count)
            
            # collect spatial data
            spatial_data = detector.get_spatial_data(tracks)
            all_spatial_data.extend([{
                **data, 
                'frame': frame_count,
                'timestamp': frame_count / fps
            } for data in spatial_data])
            
            # write frame
            out.write(output_frame)
            frame_count += 1
            
            # progress update
            if frame_count % 30 == 0:
                progress = (frame_count / total_frames) * 100
                print(f"progress: {frame_count}/{total_frames} frames ({progress:.1f}%)")
    
    except KeyboardInterrupt:
        print("\n\nprocessing interrupted by user.")
    except Exception as e:
        print(f"\n\nerror during processing: {e}")
        raise
    finally:
        # cleanup
        cap.release()
        out.release()
        
        # save spatial data
        if all_spatial_data:
            import pandas as pd
            df = pd.DataFrame(all_spatial_data)
            spatial_output = os.path.join(output_dir, f"spatial_data_{os.path.basename(video_path).replace('.mp4', '.csv')}")
            df.to_csv(spatial_output, index=False)
            print(f"\n+ spatial data saved to: {spatial_output}")
        
        print(f"\n+ processing complete!")
        print(f"+ processed {frame_count} frames")
        print(f"+ output saved to: {output_path}")
    
    return output_path, all_spatial_data


def main():
    """main function to run enhanced video processing."""
    try:
        # validate video path
        if not os.path.exists(VIDEO_PATH):
            raise FileNotFoundError(f"video file not found: {VIDEO_PATH}")
        
        # process video with enhanced detection
        process_video(VIDEO_PATH, OUTPUT_DIR, os.getenv("PITCH_CALIBRATION"))
        
    except Exception as e:
        print(f"error: {e}")
        raise


if __name__ == "__main__":
    main()
