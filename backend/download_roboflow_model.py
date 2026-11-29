from roboflow import Roboflow
import os

api_key = os.getenv("ROBOFLOW_API_KEY")
if not api_key:
    raise RuntimeError("set ROBOFLOW_API_KEY before downloading the dataset")
rf = Roboflow(api_key=api_key)

# Download RoboFlow soccer dataset for training custom YOLO model

# Download the football-players-detection dataset
project = rf.workspace("roboflow-jvuqo").project("football-players-detection-3zvbc")

# Download dataset in YOLO format
dataset = project.version(3).download("yolov8")

print("Dataset downloaded successfully!")
print(f"Dataset location: {dataset.location}")
