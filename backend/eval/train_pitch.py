"""Time a small local pose fit. Run from backend: python -m eval.train_pitch --epochs 1"""
import argparse
from time import perf_counter

from ultralytics import YOLO

from eval.gsr_pitch_labels import OUT
import vision


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=1)
    args = ap.parse_args()
    if args.epochs < 1:
        ap.error("--epochs must be positive")
    if not (OUT / "data.yaml").is_file():
        ap.error("Run python -m eval.gsr_pitch_labels first")
    # Local COCO weights initialize the backbone. Ultralytics builds the 32-point head from data.yaml.
    model = YOLO("yolov8s-pose.yaml").load(vision.ROOT / "yolov8s.pt")
    start = perf_counter()
    model.train(data=str(OUT / "data.yaml"), epochs=args.epochs, imgsz=640, batch=2, workers=0,
                device=0, amp=False, fliplr=0, flipud=0, mosaic=0, plots=False, cache=False,
                project=str(vision.ROOT / "runs/pose"), name="gsr_pitch_s", seed=42)
    print(f"Training and validation took {perf_counter() - start:.1f} seconds")
    print(f"Score with python eval/evaluate.py --split valid --parts pitch --pitch-weights "
          f'"{model.trainer.best}"')


if __name__ == "__main__":
    main()
