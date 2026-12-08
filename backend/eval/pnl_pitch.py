"""Benchmark the official PnLCalib single-view models. Run from backend: python -m eval.pnl_pitch

Local checkout: models/PnLCalib at 42088864170f75ea02e76d20e9a9a1db59edb3e3.
Place the v1.0.0 SV_kp and SV_lines release files in models/. See docs/PROGRESS.md for sources.
"""
import argparse
from collections import Counter
from hashlib import file_digest
import json
import subprocess
from time import perf_counter

import cv2

from eval import evaluate
from pnl_calibration import SOURCE, WEIGHTS, load_calibrator


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stride", type=int, default=1, help="run the camera model every N frames and score every frame")
    stride = parser.parse_args().stride
    if stride < 1:
        parser.error("--stride must be positive")
    result = benchmark("valid", evaluate.VALID, stride)
    print(json.dumps(result, indent=2))
    suffix = "" if stride == 1 else f"_stride{stride}"
    (evaluate.ROOT / f"analysis/pnl_pitch_valid{suffix}.json").write_text(json.dumps(result, indent=2) + "\n")


def benchmark(split, seqs, stride):
    calibrate = None
    rev = subprocess.check_output(["git", "-C", str(SOURCE), "rev-parse", "HEAD"], text=True).strip()
    hashes = []
    for weights in WEIGHTS:
        with weights.open("rb") as f:
            hashes.append(file_digest(f, "sha256").hexdigest())
    sequences, clips = [], {}
    for seq in seqs:
        frames = evaluate.load_seq(split, seq)

        def infer(path):
            nonlocal calibrate
            if calibrate is None:
                calibrate = load_calibrator()
            start = perf_counter()
            image = cv2.imread(str(path))
            if image is None:
                raise ValueError(f"Unreadable frame: {path}")
            h, error = calibrate(image)
            return h, error, perf_counter() - start

        cache_key = f"pnl_sv_refined_v1_{rev[:12]}_{hashes[0][:12]}_{hashes[1][:12]}_{seq}"
        matrices, skipped, elapsed = [None] * len(frames), Counter(), 0.0
        for i in range(0, len(frames), stride):
            path = frames[i][0]
            h, error, secs = evaluate.cached(f"{cache_key}_{path.stem}", lambda: infer(path), WEIGHTS[0])
            matrices[i] = h
            elapsed += secs
            if error:
                skipped[error] += 1
            if (i // stride + 1) % 25 == 0:
                print(f"{seq} frame {i + 1}/{len(frames)}, {elapsed:.1f}s inference", flush=True)
        sequences.append((frames, matrices))
        clips[seq] = {"numeric_exceptions": dict(skipped), "frames": len(frames),
                      "inferences": len(range(0, len(frames), stride)), "inference_seconds": round(elapsed, 2),
                      "with_hold": evaluate.score_pitch([sequences[-1]], evaluate.vision.HOLD_FRAMES)}
        print(seq, clips[seq], flush=True)
    return {"split": split, "stride": stride, "revision": rev, "weight_sha256": hashes, "clips": clips,
            "no_hold": evaluate.score_pitch(sequences, 0),
            "hold_0.5s": evaluate.score_pitch(sequences, evaluate.vision.HOLD_FRAMES)}


if __name__ == "__main__":
    main()
