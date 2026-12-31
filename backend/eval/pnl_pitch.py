"""Benchmark PnLCalib with python -m eval.pnl_pitch
See docs/SETUP.md for the pinned revision and weights
"""

import argparse
import json
import subprocess
from collections import Counter
from hashlib import file_digest
from time import perf_counter

from eval import evaluate
from pitch_lines import snap_to_lines
from pnl_calibration import SOURCE, WEIGHTS, load_calibrator


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--stride", type=int, default=1, help="run the camera model every N frames and score every frame"
    )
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
    steps = {"reuse_camera": [], "follow_camera": [], "follow_and_snap": []}
    for seq in seqs:
        frames = evaluate.load_seq(split, seq)

        def infer(path):
            nonlocal calibrate
            if calibrate is None:
                calibrate = load_calibrator()
            start = perf_counter()
            h, error = calibrate(evaluate.read(path))
            return h, error, perf_counter() - start

        cache_key = f"pnl_sv_refined_v1_{rev[:12]}_{hashes[0][:12]}_{hashes[1][:12]}_{seq}"
        matrices, skipped, elapsed, snapped = [None] * len(frames), Counter(), 0.0, 0
        measured = [None] * len(frames)
        for i in range(0, len(frames), stride):
            path = frames[i][0]
            h, error, secs = evaluate.cached(f"{cache_key}_{path.stem}", lambda: infer(path), WEIGHTS[0])
            measured[i] = h
            if h is not None:
                matrices[i] = snap_to_lines(h, evaluate.read(path))
                snapped += matrices[i] is not h
            elapsed += secs
            if error:
                skipped[error] += 1
            if (i // stride + 1) % 25 == 0:
                print(f"{seq} frame {i + 1}/{len(frames)}, {elapsed:.1f}s inference", flush=True)
        motions = evaluate.motions_for(split, seq, frames)
        sequences.append((frames, matrices, motions))
        steps["reuse_camera"].append((frames, measured, [None] * len(frames)))
        steps["follow_camera"].append((frames, measured, motions))
        steps["follow_and_snap"].append(sequences[-1])
        clips[seq] = {
            "numeric_exceptions": dict(skipped),
            "frames": len(frames),
            "inferences": len(range(0, len(frames), stride)),
            "snapped": snapped,
            "inference_seconds": round(elapsed, 2),
            "steps": {k: evaluate.score_pitch([v[-1]], evaluate.vision.HOLD_FRAMES) for k, v in steps.items()},
        }
        print(seq, clips[seq], flush=True)
    return {
        "split": split,
        "stride": stride,
        "revision": rev,
        "weight_sha256": hashes,
        "clips": clips,
        "steps": {k: evaluate.score_pitch(v, evaluate.vision.HOLD_FRAMES) for k, v in steps.items()},
        "no_hold": evaluate.score_pitch(sequences, 0),
        "hold_0.5s": evaluate.score_pitch(sequences, evaluate.vision.HOLD_FRAMES),
    }


if __name__ == "__main__":
    main()
