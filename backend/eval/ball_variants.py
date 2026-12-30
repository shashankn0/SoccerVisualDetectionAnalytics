"""Compare ball confidence, jump limits, and gap filling on cached validation detections"""

import json

import vision
from eval import evaluate


def main():
    models = vision.load_models()
    clips, player, both = {}, {}, {}
    for seq in evaluate.VALID:
        frames, dedicated, candidates = evaluate.ball_sources("valid", seq, models)
        clips[seq] = frames, dedicated
        player[seq] = frames, candidates
        both[seq] = frames, [a + b for a, b in zip(dedicated, candidates, strict=True)]
    # Change one setting at a time from the 0.3 / 60 px / 10-frame baseline
    variants = {"baseline": (0.3, 60, 10)}
    for conf in (0.1, 0.15, 0.2, 0.4):
        variants[f"confidence_{conf}"] = (conf, 60, 10)
    for jump in (20, 40, 100):
        variants[f"jump_{jump}"] = (0.3, jump, 10)
    for gap in (0, 2, 5):
        variants[f"gap_{gap}"] = (0.3, 60, gap)
    for gap in (2, 5, 10):
        variants[f"combined_gap_{gap}"] = (0.4, 40, gap)
    variants.update({"player_gate_40": (0.3, 40, 10), "both_gate_40": (0.3, 40, 10)})
    results = {}
    for name, params in variants.items():
        data_by_clip = {"player_gate_40": player, "both_gate_40": both}.get(name, clips)
        pooled = evaluate.score_ball(data_by_clip.values(), *params)
        by_clip = {s: evaluate.score_ball([data], *params) for s, data in data_by_clip.items()}
        results[name] = {
            "confidence": params[0],
            "max_jump": params[1],
            "max_gap": params[2],
            "pooled": pooled,
            "clips": by_clip,
        }
        print(name, pooled["tracked"], pooled["estimated_positions"], flush=True)
    (vision.ROOT / "analysis/ball_variants_valid.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
