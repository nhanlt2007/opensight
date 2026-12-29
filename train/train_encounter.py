"""Train the v0.10 motion and scene classifier on disjoint earlier releases."""

import argparse
import json
from pathlib import Path

from train.train_approach import extract, fit

PLAN = Path(__file__).resolve().parents[1] / "benchmarks/real/v10/fit.csv"

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--data", type=Path)
    args = parser.parse_args()
    if args.data:
        roots = {
            k: args.data / d
            for k, d in [
                ("base", "accident"),
                ("v06", "v06"),
                ("v07", "first"),
                ("v07/final", "final"),
                ("v08", "v08"),
            ]
        }
        extract(roots, args.cache, plan=PLAN, scene_context=True)
    model = fit(args.cache, PLAN)
    args.output.write_text(json.dumps(model, separators=(",", ":")) + "\n")
