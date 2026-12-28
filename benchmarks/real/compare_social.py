"""Read paired run folders. All percentages and rates are represented as exact fractions."""

import argparse
import csv
import json
from fractions import Fraction
from pathlib import Path
from statistics import median


def load(root):
    rows = {}
    for name, size in (("original", 48), ("transfer", 64), ("normal", 66)):
        with (root / (name + ".csv")).open() as stream:
            data = list(csv.DictReader(stream))
        if len(data) != size or len({r["clip"] for r in data}) != size:
            raise ValueError(f"Invalid {name} cohort")
        rows[name] = data
    if len({r["clip"] for group in rows.values() for r in group}) != 178:
        raise ValueError("Cohorts must not overlap")
    if [sum(int(r["frames"]) for r in rows[key]) for key in rows] != [10236, 11241, 26219]:
        raise ValueError("Incomplete replay")
    for policy in ("guarded", "review", "without_pairs"):
        if policy == "without_pairs" and "without_pairs_hit" not in rows["original"][0]:
            continue
        for r in rows["original"] + rows["transfer"]:
            lead = float(r[policy + "_lead"] or 0)
            hit = int(r[policy + "_hit"])
            if hit != int(0 < lead <= 1.5) or hit > int(r[policy + "_timed"]):
                raise ValueError(f"Inconsistent lead time for {r['clip']}")
        for r in rows["normal"]:
            if not 0 <= int(r[policy + "_frames"]) <= int(r["frames"]):
                raise ValueError(f"Invalid frame count for {r['clip']}")
    return rows


def compare(before, after):
    baseline, candidate = load(before), load(after)
    for name, group in baseline.items():
        if [(r["clip"], r["frames"]) for r in group] != [
            (r["clip"], r["frames"]) for r in candidate[name]
        ]:
            raise ValueError("Clip identity or length changed")
    for policy in ("guarded", "review"):
        for name in ("original", "transfer", "all", "normal"):
            outputs = []
            for rows in baseline, candidate:
                group = rows["original"] + rows["transfer"] if name == "all" else rows[name]
                if name == "normal":
                    hits = sum(int(r[policy + "_frames"]) > 0 for r in group)
                else:
                    hits = sum(int(r[policy + "_hit"]) for r in group)
                outputs.append(f"{hits}/{len(group)}")
            print(policy, name, *outputs)
    for policy in ("guarded", "review", "without_pairs"):
        crashes = candidate["original"] + candidate["transfer"]
        normal = candidate["normal"]
        hits = sum(int(r[policy + "_hit"]) for r in crashes)
        false = sum(int(r[policy + "_frames"]) > 0 for r in normal)
        print(
            policy,
            "after",
            f"localized {hits}/112",
            f"false {false}/66",
            "lead >= 0.5 s",
            sum(float(r[policy + "_lead"] or 0) >= 0.5 for r in crashes),
        )
    for tracker in ("legacy", "metric50", "metric"):
        for root in before, after:
            samples = json.loads((root / (tracker + ".json")).read_text())
            if len(samples) != 3 or any(len(r) != 600 or min(r) <= 0 for r in samples):
                raise ValueError("Expected three sets of 600 timings in ns")
            total = median([sum(r) for r in samples])
            print(
                tracker, root.name, "FPS", Fraction(600_000_000_000, total), "median run ns", total
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("before", type=Path)
    parser.add_argument("after", type=Path)
    args = parser.parse_args()
    compare(args.before, args.after)
