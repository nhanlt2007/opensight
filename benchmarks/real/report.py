"""Audit the public v0.5 ledgers and summarize paired operating points."""

import csv
from math import sqrt
from pathlib import Path
from statistics import mean

from opensight.conflict import LEVELS

ROOT = Path(__file__).parent


def read(name):
    with (ROOT / name).open() as f:
        return list(csv.DictReader(f))


def interval(hits, total):
    """Wilson score interval for independent clips, descriptive for correlated footage."""
    if not 0 <= hits <= total or total < 1:
        raise ValueError("Invalid counts")
    z = 1.95996398454
    p = hits / total
    a = p + z * z / (2 * total)
    b = z * sqrt((p * (1 - p) + z * z / (4 * total)) / total)
    d = 1 + z * z / total
    return max(0.0, (a - b) / d), min(1.0, (a + b) / d)


def percent(hits, n):
    lo, hi = interval(hits, n)
    return f"{hits}/{n} ({hits / n:.2%}, Wilson {lo:.2%} to {hi:.2%})"


def main():
    original, transfer, normal = map(read, ["metric_crashes.csv", "transfer.csv", "normal.csv"])
    rows = original + transfer
    if (len(original), len(transfer), len(normal)) != (48, 64, 66):
        raise ValueError("Incomplete evaluation")
    if len({r["clip"] for r in rows + normal}) != 178:
        raise ValueError("Duplicate evaluation clip")
    for r in rows:
        for policy in LEVELS:
            lead = float(r[policy + "_lead"] or 0)
            hit = int(r[policy + "_hit"])
            if not (hit == int(0 < lead <= 1.5) and hit <= int(r[policy + "_timed"])):
                raise ValueError(r["clip"])
    for policy in LEVELS:
        print(policy)

        def count(group, field, policy=policy):
            return sum(int(r[policy + "_" + field]) for r in group)

        for group in (original, transfer, rows):
            print(
                "Localized",
                percent(count(group, "hit"), len(group)),
                "early controls",
                percent(count(group, "early"), len(group)),
                "lead >=500ms",
                sum(float(r[policy + "_lead"] or 0) >= 0.5 for r in group),
            )
        print(
            "Negative clips with a warning",
            percent(sum(int(r[policy + "_frames"]) > 0 for r in normal), len(normal)),
        )
        for field in ("windows", "frames"):
            warned = count(normal, field)
            n = sum(int(r[field]) for r in normal)
            print("Negative", field, f"{warned}/{n} ({warned / n:.2%})")
    before, after = read("v04_paths.csv"), read("metric_paths.csv")

    def keys(group):
        return [(r["scene"], r["identity"], r["frame"], r["ade"], r["fde"]) for r in group]

    if keys(before) != keys(after) or len(after) != 353:
        raise ValueError("Path identity or forecast changed")
    for group in (before, after):
        print(
            "Paths",
            percent(sum(int(r["covered"]) for r in group), len(group)),
            "mean end radius",
            round(mean(float(r["radius"]) for r in group), 3),
        )


if __name__ == "__main__":
    main()
