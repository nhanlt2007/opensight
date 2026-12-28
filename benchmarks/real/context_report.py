"""Audit the v0.6 replay without downloading any videos or importing the ML stack."""

import argparse
import csv
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).parent / "v06"
SIZE = {
    "old": 112,
    "normal": 66,
    "fresh": 64,
    "control": 48,
    "elevated": 18,
    "highway": 62,
    "external": 33,
}
POLICIES = ("guarded", "context", "review")


def read(path):
    with path.open(encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def validate(root):
    manifest = read(ROOT / "manifest.csv")
    names = {k: [Path(r["name"]).stem for r in manifest if r["group"] == k] for k in SIZE}
    if Counter(r["group"] for r in manifest) != Counter(dict(SIZE, hard=64)):
        raise ValueError("Unexpected cohort sizes")
    if len({r["sha256"] for r in manifest}) != len(manifest):
        raise ValueError("Duplicate media digest")
    new_sources = {name[:11] for k in ("fresh", "control") for name in names[k]}
    if len(new_sources) != 112 or new_sources.intersection(n[:11] for n in names["old"]):
        raise ValueError("ACCIDENT sources overlap")
    baseline = ROOT.parent / "social" / "after"
    data = {}
    for key, n in SIZE.items():
        rows = read(root / (key + ".csv"))
        if len(rows) != n or [r["clip"] for r in rows] != names[key]:
            raise ValueError(f"Missing or reordered {key} clips")
        positive = key in ("old", "fresh")
        for row in rows:
            frames = int(row["frames"])
            if frames <= 0 or (
                not positive and key != "control" and abs(frames - int(row["declared_frames"])) > 2
            ):
                raise ValueError(row["clip"])
            for policy in POLICIES:
                hit = int(row[policy + "_hit"])
                count = int(row[policy + "_events"])
                lead = float(row[policy + "_lead"] or 0)
                if (
                    count < 0
                    or (hit and not count)
                    or hit != int(0 < lead <= 1.5 if positive else count > 0)
                ):
                    raise ValueError(f"Invalid {policy} decision for {row['clip']}")
        data[key] = rows
    for key, files in (("old", ["original", "transfer"]), ("normal", ["normal"])):
        records = [row for group in files for row in read(baseline / (group + ".csv"))]
        for a, b in zip(records, data[key], strict=True):
            if (a["clip"], a["frames"]) != (b["clip"], b["frames"]):
                raise ValueError("Baseline clip mismatch")
            for old, new in [("guarded", "guarded"), ("review", "review")]:
                if a[old + "_events"] != b[new + "_events"] or (
                    key == "old" and a[old + "_hit"] != b[new + "_hit"]
                ):
                    raise ValueError(f"Decision mismatch on {a['clip']}")
    misses = read(ROOT / "misses.csv")
    expected = {r["clip"] for r in data["old"] if r["guarded_hit"] == "0"}
    if len(misses) != 91 or expected != {r["clip"] for r in misses}:
        raise ValueError("Miss audit does not cover all prior failures")
    if Counter(r["type"] for r in data["fresh"]) != {
        k: 16 for k in ("head-on", "rear-end", "sideswipe", "t-bone")
    }:
        raise ValueError("Unbalanced holdout")
    return data, misses


def count(rows, k):
    return sum(int(r[k]) for r in rows)


def main(root):
    data, misses = validate(root)
    print("cohort frames guarded context review")
    for key, rows in data.items():
        print(
            key,
            count(rows, "frames"),
            *(f"{count(rows, p + '_hit')}/{len(rows)}" for p in POLICIES),
        )
    for key in ("old", "fresh"):
        rows = data[key]
        print(key, "early alerts outside window", *[count(rows, p + "_early") for p in POLICIES])
        print(
            key,
            "lead >= 0.5 s",
            *[sum(float(r[p + "_lead"] or 0) >= 0.5 for r in rows) for p in POLICIES],
        )
        print(
            key,
            "gained / lost",
            sum(r["context_hit"] > r["guarded_hit"] for r in rows),
            sum(r["context_hit"] < r["guarded_hit"] for r in rows),
        )
        for kind in sorted({r["type"] for r in rows}):
            sel = [r for r in rows if r["type"] == kind]
            print(kind, len(sel), *[count(sel, p + "_hit") for p in POLICIES])
    recovered = {r["clip"] for r in data["old"] if r["context_hit"] == "1"}
    print("Prior misses, recovered")
    for reason, total in Counter(r["reason"] for r in misses).most_common():
        print(reason, total, sum(r["reason"] == reason and r["clip"] in recovered for r in misses))
    print("All video frame counts", sum(count(rows, "frames") for rows in data.values()))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", nargs="?", type=Path, default=ROOT)
    main(p.parse_args().root)
