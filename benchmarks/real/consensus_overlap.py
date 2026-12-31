"""Compare both policies on the 12 high-overlap UA-DETRAC windows for a selected release."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

from .episodes_eval import Episodes
from .pair_report import rows
from .temporal_eval import MetricDepth, WorldDetector, camera, cv2

ROOT = Path(__file__).parent / "v22"


def fingerprint(path, first=1251):
    digest = hashlib.sha256((path / "annotations.csv").read_bytes())
    for i in range(first, first + 125):
        digest.update((path / f"img{i:05d}.jpg").read_bytes())
    return digest.hexdigest()


def run(folder, output, earlier=False, *, v23=False, v24=False):
    first = 751 if earlier else 1526 if v24 else 1401 if v23 else 1251
    root = (
        ROOT.parent / "v20"
        if earlier
        else ROOT.parent / "v24"
        if v24
        else ROOT.parent / "v23"
        if v23
        else ROOT
    )
    policies = (
        (("sustained", "v23"), ("persistence", "v24"))
        if v24
        else (("consensus", "v22"), ("sustained", "v23"))
        if v23
        else (("arc", "v21"), ("consensus", "v22"))
    )
    cv2.setNumThreads(1)
    det = WorldDetector(threads=2)
    depth = MetricDepth()
    with output.open("w") as f:
        writer = csv.writer(f, lineterminator="\n")
        keys = ("truth", "matched", "pairs", "both", "stable", "switches", "alarms")
        writer.writerow(["name", "version", "sha256", *keys, "episodes"])
        for item in rows(root / "later.csv"):
            path = folder / item["name"]
            if fingerprint(path, first) != item["sha256"]:
                raise ValueError(path)
            for policy, version in policies:
                trace = Episodes()
                records = list(camera(path, det, depth, {policy: True}, first, observe=trace))
                if len(records) != 125 or records[-1]["sha256"] != item["sha256"]:
                    raise ValueError(path)
                totals = [sum(r[key] for r in records) for key in keys]
                if totals[2] != int(item["pairs"]):
                    raise ValueError("Reference overlap count changed")
                writer.writerow(
                    [
                        path.name,
                        version,
                        item["sha256"],
                        *totals,
                        json.dumps(trace.complete, separators=(",", ":")),
                    ]
                )
                f.flush()
                print(path.name, version, totals, len(trace.complete), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--earlier", action="store_true")
    versions = p.add_mutually_exclusive_group()
    versions.add_argument("--v24", action="store_true")
    versions.add_argument("--v23", action="store_true")
    args = p.parse_args()
    run(args.folder, args.output, args.earlier, v23=args.v23, v24=args.v24)
