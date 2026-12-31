"""Paired evaluation on raw Carmel frames and additional accident clips."""

import argparse
import csv
import hashlib
from pathlib import Path

import cv2
from opensight.bev_3d import MetricDepth
from opensight.realtime import WorldDetector

from .accident_data import selection
from .anticipation_eval import windows
from .pair_eval import replay
from .pair_report import rows

ROOT = Path(__file__).parent / "v22"


def evaluate(args):
    current = ROOT.parent / "v23" if args.v23 else ROOT
    policies = (
        (("consensus", "v22"), ("sustained", "v23"))
        if args.v23
        else (("arc", "v21"), ("consensus", "v22"))
    )
    control = args.group == "single"
    cv2.setNumThreads(1)
    det = WorldDetector(threads=2)
    depth = MetricDepth()
    if args.group in ("accident", "single"):
        selection(args.metadata)
        labels = {Path(r["path"]).name: r for r in rows(args.metadata / "metadata-real.csv")}
        plan = rows((current if control else ROOT) / "manifest.csv")
    else:
        root = ROOT.parent / "v21" if args.group == "prior" else current
        plan = rows(root / "carmel.csv")
    with args.output.open("w") as f:
        writer = None
        for item in plan[args.index :: args.count]:
            for policy, version in policies:
                if args.group in ("accident", "single"):
                    path = args.folder / item["name"]
                    if hashlib.sha256(path.read_bytes()).hexdigest() != item["sha256"]:
                        raise ValueError(path)
                    label = labels[path.name]
                    if label["type"] != item["type"] or (
                        control and float(label["accident_time"]) < 5
                    ):
                        raise ValueError(path)
                    result = replay(
                        path,
                        det,
                        depth,
                        None if control else label,
                        control,
                        None,
                        control_duration=3,
                        visibility=True,
                        final=True,
                        protect_pairs=True,
                        joint=True,
                        view_aware=True,
                        bridge=True,
                        attribution=True,
                        circulation=True,
                        **{policy: True},
                    )
                    record = {
                        "name": path.name,
                        **{
                            key: result[key]
                            for key in (
                                "frames",
                                "type",
                                "impact_s",
                                "guarded_events",
                                "guarded_window",
                                "guarded_hit",
                                "guarded_lead",
                            )
                        },
                    }
                else:
                    record = windows(args.folder, item, det, depth, {policy: True})
                    record.pop("verified", None)
                row = {"version": version, **record}
                if writer is None:
                    writer = csv.DictWriter(f, fieldnames=list(row), lineterminator="\n")
                    writer.writeheader()
                writer.writerow(row)
                f.flush()
                print(item["name"], version, record["frames"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("group", choices=("carmel", "prior", "accident", "single"))
    p.add_argument("folder", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--metadata", type=Path)
    p.add_argument("--count", type=int, default=1)
    p.add_argument("--index", type=int, default=0)
    p.add_argument("--v23", action="store_true")
    a = p.parse_args()
    if (a.group == "single" and not a.v23) or (a.group == "prior" and a.v23):
        p.error("Use single only with --v23 and prior only without --v23")
    if not 0 <= a.index < a.count or (a.group in ("accident", "single") and not a.metadata):
        p.error("Invalid shard or missing ACCIDENT metadata directory")
    evaluate(a)
