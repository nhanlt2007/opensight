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
    cv2.setNumThreads(1)
    det = WorldDetector(threads=2)
    depth = MetricDepth()
    if args.group == "accident":
        selection(args.metadata)
        labels = {Path(r["path"]).name: r for r in rows(args.metadata / "metadata-real.csv")}
        plan = rows(ROOT / "manifest.csv")
    else:
        root = ROOT.parent / "v21" if args.group == "prior" else ROOT
        plan = rows(root / "carmel.csv")
    with args.output.open("w") as f:
        writer = None
        for item in plan[args.index :: args.count]:
            for policy, version in (("arc", "v21"), ("consensus", "v22")):
                if args.group == "accident":
                    path = args.folder / item["name"]
                    if hashlib.sha256(path.read_bytes()).hexdigest() != item["sha256"]:
                        raise ValueError(path)
                    label = labels[path.name]
                    if label["type"] != item["type"]:
                        raise ValueError(path)
                    result = replay(
                        path,
                        det,
                        depth,
                        label,
                        False,
                        None,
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
    p.add_argument("group", choices=("carmel", "prior", "accident"))
    p.add_argument("folder", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--metadata", type=Path)
    p.add_argument("--count", type=int, default=1)
    p.add_argument("--index", type=int, default=0)
    a = p.parse_args()
    if not 0 <= a.index < a.count or (a.group == "accident" and not a.metadata):
        p.error("Invalid shard or missing ACCIDENT metadata directory")
    evaluate(a)
