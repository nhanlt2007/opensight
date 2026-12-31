"""Paired, causal 0.12 / 0.13 replay. Only the scorer sees annotations."""

import argparse
import csv
import hashlib
from pathlib import Path

import cv2
from opensight.bev_3d import MetricDepth
from opensight.realtime import WorldDetector

from .accident_data import selection
from .occlusion_eval import Trace
from .pair_eval import replay
from .pair_report import rows

ROOT = Path(__file__).parent / "v13"


def run(args):
    selection(args.metadata)
    root = ROOT
    plans = rows(root / "manifest.csv")
    anchors = {a["clip"]: a for a in rows(root / "anchors.csv")}
    labels = {Path(a["path"]).name: a for a in rows(args.metadata / "metadata-real.csv")}
    cv2.setNumThreads(1)
    detector = WorldDetector(threads=2)
    depth = MetricDepth()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    part = args.output.with_suffix(".part")
    with part.open("w") as f:
        for idx, item in enumerate(plans[args.index :: args.count]):
            path = args.media / "unseen" / item["name"]
            if hashlib.sha256(path.read_bytes()).hexdigest() != item["sha256"]:
                raise ValueError(path)
            label = labels[path.name]
            control = item["group"] == "control"
            if control and (label["type"] != "single" or float(label["accident_time"]) < 5):
                raise ValueError(path)
            mark = anchors.get(path.stem)
            trace = Trace(mark)
            result = replay(
                path,
                detector,
                depth,
                None if control else label,
                control,
                mark,
                visibility=True,
                final=True,
                protect_pairs=True,
                joint=True,
                view_aware=True,
                bridge=True,
                attribution=True,
                circulation=not args.v12,
                recovery=args.v14,
                temporal=args.v15,
                advance=args.v16,
                selective=args.v17,
                junction=args.v18,
                anticipate=args.v19,
                converge=args.v20,
                arc=args.v21,
                control_duration=3,
                observe=trace,
            )
            record = {
                "clip": path.stem,
                "group": item["group"],
                **result,
                **trace.audit(result, label),
            }
            if not idx:
                writer = csv.DictWriter(f, fieldnames=list(record), lineterminator="\n")
                writer.writeheader()
            writer.writerow(record)
            f.flush()
            print(idx + 1, path.stem, result["frames"], flush=True)
    part.replace(args.output)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ["metadata", "media", "output"]:
        p.add_argument(key, type=Path)
    versions = p.add_mutually_exclusive_group()
    versions.add_argument("--v12", action="store_true")
    versions.add_argument("--v14", action="store_true")
    versions.add_argument("--v21", action="store_true")
    versions.add_argument("--v20", action="store_true")
    versions.add_argument("--v19", action="store_true")
    versions.add_argument("--v18", action="store_true")
    versions.add_argument("--v17", action="store_true")
    versions.add_argument("--v16", action="store_true")
    versions.add_argument("--v15", action="store_true")
    p.add_argument("--index", type=int, default=0)
    p.add_argument("--count", type=int, default=1)
    args = p.parse_args()
    if not 0 <= args.index < args.count:
        p.error("Require 0 <= index < count")
    run(args)
