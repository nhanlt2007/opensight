"""Paired, causal 0.10 / 0.11 replay. Only the scorer sees annotations."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import cv2
from opensight.bev_3d import MetricDepth
from opensight.realtime import WorldDetector

from .accident_data import selection
from .pair_eval import replay
from .pair_report import rows

ROOT = Path(__file__).parent / "v11"


class Trace:
    def __init__(self, anchor):
        self.anchor = anchor
        self.boxes = {}
        self.early = {}
        self.alarms = []
        self.bridged = []

    def __call__(self, n, ts, report):
        if not self.anchor:
            return
        tracks = report["image_tracks"]
        if n == int(self.anchor["frame"]):
            self.boxes = {t["id"]: t["box"] for t in tracks}
            self.bridged = [t["id"] for t in tracks if t.get("bridged")]
        if str(n) == self.anchor.get("earlier_frame"):
            self.early = {t["id"]: t["box"] for t in tracks}
        for a in report["alerts"]:
            if a.get("source") == "image_pair":
                self.alarms.append(
                    (ts, a["evidence"], a["image_ids"], a["point"], a.get("bridged_ids", ()))
                )

    def audit(self, row, label):
        def dump(x):
            return json.dumps(x, allow_nan=False, separators=(",", ":"))

        region = [float(label[k]) for k in ("x1", "y1", "x2", "y2")]
        active = [a for a in self.alarms if 0 < row["impact_s"] - a[0] <= 1.5]
        return {
            "region": dump(region),
            "boxes": dump(self.boxes),
            "early": dump(self.early),
            "bridged": dump(self.bridged),
            "alarms": dump(active),
        }


def run(args):
    selection(args.metadata)
    plans = rows(ROOT / "manifest.csv")
    anchors = {a["clip"]: a for a in rows(ROOT / "anchors.csv")}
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
            control = item["group"] != "fresh"
            if control and (label["type"] != "single" or float(label["accident_time"]) < 6):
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
                bridge=not args.v10,
                control_duration=4,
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
    p.add_argument("--v10", action="store_true")
    p.add_argument("--index", type=int, default=0)
    p.add_argument("--count", type=int, default=1)
    args = p.parse_args()
    if not 0 <= args.index < args.count:
        p.error("Require 0 <= index < count")
    run(args)
