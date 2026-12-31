"""Paired replay on new Carmel controls and a separate prior-camera regression."""

import argparse
import csv
import json
from pathlib import Path

import cv2
from opensight.alerts import COLLISION
from opensight.bev_3d import MetricDepth
from opensight.metric import MetricSession
from opensight.realtime import WorldDetector
from opensight.sustained import Sustained

from .anticipation_eval import windows
from .pair_report import rows
from .selective_eval import carmel

ROOT = Path(__file__).parent


class Paired:
    """Share only the identical vision pass. Keep separate pair histories."""

    def __init__(self, current):
        self.current = current
        self.old = Sustained()
        self.before = None

    def step(self, ts, d, alerts, threshold, reset=False):
        self.before = self.old.step(ts, dict(d), list(alerts), threshold, reset)
        return self.current.step(ts, d, alerts, threshold, reset)


def compare(folder, item, detector, depth):
    session = MetricSession(10, detector, depth, persistence=True)
    pair = Paired(session.recovery)
    session.recovery = pair
    logs = {"v23": [], "v24": []}
    try:
        for n, (ms, image) in enumerate(carmel(folder / item["name"], item), 1):
            pair.before = None
            report = session.step(image, ms / 1000)[0]
            current = report["alerts"]
            prior = pair.before if pair.before is not None else current
            for version, events in (("v23", prior), ("v24", current)):
                for event in events:
                    if event["kind"] == COLLISION:
                        logs[version].append(
                            [ms, event.get("image_ids", ()), event.get("bridged_ids", ())]
                        )
    finally:
        session.close()
    return [
        {
            "version": version,
            "name": item["name"],
            "frames": n,
            "last_ms": ms,
            "alerts": json.dumps(events, separators=(",", ":")),
        }
        for version, events in logs.items()
    ]


def run(args):
    cv2.setNumThreads(1)
    detector = WorldDetector(threads=2)
    depth = MetricDepth()
    version = "v23" if args.prior else "v24"
    selected = [r for r in rows(ROOT / version / "carmel.csv") if r["label"] == "0"]
    with args.output.open("w") as f:
        writer = csv.DictWriter(
            f, fieldnames=["version", "name", "frames", "last_ms", "alerts"], lineterminator="\n"
        )
        writer.writeheader()
        for item in selected[args.index :: args.count]:
            if args.prior:
                records = [
                    {
                        "version": "v24",
                        **windows(args.folder, item, detector, depth, {"persistence": True}),
                    }
                ]
            else:
                records = compare(args.folder, item, detector, depth)
                if args.verify:
                    for record, mode in zip(records, ("sustained", "persistence"), strict=True):
                        actual = windows(args.folder, item, detector, depth, {mode: True})
                        if actual != {k: v for k, v in record.items() if k != "version"}:
                            raise ValueError((item["name"], mode))
            writer.writerows(records)
            f.flush()
            print(item["name"], len(records), records[0]["frames"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--verify", action="store_true", help="Cross-check against two separate full sessions"
    )
    parser.add_argument("--prior", action="store_true")
    parser.add_argument("--index", type=int, default=0)
    parser.add_argument("--count", type=int, default=1)
    a = parser.parse_args()
    if not 0 <= a.index < a.count:
        parser.error("Invalid shard")
    run(a)
