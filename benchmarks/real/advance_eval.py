"""File-level tests on TAD video labels, without using labels inside inference."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import cv2
from opensight.alerts import COLLISION
from opensight.bev_3d import MetricDepth
from opensight.confirmation import PairConfirmation
from opensight.metric import MetricSession
from opensight.reader import FileReader
from opensight.realtime import WorldDetector

from .pair_report import rows

ROOT = Path(__file__).parent / "v16"


def evaluate(path, item, det, depth, options):
    if hashlib.sha256(path.read_bytes()).hexdigest() != item["sha256"]:
        raise ValueError(path)
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise ValueError(path)
    reader = FileReader(cap, width=1280, prefetch=True)
    session = MetricSession(cap.get(5), det, depth, parallel_depth=True, **options)
    n = 0
    verified = []
    events = []
    confirmed = []
    gate = PairConfirmation()
    try:
        while True:
            ts, im = reader.read()
            if im is None:
                break
            report = session.step(im, ts)[0]
            for a in report["alerts"]:
                if a["kind"] == COLLISION:
                    if a.get("alert_grade") == "verified":
                        verified.append(n)
                    events.append([n, ts, a["source"], list(a.get("image_ids", ())), a["point"]])
            gate.apply(report)
            if any(a["kind"] == COLLISION for a in report["alerts"]):
                confirmed.append(n)
            n += 1
        if not n or abs(n - int(item["frames"])) > 2:
            raise ValueError((path, n, item["frames"]))
    finally:
        reader.close()
        session.close()
        cap.release()
    return {
        "name": path.name,
        "frames": n,
        **(
            {"verified": json.dumps(verified)}
            if options.get("anticipate") or options.get("arc")
            else {}
        ),
        "events": json.dumps(events, separators=(",", ":")),
        "confirmed": json.dumps(confirmed),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument(
        "--version", choices=["v15", "v16", "v17", "v18", "v19", "v20", "v21"], required=True
    )
    plan = p.add_mutually_exclusive_group()
    plan.add_argument("--extra", action="store_true")
    plan.add_argument("--external", action="store_true")
    p.add_argument("--index", type=int, default=0)
    p.add_argument("--count", type=int, default=1)
    a = p.parse_args()
    if not 0 <= a.index < a.count:
        p.error("Invalid shard")
    cv2.setNumThreads(1)
    det = WorldDetector(threads=2)
    depth = MetricDepth()
    options = {
        {
            "v15": "temporal",
            "v16": "advance",
            "v17": "selective",
            "v18": "junction",
            "v19": "anticipate",
            "v20": "converge",
            "v21": "arc",
        }[a.version]: True
    }
    with a.output.open("w") as f:
        w = csv.DictWriter(
            f,
            fieldnames=["name", "frames", "events", "confirmed"]
            + (["verified"] if a.version in ("v19", "v21") else []),
            lineterminator="\n",
        )
        w.writeheader()
        manifest = ROOT.parent / "v17/extra.csv" if a.extra else ROOT / "tad.csv"
        if a.external:
            manifest = ROOT.parent / "v18/external.csv"
        for r in rows(manifest)[a.index :: a.count]:
            path = a.folder / Path(r["name"] if a.external else r["path"]).name
            result = evaluate(path, r, det, depth, options)
            w.writerow(result)
            f.flush()
            print(result["name"], result["frames"], flush=True)
