"""Replay the published 48-clip cohort with the same causal observer as the CLI."""

import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np
from opensight.alerts import COLLISION
from opensight.bev_3d import MetricDepth
from opensight.metric import MetricSession
from opensight.realtime import WorldDetector
from opensight.rules import Event

from .accident_data import TYPES, selection
from .crashes import score


def replay(path, detector, depth, row=None):
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise ValueError(path)
    session = MetricSession(cap.get(5), detector, depth)
    count = valid = warn = 0
    events = []
    hints = []
    advisory = 0
    try:
        while True:
            ok, image = cap.read()
            if not ok:
                break
            ts = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000
            if row and count == int(row["accident_frame"]):
                break
            report, *_ = session.step(image, ts)
            count += 1
            valid += report["plane_support"] is not None
            hits = [a for a in report["alerts"] if a["kind"] == COLLISION]
            warn += bool(hits)
            advisory += bool(report["image_advisories"])
            hints.extend(
                (ts, Event("image", a["image_ids"], a["ttc"], a["point"]))
                for a in report["image_advisories"]
            )
            events.extend((ts, Event(COLLISION, a["ids"], a["ttc"], a["point"])) for a in hits)
    finally:
        cap.release()
    result = {
        "clip": path.stem,
        "frames": count,
        "ground": valid,
        "warning_frames": warn,
        "advisory_frames": advisory,
    }
    if row:
        if (
            count != int(row["accident_frame"])
            or not ok
            or abs(ts - float(row["accident_time"])) > 0.05
        ):
            raise ValueError(path)
        bounds = [float(row[k]) for k in ("x1", "y1", "x2", "y2")]
        early, timed, hit, lead = score(events, ts, bounds)
        early2, timed2, hit2, _ = score(hints, ts, bounds)
        result.update(image_control=early2, image_timed=timed2, image_localized=hit2)
        result.update(type=row["type"], control=early, timed=timed, localized=hit, lead_s=lead)
    return result


def main(root, dest):
    cv2.setNumThreads(2)
    detector = WorldDetector()
    depth = MetricDepth()
    rows = []
    for r in selection(root):
        if r["split_in_distribution"] != "test":
            continue
        path = root / Path(r["path"]).name
        result = replay(path, detector, depth, r)
        rows.append(result)
        print(len(rows), result, flush=True)
    with dest.open("w") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    for kind in TYPES + ["all"]:
        group = [r for r in rows if r["type"] == kind or kind == "all"]
        leads = [r["lead_s"] for r in group if r["localized"]]
        print(
            kind,
            len(group),
            "early/timed/localized",
            *[sum(r[k] for r in group) for k in ("control", "timed", "localized")],
            "median lead",
            np.median(leads) if leads else "-",
        )
    print("plane valid", sum(r["ground"] for r in rows), "/", sum(r["frames"] for r in rows))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("dest", type=Path)
    p.add_argument("--queue", action="store_true")
    args = p.parse_args()
    if args.queue:
        cv2.setNumThreads(2)
        data = replay(args.root, WorldDetector(), MetricDepth())
        print(data)
        args.dest.write_text(json.dumps(data) + "\n")
    else:
        main(args.root, args.dest)
