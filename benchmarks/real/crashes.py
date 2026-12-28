"""Causal replay against real ACCIDENT frame and impact-box annotations."""

import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np
from opensight.pipeline import PIPELINE_ID
from opensight.rules import COLLISION, Rules
from opensight.traffic import RoadPlane, TrafficSession
from opensight.vision import Detection

from .accident_data import TYPES, selection


def score(events, impact, bounds):
    left, top, right, bottom = bounds
    early = False
    lead = []
    timely = False
    for ts, e in events:
        delta = impact - ts
        early |= 3.0 < delta <= 4.5
        if 0 < delta <= 1.5:
            timely = True
            x, y = e.point
            if left <= x <= right and top <= y <= bottom:
                lead.append(delta)
    return int(early), int(timely), int(bool(lead)), round(max(lead), 4) if lead else ""


def replay(root, row):
    path = root / Path(row["path"]).name
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS)
    size = cap.get(3), cap.get(4)
    plane = RoadPlane(fps)
    session = TrafficSession(plane)
    rules = Rules({COLLISION})
    events = []
    index = int(row["accident_frame"])
    with path.with_suffix("." + PIPELINE_ID + ".jsonl").open() as stream:
        for i in range(index + 1):
            if not cap.grab():
                raise ValueError(f"truncated {path}")
            ts = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000
            if i == index:
                break
            boxes = [Detection(**d) for d in json.loads(next(stream))]
            result = session.advance(boxes, size)
            events.extend((ts, event) for event in rules.update(ts, boxes, size, result, False))
    cap.release()
    if abs(ts - float(row["accident_time"])) > 0.05:
        raise ValueError((path, ts, row["accident_time"]))
    bounds = [float(row[k]) for k in ["x1", "y1", "x2", "y2"]]
    control, timed, hit, lead = score(events, ts, bounds)
    return {
        "clip": path.stem,
        "type": row["type"],
        "impact_frame": index,
        "impact_s": round(ts, 4),
        "control": control,
        "timed": timed,
        "localized": hit,
        "lead_s": lead,
    }


def main(root, split, dest):
    rows = [replay(root, r) for r in selection(root) if r["split_in_distribution"] == split]
    for kind in TYPES + ["all"]:
        group = [r for r in rows if r["type"] == kind or kind == "all"]
        leads = [r["lead_s"] for r in group if r["localized"]]
        print(
            kind,
            len(group),
            "early/timing/localized",
            *[sum(r[k] for r in group) for k in ["control", "timed", "localized"]],
            "median lead",
            np.median(leads) if leads else "-",
        )
    with dest.open("w") as out:
        w = csv.DictWriter(out, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("split", choices=["train", "test"])
    p.add_argument("dest", type=Path)
    a = p.parse_args()
    main(a.root, a.split, a.dest)
