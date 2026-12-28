"""Trace proposal and association failures on all final rear-end crashes."""

import argparse
import csv
import hashlib
from pathlib import Path

import cv2
from opensight.alerts import COLLISION
from opensight.bev_3d import MetricDepth
from opensight.metric import MetricSession
from opensight.realtime import WorldDetector

from .accident_data import selection
from .rear_report import ROOT, read


def trace(path, row, detector, depth):
    cap = cv2.VideoCapture(str(path))
    session = MetricSession(cap.get(5), detector, depth, participants=False)
    reports = []
    try:
        for _ in range(int(row["accident_frame"])):
            ok, image = cap.read()
            if not ok:
                raise ValueError(path)
            ts = cap.get(0) / 1000
            reports.append((ts, session.step(image, ts)[0]))
        if not cap.grab():
            raise ValueError(path)
        impact = cap.get(0) / 1000
        if abs(impact - float(row["accident_time"])) > 0.05:
            raise ValueError(path)
    finally:
        cap.release()
        session.close()
    x, y, u, v = (float(row[key]) for key in ("x1", "y1", "x2", "y2"))

    def inside(a):
        i, j = a["point"]
        return x <= i <= u and y <= j <= v

    window = [r for t, r in reports if 0 < impact - t <= 1.5]
    peaks = [p for r in window for p in r["motion_peaks"] if inside(p)]
    checked = [p for p in peaks if "braking_rank" in p]
    associated = [p for p in checked if "rear_pair" in p]
    hit = any(e["kind"] == COLLISION and inside(e) for r in window for e in r["alerts"])
    return {
        "clip": path.stem,
        "window_frames": len(window),
        "ground_frames": sum(r["plane_support"] is not None for r in window),
        "dual_frames": sum(len(r["tracks"]) >= 2 for r in window),
        "brake_frames": sum(bool(r["braking_observations"]) for r in window),
        "rear_frames": sum(bool(r["rear_pairs"]) for r in window),
        "in_box": len(peaks),
        "verified_inputs": len(checked),
        "with_rear": len(associated),
        "best_local_logit": max((p["braking_rank"] for p in checked), default=""),
        "outcome": "hit"
        if hit
        else "no_location"
        if not peaks
        else "below_verifier_input"
        if not checked
        else "no_rear_support"
        if not associated
        else "failed_confirmation",
    }


def main(args):
    cv2.setNumThreads(1)
    selection(args.crash)
    labels = {Path(r["path"]).name: r for r in read(args.crash / "metadata-real.csv")}
    detector, depth = WorldDetector(), MetricDepth()
    with args.output.with_suffix(".part").open("w") as f:
        writer = None
        for item in read(ROOT / "final/manifest.csv"):
            name = item["name"]
            if item["group"] != "fresh" or labels[name]["type"] != "rear-end":
                continue
            path = args.media / "unseen" / name
            if hashlib.sha256(path.read_bytes()).hexdigest() != item["sha256"]:
                raise ValueError(path)
            result = trace(path, labels[name], detector, depth)
            if not writer:
                writer = csv.DictWriter(f, fieldnames=list(result), lineterminator="\n")
                writer.writeheader()
            writer.writerow(result)
            f.flush()
            print(name, result["outcome"], flush=True)
    args.output.with_suffix(".part").replace(args.output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("crash", "media", "output"):
        parser.add_argument(key, type=Path)
    main(parser.parse_args())
