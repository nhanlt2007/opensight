"""Trace the historical 91 misses using the same causal video pipeline as guard."""

import argparse
import csv
from collections import Counter
from pathlib import Path

import cv2
from opensight.bev_3d import MetricDepth
from opensight.conflict import fuse
from opensight.metric import MetricSession
from opensight.realtime import WorldDetector

from .cohort import cohorts

BASE = Path(__file__).parent / "social" / "after"


def summarize(row, history, impact, record):
    x, y, u, v = (float(row[k]) for k in ("x1", "y1", "x2", "y2"))

    def inside(a):
        h, k = a["point"]
        return x <= h <= u and y <= k <= v

    f = [a for a in history if 0 < impact - a["time"] <= 1.5]
    for policy in ("review", "guarded"):
        hit = any(inside(a) for r in f for a in r[policy])
        if int(record[policy + "_hit"]) != int(hit):
            raise ValueError(f"Historical decision differs for {record['clip']}")
    if int(record["guarded_hit"]):
        return None
    peaks = [a for r in f for a in r["peaks"] if inside(a)]
    common = [a for a in peaks if a["score"] >= 1.5 and a["prior"] >= 0.5]
    if not any(r["peaks"] for r in f):
        reason = "no_peak"
    elif not peaks:
        reason = "outside_box"
    elif not int(record["review_hit"]):
        reason = "below_review"
    elif not any(a["score"] >= 1.5 for a in peaks):
        reason = "weak_score"
    elif not common:
        reason = "weak_history"
    elif not any(a.get("pair") for a in common):
        reason = "no_pair_or_flow_confirmation"
    else:
        reason = "insufficient_confirmation"
    return {
        "clip": record["clip"],
        "type": row["type"],
        "layout": row["scene_layout"],
        "quality": row["quality"],
        "lighting": row["day_time"],
        "reason": reason,
        "eligible_frames": len(f),
        "ground_frames": sum(r["fit"] for r in f),
        "dual_track_frames": sum(r["tracks"] >= 2 for r in f),
        "frames_with_pairs": sum(r["pairs"] > 0 for r in f),
        "in_box_peaks": len(peaks),
        "confirmed_by_review": int(record["review_hit"]),
        "off_target_guarded": int(record["guarded_timed"]),
        "peaks_with_pair": sum("pair" in a for a in peaks),
        "max_motion": max((a["score"] for a in peaks), default=""),
        "max_flow": max((a.get("convergence", 0) for a in peaks), default=""),
    }


def audit(path, row, record, detector, depth):
    cap = cv2.VideoCapture(str(path))
    s = MetricSession(cap.get(5), detector, depth, legacy=True)
    history = []
    try:
        for _ in range(int(row["accident_frame"])):
            ok, image = cap.read()
            if not ok:
                raise ValueError(path)
            t = cap.get(0) / 1000
            report = s.step(image, t)[0]
            peaks = previous_peaks(report["motion_peaks"])
            contacts = report["metric_contacts"]
            history.append(
                {
                    "time": t,
                    "fit": report["plane_support"] is not None,
                    "tracks": len(report["tracks"]),
                    "pairs": len(report["social_pairs"]),
                    "peaks": peaks,
                    "guarded": fuse(peaks, contacts, "guarded"),
                    "review": fuse(peaks, contacts, "review"),
                }
            )
        if not cap.grab():
            raise ValueError(path)
        impact = cap.get(0) / 1000
        if abs(impact - float(row["accident_time"])) > 0.05:
            raise ValueError(path)
        return summarize(row, history, impact, record)
    finally:
        cap.release()
        s.close()


def previous_peaks(peaks):
    return [{k: v for k, v in p.items() if k not in ("context", "context_prior")} for p in peaks]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("dest", type=Path)
    args = p.parse_args()
    cv2.setNumThreads(1)
    detector, depth = WorldDetector(), MetricDepth()
    _, old, new = cohorts(args.root)
    records = {}
    for group in ("original", "transfer"):
        with (BASE / (group + ".csv")).open() as f:
            records.update((r["clip"], r) for r in csv.DictReader(f))
    out = []
    for row in old + new:
        path = args.root / Path(row["path"]).name
        result = audit(path, row, records[path.stem], detector, depth)
        if result:
            out.append(result)
    if len(out) != 91:
        raise ValueError("Incomplete miss audit")
    print(Counter(r["reason"] for r in out))
    with args.dest.open("w") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(out)


if __name__ == "__main__":
    main()
