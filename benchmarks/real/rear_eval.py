"""Raw-video paired evaluation. Annotation and clock stay outside metric inference."""

import argparse
import csv
import hashlib
from pathlib import Path

import cv2
from opensight.alerts import COLLISION
from opensight.bev_3d import MetricDepth
from opensight.conflict import fuse
from opensight.metric import MetricSession
from opensight.realtime import WorldDetector

from .accident_data import selection

ROOT = Path(__file__).parent / "v07"


def replay(path, detector, depth, row, control=False, *, trial=False):
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise ValueError(path)
    fps = cap.get(5)
    total = int(cap.get(7))
    stats = {
        "width": int(cap.get(3)),
        "height": int(cap.get(4)),
        "fps": fps,
        "declared_frames": total,
    }
    session = MetricSession(fps, detector, depth, trial=trial, participants=False)
    policies = ("v06", "guarded", "review", "rear")
    events = {key: [] for key in policies}
    stats.update(brake_frames=0, rear_frames=0, recovered_frames=0, ground_frames=0)
    n = 0
    try:
        while True:
            ok, image = cap.read()
            if not ok:
                break
            ts = cap.get(0) / 1000
            if control and ts >= 6:
                break
            if row and n == int(row["accident_frame"]):
                break
            report = session.step(image, ts)[0]
            n += 1
            peaks = report["motion_peaks"]
            contacts = report["metric_contacts"]
            stats["brake_frames"] += bool(report["braking_observations"])
            stats["rear_frames"] += bool(report["rear_pairs"])
            stats["recovered_frames"] += any(a["reacquired"] for a in report["rear_pairs"])
            stats["ground_frames"] += report["plane_support"] is not None
            actual = [a for a in report["alerts"] if a["kind"] == COLLISION]
            previous = [
                {
                    k: v
                    for k, v in p.items()
                    if k
                    not in ("braking_rank", "braking_rank_prior", "rear_pair", "road_verification")
                }
                for p in peaks
            ]
            for name, items in (
                ("v06", fuse(previous, contacts, "guarded")),
                ("guarded", actual),
                ("rear", [a for a in actual if a["source"] == "motion+rear"]),
                ("review", fuse(peaks, contacts, "review")),
            ):
                events[name].extend((ts, *a["point"]) for a in items)
    finally:
        session.close()
        cap.release()
    if not n:
        raise ValueError(path)
    if row:
        if (
            not ok
            or n != int(row["accident_frame"])
            or abs(ts - float(row["accident_time"])) > 0.05
        ):
            raise ValueError((path, n, ts))
        x, y, u, v = [float(row[k]) for k in ("x1", "y1", "x2", "y2")]
    elif control:
        if not ok or ts < 6:
            raise ValueError((path, n, ts))
    elif abs(n - total) > 2:
        raise ValueError((path, n, total))
    stats.update(frames=n, type=row["type"] if row else "")
    for name, points in events.items():
        stats[name + "_events"] = len(points)
        if row:
            leads = [
                ts - t for t, i, j in points if 0 < ts - t <= 1.5 and x <= i <= u and y <= j <= v
            ]
            stats[name + "_hit"] = int(bool(leads))
            stats[name + "_lead"] = max(leads, default="")
            stats[name + "_early"] = int(any(ts - t > 1.5 for t, _, _ in points))
        else:
            stats[name + "_hit"] = int(bool(points))
            stats[name + "_lead"] = ""
            stats[name + "_early"] = ""
    return stats


def main(args):
    cv2.setNumThreads(1)
    selection(args.crash)
    with (args.crash / "metadata-real.csv").open() as f:
        labels = {Path(r["path"]).name: r for r in csv.DictReader(f)}
    detector = WorldDetector()
    depth = MetricDepth()
    args.output.mkdir(parents=True, exist_ok=True)
    root = ROOT if args.trial else ROOT / "final"
    with (root / "manifest.csv").open() as f:
        plan = list(csv.DictReader(f))
    with (ROOT.parent / "v06/manifest.csv").open() as f:
        if args.trial:
            plan.extend(r for r in csv.DictReader(f) if r["group"] in ("old", "normal"))
    for group in args.groups:
        files = [r for r in plan if r["group"] == group]
        if not files or group in ("hard", "excluded"):
            raise ValueError(group)
        folder = {
            "old": args.crash,
            "normal": args.normal,
            "control": args.new / "unseen",
            "fresh": args.new / "unseen",
            "elevated": args.new / "highway",
        }.get(group, args.new / group)
        out = args.output / (group + ".csv")
        with out.with_suffix(".part").open("w") as stream:
            for i, item in enumerate(files):
                name = item["name"]
                path = folder / name
                if hashlib.sha256(path.read_bytes()).hexdigest() != item["sha256"]:
                    raise ValueError(path)
                if group == "control" and float(labels[name]["accident_time"]) < 9:
                    raise ValueError(name)
                label = labels[name] if group in ("old", "fresh") else None
                stats = replay(path, detector, depth, label, group == "control", trial=args.trial)
                result = dict(clip=path.stem, **stats)
                if not i:
                    writer = csv.DictWriter(stream, fieldnames=list(result), lineterminator="\n")
                    writer.writeheader()
                writer.writerow(result)
                stream.flush()
                print(group, i + 1, name, stats["frames"], flush=True)
        out.with_suffix(".part").replace(out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("crash", "normal", "new", "output"):
        p.add_argument(key, type=Path)
    p.add_argument(
        "--trial", action="store_true", help="Reproduce the first trial and its development cohorts"
    )
    p.add_argument("groups", nargs="+")
    main(p.parse_args())
