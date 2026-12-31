"""Replay v20, v22 or v23 raw positives through the existing live pair confirmation filter."""

import argparse
import csv
import hashlib
import json

from opensight.confirmation import PairConfirmation

from .anticipation_eval import (
    COLLISION,
    MetricDepth,
    MetricSession,
    Path,
    WorldDetector,
    carmel,
    cv2,
    rows,
)

ROOT = Path(__file__).parent / "v20"


def video(path, end):
    cap = cv2.VideoCapture(str(path))
    try:
        while True:
            ok, im = cap.read()
            if not ok or cap.get(0) / 1000 > end + 0.5:
                break
            if im.shape[1] > 1280:
                im = cv2.resize(im, (1280, round(im.shape[0] * 1280 / im.shape[1])))
            yield cap.get(0) / 1000, im
    finally:
        cap.release()


def run(args):
    version = "v23" if args.v23 else "v22" if args.v22 else "v20"
    root = ROOT.parent / version
    policy = {"v23": "sustained", "v22": "consensus", "v20": "converge"}[version]
    cv2.setNumThreads(1)
    det = WorldDetector(threads=2)
    depth = MetricDepth()
    with args.output.open("w") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["group", "name", "frames", "raw", "confirmed"])
        for group in ("new", "holdout"):
            ota = group == "new"
            plan = root / "carmel.csv" if ota else ROOT.parent / "v14/holdout.csv"
            labels = {r["name"]: r for r in rows(plan)}
            if version != "v20":
                records = (
                    [r for r in rows(root / "carmel_results.csv") if r["version"] == version]
                    if ota
                    else rows(root / f"holdout_{version}.csv")
                )
            else:
                records = rows(root / f"{group}_v20.csv")
            for row in records[args.index :: args.count]:
                item = labels[row["name"]]
                expected = json.loads(row["alerts" if ota else "alarms"])
                if not expected:
                    continue
                if ota:
                    source = (
                        (ms / 1000, im) for ms, im in carmel(args.windows / item["name"], item)
                    )
                    fps = 10
                else:
                    path = args.videos / item["name"]
                    if hashlib.sha256(path.read_bytes()).hexdigest() != item["sha256"]:
                        raise ValueError(path)
                    cap = cv2.VideoCapture(str(path))
                    fps = cap.get(5)
                    cap.release()
                    source = video(path, float(item["end"]))
                session = MetricSession(fps, det, depth, **{policy: True})
                confirmation = PairConfirmation()
                raw, confirmed = [], []
                n = 0
                try:
                    for ts, im in source:
                        r = session.step(im, ts)[0]
                        for a in r["alerts"]:
                            if a["kind"] == COLLISION:
                                raw.append(
                                    [
                                        round(ts * 1000) if ota else ts,
                                        list(a["image_ids"]),
                                        list(a.get("bridged_ids", ())),
                                    ]
                                )
                        confirmation.apply(r)
                        for a in r["alerts"]:
                            if a["kind"] == COLLISION:
                                confirmed.append(
                                    [
                                        round(ts * 1000) if ota else ts,
                                        list(a["image_ids"]),
                                        a["confirmation_samples"],
                                        a["confirmation_span_s"],
                                    ]
                                )
                        n += 1
                finally:
                    session.close()
                if n != int(row["frames"]) or raw != [[t[0], *t[-2:]] for t in expected]:
                    raise ValueError(item["name"])
                w.writerow([group, item["name"], n, len(raw), json.dumps(confirmed)])
                f.flush()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("windows", type=Path)
    p.add_argument("videos", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--index", type=int, default=0)
    p.add_argument("--count", type=int, default=1)
    versions = p.add_mutually_exclusive_group()
    versions.add_argument("--v22", action="store_true")
    versions.add_argument("--v23", action="store_true")
    args = p.parse_args()
    if not 0 <= args.index < args.count:
        p.error("Invalid shard")
    run(args)
