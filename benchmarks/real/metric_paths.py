"""Time and recording transfers with projected UA-DETRAC boxes. No surveyed GT."""

import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np
from opensight.bev_3d import MetricDepth
from opensight.evaluation import match
from opensight.metric import MetricSession
from opensight.realtime import WorldDetector

from benchmarks.detrac import annotations

CAL = [(31, 201, 1450), (33, 1, 925), (35, 1, 1950), (36, 1, 1690)]
TEST = [(31, 1601, 2495), (32, 1, 2195), (34, 1, 1225), (37, 1, 1790)]


def main(root, cal, dest):
    depth = MetricDepth()
    detector = WorldDetector()
    records = []
    errors = []
    speeds = []
    cv2.setNumThreads(2)
    for seq, start, end in CAL if cal else TEST:
        folder = next(f for f in root.glob(f"detrac_{seq}_*") if f.is_dir())
        gt = annotations(folder)
        omit = set().union(*(v for i, v in gt.items() if i < start))
        session = MetricSession(25, detector, depth, calibrated=not cal)
        seen = set()
        count = 0
        matched = total = accepted = 0
        for i in range(start, end + 1):
            im = cv2.imread(str(folder / f"image{i:06}.jpg"))
            _row, boxes, f, live, tubes = session.step(im, (i - start) / 25)
            labels = match(boxes, gt[i])
            total += len(gt[i])
            matched += len(labels)
            plane = session.bev.plane
            if not plane:
                continue
            accepted += 1
            for state, tube in zip(f.tracks, tubes):
                k = state[0]
                truth = labels.get(live.get(k))
                if (
                    truth is None
                    or truth in omit
                    or truth in seen
                    or session.age[k] < 25
                    or i + 50 > end
                ):
                    continue
                future = [gt[i + j].get(truth) for j in range(1, 51)]
                if None in future:
                    continue
                points = [plane.project(box, (960, 540)) for box in future]
                if None in points:
                    continue
                distance = np.linalg.norm(
                    np.array(points) - np.array([v[:2] for v in tube]), axis=1
                )
                seen.add(truth)
                record = {"scene": folder.name, "frame": i, "identity": truth}
                if cal:
                    errors.append(distance.round(6).tolist())
                    speeds.append(round(float(np.hypot(*state[3:5])), 6))
                else:
                    radii = np.array([p[2] for p in tube])
                    record.update(
                        ade=round(distance.mean(), 5),
                        fde=round(distance[-1], 5),
                        radius=round(radii[-1], 5),
                        covered=int(np.all(distance <= radii)),
                    )
                    count += record["covered"]
                records.append(record)
        print(
            folder.name,
            "accepted",
            accepted,
            "/",
            end - start + 1,
            "matches",
            matched,
            "/",
            total,
            "paths",
            len(seen),
            "covered",
            count if not cal else "-",
            "updates",
            session.updates,
            flush=True,
        )
    if cal:
        if len(errors) < 59:
            raise ValueError("Insufficient calibration")
        dest.write_text(
            json.dumps(
                {
                    "source": "UA-DETRAC, YOLO-World LK5, Metric Outdoor S, 25 Hz",
                    "paths": records,
                    "errors": errors,
                    "speeds": speeds,
                },
                separators=(",", ":"),
            )
            + "\n"
        )
    else:
        with dest.open("w") as out:
            w = csv.DictWriter(out, fieldnames=list(records[0]), lineterminator="\n")
            w.writeheader()
            w.writerows(records)
        print(
            "total",
            sum(r["covered"] for r in records),
            len(records),
            "mean radius",
            np.mean([r["radius"] for r in records]),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("dest", type=Path)
    p.add_argument("--calibrate", action="store_true")
    a = p.parse_args()
    main(a.root, a.calibrate, a.dest)
