"""Score the same two annotated vehicles before and after a contiguous box overlap."""

import argparse
import csv
import json
from pathlib import Path

from .temporal_eval import MetricDepth, WorldDetector, camera, cv2, jobs


class Episodes:
    """Track overlap using truth IDs only. Keep failed detections in the denominator."""

    def __init__(self):
        self.frames = {}
        self.open = {}
        self.complete = []

    def __call__(self, k, gt, ids, pairs):
        self.frames[k] = (set(gt), ids)
        current = {tuple(sorted(p)) for p in pairs}
        for key in sorted(self.open.keys() - current):
            start = self.open.pop(key)
            if k - start < 2 or start - 1 not in self.frames:
                continue
            if not set(key) <= self.frames[start - 1][0] & set(gt):
                continue
            trace = [[self.frames[t][1].get(i) for i in key] for t in range(start - 1, k + 1)]
            self.complete.append([start, k - 1, key, trace])
        for key in current:
            self.open.setdefault(key, k)


def run(folder, group, output, v19=False, v20=False, v21=False):
    runs = (
        (("arc", "v21"),)
        if v21
        else (("converge", "v20"),)
        if v20
        else (("anticipate", "v19"),)
        if v19
        else (("selective", "v17"), ("junction", "v18"))
    )
    cv2.setNumThreads(1)
    detector = WorldDetector(threads=2)
    depth = MetricDepth()
    with output.open("w") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["scene", "version", "frames", "sha256", "episodes"])
        for item in jobs(group, folder):
            for policy, version in runs:
                visits = Episodes()
                replay = list(
                    camera(
                        item,
                        detector,
                        depth,
                        {policy: True},
                        376 if group == "fresh" else 1,
                        observe=visits,
                    )
                )
                writer.writerow(
                    [
                        item.name,
                        version,
                        len(replay),
                        replay[-1]["sha256"],
                        json.dumps(visits.complete, separators=(",", ":")),
                    ]
                )
                f.flush()
                print(item.name, version, len(visits.complete), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("group", choices=["fresh", "hd"])
    parser.add_argument("folder", type=Path)
    parser.add_argument("output", type=Path)
    versions = parser.add_mutually_exclusive_group()
    versions.add_argument("--v21", action="store_true")
    versions.add_argument("--v20", action="store_true")
    versions.add_argument("--v19", action="store_true")
    args = parser.parse_args()
    run(args.folder, args.group, args.output, args.v19, args.v20, args.v21)
