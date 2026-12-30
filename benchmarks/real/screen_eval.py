"""Replay selected exploratory TAD marks without passing them into the detector."""

import argparse
import csv
from pathlib import Path

import cv2
from opensight.bev_3d import MetricDepth
from opensight.realtime import WorldDetector

from .advance_eval import ROOT
from .pair_report import rows
from .temporal_eval import incident

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--v17", action="store_true")
    a = p.parse_args()
    cv2.setNumThreads(1)
    det = WorldDetector(threads=2)
    depth = MetricDepth()
    with a.output.open("w") as f:
        writer = None
        folder = ROOT.parent / "v17" if a.v17 else ROOT
        modes = (
            [("v16", {"advance": True}), ("v17", {"selective": True})]
            if a.v17
            else [("v15", {"temporal": True}), ("v16", {"advance": True})]
        )
        for item in rows(folder / "screen.csv"):
            if not item["ax"]:
                continue
            item["name"] = Path(item["path"]).name
            for version, policy in modes:
                r = incident(a.folder, item, det, depth, policy, "rear")
                r["version"] = version
                if writer is None:
                    writer = csv.DictWriter(f, fieldnames=list(r), lineterminator="\n")
                    writer.writeheader()
                writer.writerow(r)
                f.flush()
                print(item["name"], version, r["frames"], flush=True)
