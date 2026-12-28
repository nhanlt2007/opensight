"""Supplemental negative windows from earlier highway views and quiet prefixes."""

import argparse
import csv
import hashlib
from pathlib import Path

import cv2
from opensight.conflict import ConflictNet

from benchmarks.real.context_data import ROOT, manifest

from .context_data import extract


def groups():
    views = [r for r in manifest(ROOT.parent / "v07") if r["group"] == "elevated"]
    return {
        "fresh": [r for r in manifest() if r["group"] == "fresh"],
        "control": [r for r in manifest() if r["group"] == "control"],
        "elevated": [r for r in manifest() if r["group"] == "elevated"],
        "additional": [r for i, r in enumerate(views) if i % 3 != 2],
    }


def main(args):
    with (args.crash / "metadata-real.csv").open() as f:
        labels = {Path(a["path"]).name: a for a in csv.DictReader(f)}
    cv2.setNumThreads(1)
    net = ConflictNet()
    for group, rows in groups().items():
        dest = args.cache / group
        dest.mkdir(exist_ok=True, parents=True)
        root = args.first if group == "additional" else args.v06
        for row in rows:
            p = root / ("unseen" if group in ("control", "fresh") else "highway") / row["name"]
            if hashlib.sha256(p.read_bytes()).hexdigest() != row["sha256"]:
                raise ValueError(p)
            item = labels.get(p.name)
            if group == "control":
                cap = cv2.VideoCapture(str(p))
                i = 0
                while cap.grab() and cap.get(0) < 8000:
                    i += 1
                end = cap.get(0) / 1000
                cap.release()
                if end < 8 or float(item["accident_time"]) < 11:
                    raise ValueError(p)
                item = dict(item, accident_frame=i, accident_time=end)
            extract(p, item, dest / (p.stem + ".npz"), net)
            print(group, p.name, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("crash", "v06", "first", "cache"):
        parser.add_argument(k, type=Path)
    main(parser.parse_args())
