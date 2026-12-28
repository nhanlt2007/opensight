"""Extract training features in the fixed order of the v0.8 development manifest."""

import argparse
import json
from pathlib import Path

import cv2
from opensight.conflict import ConflictNet
from opensight.participants import VEHICLES, Focus, ImageTracks, proposals
from opensight.pipeline import Keyframes
from opensight.realtime import WorldDetector

from benchmarks.real.accident_data import selection
from benchmarks.real.pair_report import ROOT, rows


def extract(path, detector, label, group, refine):
    cap = cv2.VideoCapture(str(path))
    flow = Keyframes(detector)
    motion = ConflictNet(braking=True)
    focus = Focus(detector)
    tracks = ImageTracks()
    start = max(0, float(label["accident_time"]) - 5) if group == "train" else 0
    frames = []
    impact = 0
    try:
        stop = int(label["accident_frame"]) if label else int(cap.get(7))
        for _ in range(stop):
            if not cap.grab():
                raise ValueError(f"Truncated clip {path}")
            ts = cap.get(0) / 1000
            if ts < start:
                continue
            if group == "control" and ts >= 6:
                break
            image = cap.retrieve()[1]
            h, w = image.shape[:2]
            boxes = [a for a in flow(image) if a.label in VEHICLES]
            due = motion.history.due is None or ts + 1e-6 >= motion.history.due
            peaks = motion.step(image, ts) if due else []
            if refine and (peaks or focus.extra):
                current = focus.step(ts, image, boxes, peaks, flow.previous)
            else:
                current = [
                    (d.label, d.score, *[a / b for a, b in zip(d.xyxy, (w, h, w, h))])
                    for d in boxes
                ]
            visible = tracks.update(ts, current)
            if due:
                frames.append((ts, proposals(tracks, visible, current, peaks)))
        if label:
            if not cap.grab():
                raise ValueError(path)
            impact = cap.get(0) / 1000
        if not frames:
            raise ValueError(path)
    finally:
        cap.release()
    return label, impact, frames


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("accident", "normal", "v06", "v07", "cache"):
        parser.add_argument(field, type=Path)
    args = parser.parse_args()
    selection(args.accident)
    meta = {Path(a["path"]).stem: a for a in rows(args.accident / "metadata-real.csv")}
    args.cache.mkdir(exist_ok=True, parents=True)
    cv2.setNumThreads(1)
    detector = WorldDetector(threads=2)
    for n, row in enumerate(rows(ROOT / "train.csv")):
        clip = row["clip"]
        group = row["cohort"]
        label = meta[clip] if group in ("train", "old", "v06") else None
        folder = "highway" if group == "road" else "unseen"
        roots = {"train": [args.accident], "old": [args.accident], "normal": [args.normal]}.get(
            group, [args.v06 / folder, args.v07 / folder]
        )
        paths = [root / (clip + ".mp4") for root in roots if (root / (clip + ".mp4")).is_file()]
        if len(paths) != 1:
            raise ValueError((clip, paths))
        result = extract(paths[0], detector, label, group, row["focus"] == "1")
        out = args.cache / f"{n:04d}-{clip}.json"
        out.write_text(json.dumps(result, allow_nan=False))
        print(n, clip, len(result[2]), flush=True)
