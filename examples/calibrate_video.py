"""Fit a profile on a separate labeled recording from the same fixed camera."""

import argparse
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
from opensight.evaluation import match
from opensight.pipeline import PIPELINE_ID, Keyframes
from opensight.realtime import CpuDetector
from opensight.traffic import RoadPlane, TrafficSession
from opensight.vision import Proposals
from PIL import Image


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", required=True, type=Path)
    p.add_argument("--annotations", required=True, type=Path)
    p.add_argument("--camera", type=Path)
    p.add_argument("--encoder", type=Path)
    p.add_argument("--output", type=Path, default=Path("profile.json"))
    p.add_argument("--backend", choices=["torchvision", "realtime"], default="torchvision")
    args = p.parse_args()
    fast = args.backend == "realtime"
    if fast and args.encoder:
        p.error("LK5 uses motion association")
    if args.output.resolve() in {
        f.resolve() for f in (args.input, args.annotations, args.camera, args.encoder) if f
    }:
        p.error("Use a separate output file")
    truth = defaultdict(dict)
    with args.annotations.open() as f:
        for row in csv.DictReader(f):
            idx = int(row["frame"])
            uid = row["id"]
            bounds = tuple(float(row[k]) for k in ["left", "top", "right", "bottom"])
            if (
                not uid
                or uid in truth[idx]
                or idx < 0
                or not np.isfinite(bounds).all()
                or min(bounds[2] - bounds[0], bounds[3] - bounds[1]) <= 0
            ):
                p.error("Invalid ground truth or repeated ID within a frame")
            truth[idx][uid] = bounds
    if not fast:
        import torch

        torch.set_num_threads(min(4, torch.get_num_threads()))
    encoder = None
    digest = None
    if args.encoder:
        from opensight.encoder import Appearance

        encoder = Appearance(args.encoder)
        digest = hashlib.sha256(args.encoder.read_bytes()).hexdigest()
    detector = Keyframes(CpuDetector()) if fast else Proposals()
    cap = cv2.VideoCapture(str(args.input))
    fps = cap.get(5)
    camera = json.loads(args.camera.read_text()) if args.camera else None
    plane = RoadPlane(fps, camera=camera)
    session = TrafficSession(plane, gamma=0.02 if fast else None)
    errors = {}
    index = 0
    try:
        while True:
            ok, im = cap.read()
            if not ok:
                break
            rgb = Image.fromarray(im[:, :, ::-1])
            boxes = plane.regions(detector(im if fast else rgb), rgb.size)
            features = encoder(rgb, boxes) if encoder else None
            frame, live, valid, _ = session.advance(boxes, rgb.size, features)
            gt = match(boxes, truth.get(index, {}))
            for row, tube in zip(frame.tracks, frame.tubes):
                tid = row[0]
                uid = gt.get(live.get(tid))
                if (
                    tid in valid
                    and uid
                    and uid not in errors
                    and all(
                        uid in truth.get(i, {}) for i in range(index + 1, index + 1 + plane.steps)
                    )
                ):
                    predicted = np.array([pt[:2] for pt in tube])
                    target = np.array(
                        [
                            plane.project(truth[i][uid], rgb.size)
                            for i in range(index + 1, index + 1 + plane.steps)
                        ]
                    )
                    errors[uid] = np.linalg.norm(predicted - target, axis=1).tolist()
            index += 1
    finally:
        cap.release()
    if max(truth, default=-1) >= index:
        p.error("Annotations go beyond video length")
    session.calibrate(list(errors.values()))
    config = {
        "camera": camera or "image",
        "fps": fps,
        "steps": plane.steps,
        "detector": PIPELINE_ID if fast else "mobilenet-fpn-035",
        "encoder": digest,
        "version": 2,
        "alpha": 0.05,
    }
    with args.input.open("rb") as stream:
        h = hashlib.sha256()
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    args.output.write_text(
        json.dumps(
            {
                "config": config,
                "source": "sha256:" + h.hexdigest(),
                "ids": list(errors),
                "errors": list(errors.values()),
            }
        )
        + "\n"
    )
    print(
        f"Saved {len(errors)} distinct paths, H={plane.steps}, q={session.q:.3f} to {args.output}"
    )


if __name__ == "__main__":
    main()
