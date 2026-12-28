"""Recreate BASELINES.md using deterministic paths and an optional public traffic clip."""

import argparse
import hashlib
import inspect
import platform
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from motion import measure, trials
from opensight import ConformalTracker

DIGESTS = {
    "vehicles.mp4": "ac81100d9310bd4e9c02bc0b13b6492781d009742ced347766b2601be3c44ad4",
    "yolov8n.pt": "f59b3d833e2ff32e194b5bb8e08d211dc7c5bdf144b90d2c8412c47ccfc83b36",
    "yolo11n.pt": "0ebbc80d4a7680d14987a577cd21342b65ecfd94632bd9a8da63ae6417644ee1",
}


class Kalman:
    """Constant velocity Kalman filter with oracle identity, one actor per call."""

    def reset(self):
        self.mean = None
        self.P = np.diag([1.0, 10000.0])
        self.F = np.array([[1, 1 / 30], [0, 1]])
        self.Q = np.diag([0.0, 0.01])

    def update(self, pts):
        if self.mean is None:
            self.mean = np.array([pts[0], [0.0, 0.0]])
        else:
            self.mean = self.F @ self.mean
            self.P = self.F @ self.P @ self.F.T + self.Q
            gain = self.P[:, 0] / (self.P[0, 0] + 1)
            self.mean += gain[:, None] * (pts[0] - self.mean[0])
            self.P -= np.outer(gain, self.P[0])
        return self

    @property
    def tubes(self):
        f = np.column_stack([np.ones(75), np.arange(1, 76) / 30])
        path = f @ self.mean
        # Pointwise isotropic Gaussian radial quantile.
        radius = np.sqrt(-2 * np.log(0.05) * np.einsum("ij,jk,ik->i", f, self.P, f))
        return [np.column_stack([path, radius])]


def byte_tracker():
    from ultralytics.trackers.byte_tracker import BYTETracker

    args = SimpleNamespace(
        track_high_thresh=0.25,
        track_low_thresh=0.1,
        new_track_thresh=0.25,
        track_buffer=30,
        match_thresh=0.8,
        fuse_score=True,
        tracker_type="bytetrack",
    )
    kwargs = {"frame_rate": 30} if "frame_rate" in inspect.signature(BYTETracker).parameters else {}
    return BYTETracker(args, **kwargs)


def lead(kind):
    """Noiseless head-on encounter, 30 Hz. Disc contact at frame 120."""
    tracker = ConformalTracker(radius=5)
    filters = [Kalman(), Kalman()]
    for k in filters:
        k.reset()
    if kind == "byte":
        from ultralytics.engine.results import Boxes

        bt = byte_tracker()
        prev = {}
    for i in range(121):
        pts = [(50 + i, 100), (300 - i, 100)]
        if kind == "core":
            risks = tracker.update(pts).risks
            ttc = risks[0][2] if risks else np.inf
        elif kind == "kf":
            (x, v), (y, w) = [k.update([pt]).mean[:, 0] for k, pt in zip(filters, pts)]
            ttc = (y - x - 10) / (v - w) if v > w else np.inf
        else:
            boxes = Boxes(
                np.array([[x - 5, y - 5, x + 5, y + 5, 0.95, 2] for x, y in pts], np.float32),
                (200, 360),
            )
            current = {int(row[4]): (row[0] + row[2]) / 2 for row in bt.update(boxes)}
            ttc = np.inf
            if len(current) == 2 and current.keys() == prev.keys():
                a, b = sorted(current, key=current.get)
                speed = 30 * ((current[a] - prev[a]) - (current[b] - prev[b]))
                if speed > 0:
                    ttc = (current[b] - current[a] - 10) / speed
            prev = current
        if 0 <= ttc <= 2:
            return f"{(120 - i) / 30:.3f} s"
    return "miss"


def video_results(video, models):
    import cv2
    import torch
    from opensight.vision import OpenVocabulary
    from PIL import Image
    from ultralytics import YOLO

    for name, digest in DIGESTS.items():
        path = video if name == "vehicles.mp4" else models / name
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Expected the documented release of {name}")
    torch.set_num_threads(4)
    cap = cv2.VideoCapture(str(video))
    frames = []
    try:
        for _ in range(65):
            ok, im = cap.read()
            if not ok:
                raise ValueError("Unexpected end of video")
            frames.append(cv2.resize(im, (768, 432), interpolation=cv2.INTER_AREA))
    finally:
        cap.release()
    lines = []
    for name in ("yolov8n", "yolo11n", "OWL-ViT"):
        detector = OpenVocabulary() if name == "OWL-ViT" else YOLO(str(models / f"{name}.pt"))
        tracker = ConformalTracker(dt=1 / 25, steps=63, radius=13)
        bt = byte_tracker() if name != "OWL-ViT" else None
        timings = []
        for i, im in enumerate(frames):
            start = time.perf_counter()
            if bt is None:
                found = detector.locate(
                    Image.fromarray(im[:, :, ::-1]), ["a white truck", "a car"], 0.15
                )
                if i == 0:
                    first = [d for d in found if d.label == "a white truck"]
                pts = [d.center for d in found]
            else:
                boxes = (
                    detector.predict(im, device="cpu", imgsz=640, conf=0.1, verbose=False)[0]
                    .boxes.cpu()
                    .numpy()
                )
                pts = [tuple(row) for row in boxes.xywh[:, :2].tolist()]
            detected = time.perf_counter()
            tracker.update(pts)
            tracked = time.perf_counter()
            if bt is not None:
                bt.update(boxes)
            done = time.perf_counter()
            if i >= 5:
                timings.append((tracked - start, detected - start + done - tracked))
        core, byte = 1 / np.mean(timings, axis=0)
        lines.append(f"| {name} + OpenSight | {core:.2f} | {'yes' if bt is None else 'no'} |")
        if bt is not None:
            lines.append(f"| {name} + ByteTrack | {byte:.2f} | no |")
    prompt = "No match"
    if first:
        d = max(first, key=lambda v: v.score)
        x, y, r, b = d.xyxy
        intersection = max(0, min(r, 246) - max(x, 190)) * max(0, min(b, 260) - max(y, 180))
        iou = intersection / ((r - x) * (b - y) + 56 * 80 - intersection)
        prompt = f"Top match score {d.score:.3f}, IoU {iou:.3f}"
    return "\n".join(lines), prompt


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--video", type=Path)
    p.add_argument("--models", type=Path)
    p.add_argument("--cpu", default=platform.machine())
    p.add_argument("--out", type=Path, default=Path(__file__).with_name("BASELINES.md"))
    args = p.parse_args()
    if bool(args.video) != bool(args.models):
        p.error("Supply both --video and --models for the full run")
    (fps, ms, p95, lo, hi), hits = measure()
    scale = 1 + (np.arange(1, 76) / 30) ** 2
    q = ConformalTracker().calibrate([e.tolist() for e, _ in trials(100, 999, Kalman())])
    errors = list(trials(200, 2000, Kalman()))
    k_hits = sum(bool(np.all(e <= r)) for e, r in errors)
    kc_hits = sum(bool(np.all(e <= q * scale)) for e, _ in errors)
    b_lead = lead("byte") if args.video else "not run"
    report = f"""# Reproducible measurements

{args.cpu} · {platform.system()} {platform.machine()} · Python {platform.python_version()} · release build

## Motion only

| Input | FPS | Mean | p95 | Active tracks |
|---|---:|---:|---:|---:|
| 128 shuffled crossing centers | {fps:,.1f} | {ms:.4f} ms | {p95:.4f} ms | {lo}–{hi} |

600 timed updates after 60 warm-ups. Includes Python input, association, 75 forecast
steps at 30 Hz and pairwise contact checks. Excludes detection, rendering and reading
output lists. Track counts do not measure identity switches.

| Method | Whole-path coverage | First warning before contact |
|---|---:|---:|
| OpenSight | {hits}/2000 ({hits / 20:.2f}%) | {lead("core")} |
| Constant-velocity Kalman | {k_hits}/2000 ({k_hits / 20:.2f}%) | {lead("kf")} |
| Constant-velocity Kalman + same split calibration | {kc_hits}/2000 ({kc_hits / 20:.2f}%) | {lead("kf")} |
| ByteTrack + finite-difference velocity | no native tubes | {b_lead} |

Coverage uses 999 independent calibration paths (seed 100), 2,000 test paths
(seed 200), Gaussian acceleration and unit measurement noise, 60 observations and
75 future steps. Every sample of each path must be covered. The Kalman reference
uses pointwise Gaussian radii propagated from state covariance without future
process noise. It has no simultaneous calibration and its motion model is misspecified. The next row applies the same split calibration to those predictions. Coverage alone does not measure tube tightness.

Warning test applies one two-second threshold to a noiseless head-on encounter
with perfect observations. ByteTrack receives boxes and an added velocity-based
TTC rule. This single test does not measure real-world lead time or false alarms.
"""
    if args.video:
        lines, prompt = video_results(args.video, args.models)
        report += f"""
## Traffic clip on CPU

| Pipeline | FPS | Free-text queries |
|---|---:|:---:|
{lines}

[Roboflow vehicles.mp4](https://media.roboflow.com/supervision/video-examples/vehicles.mp4),
768×432 source frames. First 5 warm-up, next 60 timed. Detection is shared between
trackers for each YOLO model (640 input, confidence 0.10). OpenSight receives
centers and computes a 63-step forecast. ByteTrack receives boxes. OWL-ViT uses
its native processor and two prompts at threshold 0.15. Disk I/O, video decoding,
source resizing, model loading and drawing excluded.

First frame, “a white truck” alongside “a car”. {prompt} against a manually
marked truck box (190,180,246,260). This checks prompt localization on one example.
The YOLO checkpoints use fixed categories. No unseen-class recall or mAP claim.
"""
    args.out.write_text(report.rstrip() + "\n", encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
