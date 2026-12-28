"""Geometry, track maturity, time-aligned risk and calibration policy."""

import json
from collections import defaultdict, deque
from pathlib import Path

import numpy as np

from . import ConformalTracker

ROAD_CLASSES = {"person", "car", "truck", "bus", "motorcycle", "bicycle"}
MIN_AGE = 25


class RoadPlane:
    """Coordinates in decimetres for the sample, normalized pixels otherwise."""

    def __init__(self, fps, sample=False, camera=None):
        if not 1 <= fps <= 240 or (sample and (camera is not None or fps != 25)):
            raise ValueError("invalid FPS or conflicting camera geometry")
        self.fps = fps
        self.steps = round(2 * fps)
        self.sample = sample
        self.camera = camera
        self.metric = sample or camera is not None
        if camera is not None:
            import cv2

            src, dst = (np.array(camera[k], np.float32) for k in ("image", "metres"))
            if src.shape != (4, 2) or dst.shape != (4, 2) or not np.isfinite([src, dst]).all():
                raise ValueError("provide four finite point pairs")
            bounds = np.array(camera["bounds"], float)
            if (
                bounds.shape != (4,)
                or not np.isfinite(bounds).all()
                or np.any(bounds[2:] <= bounds[:2])
            ):
                raise ValueError("Expected finite x_min, y_min, x_max, y_max in metres")
            self.matrix = cv2.getPerspectiveTransform(src, dst * 10)
            if not np.isfinite(self.matrix).all() or np.linalg.cond(self.matrix) > 1e9:
                raise ValueError("degenerate road plane")
        self.radius = 9.0 if self.metric else 6.0
        self.gate = 12 + 400 / fps if self.metric else 16 + 400 / fps

    def project(self, xyxy, size):
        # Bottom midpoint approximates road contact. No distance is inferred
        # from arbitrary camera footage without a camera transform.
        l, _, r, b = xyxy
        x = (l + r) * 480 / size[0]
        y = b * 540 / size[1]
        if self.camera is not None:
            p = self.matrix @ [x, y, 1.0]
            if abs(p[2]) < 1e-7:
                raise ValueError("point on camera horizon")
            return (float(p[0] / p[2]), float(p[1] / p[2]))
        if self.sample:
            # Approximate vanishing point and lane scale, not a camera survey.
            return ((x - 528) * 84 / (y + 42), 165000 / (y + 42))
        return (x, y)

    def tracker(self):
        return ConformalTracker(
            dt=1 / self.fps,
            steps=self.steps,
            radius=self.radius,
            gate=self.gate,
            max_missing=max(1, round(self.fps * 0.16)),
            velocity_only=True,
        )

    def regions(self, proposals, size):
        return [
            d
            for d in proposals
            if (
                not self.sample
                or (
                    d.label in ROAD_CLASSES
                    and d.xyxy[3] * 540 / size[1] >= 110
                    and d.xyxy[2] - d.xyxy[0] >= 22
                )
            )
        ]


class TrafficSession:
    def __init__(self, plane, errors=None, *, gamma=None):
        self.gamma = gamma
        self.feedback_count = 0
        self.plane = plane
        self.tracker = plane.tracker()
        self.age = {}
        self.q = None
        if errors is not None:
            self.calibrate(errors)
        self.pending = defaultdict(deque)
        self.learned = []
        self.used = set()

    def calibrate(self, errors):
        e = np.asarray(errors, dtype=float)
        if (
            e.ndim != 2
            or len(e) < 19
            or e.shape[1] != self.plane.steps
            or not np.isfinite(e).all()
            or e.min() < 0
            or np.any(e.max(axis=1) <= 0)
            or len(np.unique(e, axis=0)) < 19
        ):
            raise ValueError("need at least 19 distinct nondegenerate held-out paths")
        self.q = self.tracker.calibrate(e.tolist(), gamma=self.gamma)

    def advance(self, regions, size, features=None, online=False):
        pts = [self.plane.project(d.xyxy, size) for d in regions]
        f = (
            self.tracker.update(pts)
            if features is None
            else self.tracker.update_features(pts, features)
        )
        live = {row[0]: j for row, j in zip(f.tracks, f.matches) if j is not None}
        self.age = {k: self.age.get(k, 0) + 1 for k in live}
        mature = {k for k in live if self.age[k] >= MIN_AGE}
        if self.gamma is not None and self.q is not None:
            # Keep the tube at issue time. Update only AFTER this frame is scored.
            for k in list(self.pending):
                if k not in live:
                    del self.pending[k]
                    continue
                path, missed = self.pending[k]
                u, v, radius = path.popleft()
                x, y = pts[live[k]]
                missed |= (x - u) ** 2 + (y - v) ** 2 > radius**2
                if not path:
                    self.q = self.tracker.feedback(bool(missed))
                    self.feedback_count += 1
                    del self.pending[k]
                    self.used.add(k)
                else:
                    self.pending[k] = path, missed
            for row, tube in zip(f.tracks, f.tubes):
                k = row[0]
                if k in mature and k not in self.pending and k not in self.used:
                    self.pending[k] = deque(tube), False
            self.used.intersection_update(row[0] for row in f.tracks)
        elif online and self.q is None:
            # A causal fallback for unseen cameras. Detector tracks are proxies,
            # never independent ground truth. Freeze before displaying new tubes.
            for k in list(self.pending):
                if k not in live:
                    del self.pending[k]
            for row, tube in zip(f.tracks, f.tubes):
                k = row[0]
                if k in mature and k not in self.used:
                    history = self.pending[k]
                    if not history:
                        history.append(np.array([p[:2] for p in tube]))
                    else:
                        history.append(pts[live[k]])
                    if len(history) == self.plane.steps + 1:
                        forecast = history.popleft()
                        self.learned.append(np.linalg.norm(forecast - np.array(history), axis=1))
                        del self.pending[k]
                        self.used.add(k)
            if len(self.learned) >= 39:
                e = np.unique(self.learned, axis=0)
                if len(e[e.max(axis=1) > 0]) >= 39:
                    self.calibrate(e[e.max(axis=1) > 0])
                    self.pending.clear()
        # A wider tube means less certainty. Highlight uncertainty overlap separately.
        potential = {(a, b) for a, b, t in f.overlaps if a in mature and b in mature and t < 1.5}
        alerts = [(a, b, t) for a, b, t, _ in f.risks if (a, b) in potential and t < 1.5]
        return f, live, mature, alerts


def profile(path, plane, detector, encoder_hash):
    data = json.loads(Path(path).read_text())
    expected = {
        "camera": plane.camera or ("MVI_40191" if plane.sample else "image"),
        "fps": plane.fps,
        "steps": plane.steps,
        "detector": detector,
        "encoder": encoder_hash,
        "version": 2,
        "alpha": 0.05,
    }
    if data.get("config") != expected:
        raise ValueError("Calibration profile mismatch: camera, FPS, detector, encoder or horizon")
    if (
        not data.get("source")
        or len(data["ids"]) != len(data["errors"])
        or len(set(data["ids"])) != len(data["errors"])
    ):
        raise ValueError("Calibration must have one distinct identity per error row")
    return data["errors"]
