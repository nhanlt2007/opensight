"""Shared observation and forecast path for camera replay, guard and visualization."""

import json
from collections import deque
from pathlib import Path

import numpy as np

from . import ConformalTracker
from .alerts import AlertLogic, ImageAdvisory
from .bev_3d import AutoBEV
from .pipeline import Keyframes
from .realtime import WORLD_LABELS, WorldDetector


def error_bank(fps):
    rows = json.loads(Path(__file__).with_name("metric_bank.json").read_text())["errors"]
    grid = np.arange(1, round(2 * fps) + 1) / fps
    return [np.interp(grid, np.arange(1, 51) / 25, row).tolist() for row in rows]


class MetricSession:
    def __init__(
        self, fps, detector=None, depth=None, direction=None, moving=False, calibrated=True
    ):
        if not 1 <= fps <= 120:
            raise ValueError("Require FPS in [1,120]")
        self.fps = fps
        self.steps = round(2 * fps)
        self.direction = direction
        self.moving = moving
        self.flow = Keyframes(detector or WorldDetector())
        self.bev = AutoBEV(depth, interval=max(5, round(fps / 5) * 5), moving=moving)
        self.bank = (
            error_bank(fps)
            if calibrated and tuple(self.flow.detector.labels.values()) == WORLD_LABELS
            else None
        )
        self.generation = -1
        self.updates = 0
        self.last_time = None
        self.image = ImageAdvisory(fps)

    def reset(self):
        self.generation = self.bev.generation
        self.alerts = AlertLogic(self.fps, self.direction, self.moving)
        self.tracker = ConformalTracker.metric(
            dt=1 / self.fps,
            steps=self.steps,
            gate=1.5 + 30 / self.fps,
            radius=1.0,
            max_missing=max(2, round(0.2 * self.fps)),
        )
        self.q = self.tracker.calibrate(self.bank, gamma=0.02) if self.bank else None
        self.age = {}
        self.pending = {}
        self.used = set()

    def step(self, image, ts):
        if self.last_time is not None and (
            ts < self.last_time or ts - self.last_time > max(0.5, 3 / self.fps)
        ):
            self.image = ImageAdvisory(self.fps)
            self.flow.previous = None
            self.bev.plane = None
            self.bev.index = 0
            self.bev.generation += 1
        self.last_time = ts
        boxes = self.flow(image)
        plane = self.bev.step(image, boxes)
        size = self.bev.size
        if self.generation != self.bev.generation:
            self.reset()
        valid = []
        pts = []
        for j, d in enumerate(boxes):
            p = plane.project(d.xyxy, size) if plane else None
            if p and p[1] > 0.1:
                valid.append(j)
                pts.append(p)
        f = self.tracker.update(pts)
        states = f.tracks
        live = {row[0]: valid[j] for row, j in zip(states, f.matches) if j is not None}
        self.age = {k: self.age.get(k, 0) + 1 for k in live}
        tubes = f.tubes
        if self.q is not None:
            self.used.intersection_update(row[0] for row in states)
            self.pending = {k: v for k, v in self.pending.items() if k in live}
            for s, tube, j in zip(states, tubes, f.matches):
                k = s[0]
                if j is None or k in self.used:
                    continue
                if k in self.pending:
                    path, miss = self.pending[k]
                    x, z, r = path.popleft()
                    miss |= (pts[j][0] - x) ** 2 + (pts[j][1] - z) ** 2 > r * r
                    if not path:
                        self.q = self.tracker.feedback(bool(miss))
                        del self.pending[k]
                        self.updates += 1
                        self.used.add(k)
                    else:
                        self.pending[k] = (path, miss)
                elif self.age[k] >= round(self.fps):
                    self.pending[k] = (deque(tube), False)
        alerts = self.alerts.step(f, live, self.age, boxes, size, plane)
        return (
            {
                "time_s": round(ts, 5),
                "frame": self.flow.count - 1,
                "generation": self.generation,
                "keyframe": self.flow.key,
                "plane_support": plane.support if plane else None,
                "height_est_m": plane.height if plane else None,
                "depth_status": "estimated" if plane else "unavailable",
                "camera": "moving" if self.moving else "fixed",
                "image_advisories": self.image.step(boxes, size, ts),
                "alerts": alerts,
                "tracks": [
                    {
                        "id": s[0],
                        "label": boxes[live[s[0]]].label,
                        "box": boxes[live[s[0]]].xyxy,
                        "x_m": s[1],
                        "z_m": s[2],
                        "vx_mps": s[3],
                        "vz_mps": s[4],
                        "modes": m,
                        "age": self.age[s[0]],
                        "end_radius_m": tube[-1][-1],
                    }
                    for s, m, tube in zip(states, f.modes, tubes)
                    if s[0] in live
                ],
            },
            boxes,
            f,
            live,
            tubes,
        )
