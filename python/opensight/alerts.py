"""Research alerts from SI estimates. Suppress unavailable geometry and stale tracks."""

import math
import sys
import threading
from collections import deque
from itertools import combinations
from queue import Full, Queue
from urllib.parse import urlsplit

from . import ConformalTracker
from .rules import COLLISION as IMAGE
from .rules import Rules

COLLISION = "imminent_collision"
OBSTACLE = "unseen_road_obstacle"
USUAL = {"car", "truck", "bus", "motorcycle", "bicycle", "pedestrian", "person"}


def impact_point(plane, a, b, ttc, boxes, size):
    # Approximate contact between the two visible bodies, above ground contact.
    n = plane.coeff * plane.height
    rx, ry = n[1], -n[0]
    length = math.hypot(rx, ry)
    rx, ry = rx / length, ry / length
    x = (a[1] + b[1] + ttc * (a[3] + b[3])) / 2
    z = (a[2] + b[2] + ttc * (a[4] + b[4])) / 2
    point = [
        plane.height * n[0] + x * rx + z * ry * n[2],
        plane.height * n[1] + x * ry - z * rx * n[2],
        plane.height * n[2] + z * length,
    ]
    if point[2] <= 0:
        return None
    u = 0.5 + plane.focal * point[0] / point[2]
    v = 0.5 + plane.focal * plane.aspect * point[1] / point[2]
    v -= 0.20 * sum(box.xyxy[3] - box.xyxy[1] for box in boxes) / size[1]
    return (float(u), float(v)) if 0 <= u <= 1 and 0 <= v <= 1 else None


class MotionEvidence:
    """Require real body displacement to reject distant depth jitter in queues."""

    def __init__(self, fps):
        self.n = max(3, round(0.4 * fps))
        self.samples = {}

    def step(self, live, boxes):
        self.samples = {k: q for k, q in self.samples.items() if k in live}
        moving = set()
        for k, j in live.items():
            q = self.samples.setdefault(k, deque(maxlen=self.n + 1))
            q.append(boxes[j].center)
            if len(q) < max(3, self.n - 2):
                continue
            l, t, r, b = boxes[j].xyxy
            u = (q[-1][0] - q[0][0]) / max(1, r - l)
            v = (q[-1][1] - q[0][1]) / max(1, b - t)
            if math.hypot(u, v) >= 0.25:
                moving.add(k)
        return moving


class ImageAdvisory:
    """A separate 2D diagnostic stream. Never assert metric contact without a plane."""

    def __init__(self, fps):
        self.core = ConformalTracker(dt=1 / fps, steps=2, gate=16 + 400 / fps, velocity_only=True)
        self.motion = MotionEvidence(fps)
        self.rules = Rules({IMAGE})

    def step(self, boxes, size, ts):
        f = self.core.update(
            [((b.xyxy[0] + b.xyxy[2]) * 480 / size[0], b.xyxy[3] * 540 / size[1]) for b in boxes]
        )
        live = {s[0]: j for s, j in zip(f.tracks, f.matches) if j is not None}
        moving = self.motion.step(live, boxes)
        hints = self.rules.update(ts, boxes, size, (f, live, set(), []), False)
        return [
            {"kind": "image_conflict", "image_ids": e.ids, "point": e.point, "ttc": e.ttc}
            for e in hints
            if moving.intersection(e.ids)
        ]


class AlertLogic:
    def __init__(self, fps, direction=None, moving=False):
        self.direction = direction
        self.moving = moving
        self.min_age = max(4, round(fps * 0.32))
        self.pending = set()
        self.evidence = MotionEvidence(fps)

    def step(self, frame, live, age, boxes, size, plane):
        tracks = {s[0]: s for s in frame.tracks if s[0] in live and age[s[0]] >= self.min_age}
        moving = self.evidence.step(live, boxes)
        candidates = {}

        def add(name, ids, **data):
            candidates[(name, *ids)] = {"kind": name, "ids": ids, **data}

        for k, s in tracks.items():
            _, x, z, vx, vz, *_ = s
            item = boxes[live[k]]
            if item.label not in USUAL and item.score >= 0.25 and abs(x) < 3.5 and 0 < z < 30:
                add(OBSTACLE, (k,), label=item.label)
            if (
                self.direction
                and (vx * self.direction[0] + vz * self.direction[1]) / math.hypot(*self.direction)
                < -2.0
            ):
                add("wrong_way", (k,))
            if self.moving and 0 < z < 45:
                if 1.6 < abs(x) < 5 and vx * x < 0 and abs(vx) > 1.4 and abs(x + vx) < 1.6:
                    add("sudden_cut_in", (k,))
                if vz < -2 and 0.05 < (z - 1.8) / (-vz) < 1.5:
                    hit = (z - 1.8) / (-vz)
                    if abs(x + vx * hit) < 1.45:
                        add(COLLISION, (k,), ttc=round(hit, 4), ego=True)
        if not self.moving:
            for a, b in combinations(tracks.values(), 2):
                dx, dz = a[1] - b[1], a[2] - b[2]
                if (
                    (a[0] in moving or b[0] in moving)
                    and 1.8 < abs(dx) < 5
                    and abs(dz) < 7
                    and abs(a[3] - b[3]) > 1.6
                    and abs(dx + a[3] - b[3]) < 1.4
                    and a[4] * b[4] > 2
                ):
                    add("sudden_cut_in", (a[0], b[0]))
        for i, j, t, _ in frame.risks:
            if i not in tracks or j not in tracks or not 0.03 < t < 1.5:
                continue
            if not self.moving and i not in moving and j not in moving:
                continue
            a, b = tracks[i], tracks[j]
            dx, dz = a[1] - b[1], a[2] - b[2]
            closing = -(dx * (a[3] - b[3]) + dz * (a[4] - b[4])) / max(0.01, math.hypot(dx, dz))
            if closing < 1.25 or max(math.hypot(a[3], a[4]), math.hypot(b[3], b[4])) < 2:
                continue
            point = impact_point(plane, a, b, t, [boxes[live[i]], boxes[live[j]]], size)
            if point is not None:
                add(COLLISION, (i, j), ttc=round(t, 4), point=point)
        alerts = [event for key, event in candidates.items() if key in self.pending]
        self.pending = set(candidates)
        return sorted(alerts, key=lambda e: e.get("ttc", 2.0))


class Notifications:
    """Bounded best-effort queue, explicit opt-in, no frames or credentials in payloads."""

    def __init__(self, url=None, bell=False):
        self.url = url
        self.bell = bell
        self.last = {}
        self.failures = 0
        if url:
            u = urlsplit(url)
            if (
                not u.hostname
                or u.username
                or u.password
                or not (
                    u.scheme == "https"
                    or (u.scheme == "http" and u.hostname in ("127.0.0.1", "::1", "localhost"))
                )
            ):
                raise ValueError("Use HTTPS or a local test receiver without embedded credentials")
            self.queue = Queue(8)
            self.thread = threading.Thread(target=self.run, daemon=True)
            self.thread.start()

    def run(self):
        import requests

        while True:
            payload = self.queue.get()
            if payload is None:
                return
            try:
                with requests.post(
                    self.url, json=payload, timeout=(1, 2), allow_redirects=False, stream=True
                ) as r:
                    if not 200 <= r.status_code < 300:
                        self.failures += 1
            except requests.RequestException:
                self.failures += 1

    def send(self, row):
        ts = row["time_s"]
        self.last = {k: v for k, v in self.last.items() if 0 <= ts - v < 2.0}
        fresh = []
        for alert in row["alerts"]:
            # Keep the same pair grouped even as a ground link disappears.
            if alert.get("source") == "image_pair":
                key = (alert["kind"], "image_pair", *sorted(alert["image_ids"]))
            else:
                key = (alert["kind"], *alert["ids"])
            if key not in self.last:
                self.last[key] = ts
                fresh.append(alert)
        if fresh:
            if self.bell:
                print("\a", file=sys.stderr, end="", flush=True)
            if self.url:
                try:
                    self.queue.put_nowait({"time_s": ts, "alerts": fresh, "estimated": True})
                except Full:
                    self.failures += 1

    def close(self):
        if self.url:
            try:
                self.queue.put(None, timeout=1)
            except Full:
                self.failures += 1
            self.thread.join(timeout=4)
            if self.thread.is_alive():
                self.failures += 1
        if self.failures:
            print(f"Webhook delivery failures or backlog: {self.failures}", file=sys.stderr)
